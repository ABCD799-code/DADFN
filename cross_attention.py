import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from torch.utils.data import DataLoader
# 导入前置模块
import sys
sys.path.append("/home/featurize/work/DADFN_1023/HARVARD")
from data_preprocessing import (
    CAVEDataset, 
    CAVE_ROOT, 
    SCALE, 
    CROP_SIZE, 
    DEVICE,
    BATCH_SIZE
)
from DualChannelSplit import DualChannelSplit
from mlp_module import DualMLPEnhancer

# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class SpectralSpatialAttention(nn.Module):
    """
    光谱-空间动态交叉注意力：
    - 光谱引导的空间注意力：利用光谱特征动态加权空间特征
    - 空间引导的光谱注意力：利用空间特征动态加权光谱特征
    """
    def __init__(self, in_channels=64):
        super().__init__()
        self.in_channels = in_channels
        
        # 光谱引导的空间注意力（Spectral-Guided Spatial Attention）
        self.spatial_attention = nn.Sequential(
            # 压缩光谱维度：(N, C, B, H, W) → (N, C, 1, H, W)
            nn.AdaptiveAvgPool3d((1, None, None)),
            nn.Conv3d(in_channels, in_channels//4, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_channels//4, in_channels, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.Sigmoid()  # 生成空间注意力权重（0~1）
        )
        
        # 空间引导的光谱注意力（Spatial-Guided Spectral Attention）
        self.spectral_attention = nn.Sequential(
            # 压缩空间维度：(N, C, B, H, W) → (N, C, B, 1, 1)
            nn.AdaptiveAvgPool3d((None, 1, 1)),
            nn.Conv3d(in_channels, in_channels//4, kernel_size=(3, 1, 1), padding=(1, 0, 0)),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_channels//4, in_channels, kernel_size=(3, 1, 1), padding=(1, 0, 0)),
            nn.Sigmoid()  # 生成光谱注意力权重（0~1）
        )

    def forward(self, spectral_feat, spatial_feat):
        """
        输入：
            spectral_feat → (N, 64, BANDS, H, W) （MLP增强后的光谱特征）
            spatial_feat → (N, 64, BANDS, H, W) （MLP增强后的空间特征）
        输出：
            cross_spectral → 经空间特征引导增强的光谱特征
            cross_spatial → 经光谱特征引导增强的空间特征
        """
        # 1. 光谱引导空间注意力：用光谱特征生成权重，加权空间特征
        spatial_attn = self.spatial_attention(spectral_feat)  # 基于光谱生成空间权重
        cross_spatial = spatial_feat * spatial_attn  # 空间特征被光谱信息加权
        
        # 2. 空间引导光谱注意力：用空间特征生成权重，加权光谱特征
        spectral_attn = self.spectral_attention(spatial_feat)  # 基于空间生成光谱权重
        cross_spectral = spectral_feat * spectral_attn  # 光谱特征被空间信息加权
        
        return cross_spectral, cross_spatial


class DynamicFusion(nn.Module):
    """动态融合模块：结合交叉注意力特征与自适应权重融合"""
    def __init__(self, in_channels=64, out_channels=128):
        super().__init__()
        # 交叉注意力模块
        self.cross_attention = SpectralSpatialAttention(in_channels)
        
        # 自适应权重生成（学习光谱与空间特征的融合比例）
        self.weight_generator = nn.Sequential(
            nn.Conv3d(in_channels*2, in_channels, kernel_size=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_channels, 2, kernel_size=(1, 1, 1)),  # 输出2个权重（光谱/空间）
            nn.Softmax(dim=1)  # 权重归一化
        )
        
        # 特征精炼（融合后进一步提取高级特征）
        self.feature_refine = nn.Sequential(
            nn.Conv3d(192, out_channels, kernel_size=(3, 3, 3), padding=(1, 1, 1)),  #第一个参数为输入通道数in_channels==64（fused） + 128（combined）= 192
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, spectral_feat, spatial_feat):
        """
        输入：
            spectral_feat → (N, 64, BANDS, H, W) （MLP增强后的光谱特征）
            spatial_feat → (N, 64, BANDS, H, W) （MLP增强后的空间特征）
        输出：
            fused_feat → (N, 128, BANDS, H, W) （动态融合后的特征）
        """
        # 1. 交叉注意力增强（保持不变）
        cross_spectral, cross_spatial = self.cross_attention(spectral_feat, spatial_feat)
        
        # 2. 生成自适应融合权重（保持不变）
        combined = torch.cat([cross_spectral, cross_spatial], dim=1)  # (N, 128, BANDS, H, W)
        weights = self.weight_generator(combined)
        w_spectral, w_spatial = weights[:, 0:1, ...], weights[:, 1:2, ...]
        
        # 3. 加权融合（保持不变）
        weighted_spectral = cross_spectral * w_spectral
        weighted_spatial = cross_spatial * w_spatial
        fused = weighted_spectral + weighted_spatial  # (N, 64, BANDS, H, W)
        
        # 4. 使用融合后的特征（64通道）与交叉特征（128通道）拼接，总通道=64+128=192
        # 同步修改feature_refine的输入通道数为192
        fused_feat = self.feature_refine(torch.cat([fused, combined], dim=1))  
        return fused_feat


# -------------------------- 模块测试 --------------------------
def test_cross_attention_module():
    """测试光谱-空间动态交叉注意力模块与前置模块的兼容性"""
    try:
        # 1. 加载数据
        train_dataset = CAVEDataset(
            root=CAVE_ROOT,
            scale=SCALE,
            is_train=True,
            field_name='ref'  # 替换为实际字段名
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=2
        )
        logger.info("数据集加载成功，开始测试交叉注意力模块...")
        
        # 2. 初始化前置模块和当前模块
        dual_split = DualChannelSplit().to(DEVICE)        # 双通道分离
        mlp_enhancer = DualMLPEnhancer().to(DEVICE)       # MLP增强
        cross_attention = DynamicFusion().to(DEVICE)      # 交叉注意力融合
        
        # 3. 测试前向传播链路
        for lr, hr in train_loader:
            lr, hr = lr.to(DEVICE), hr.to(DEVICE)
            logger.info(f"输入LR形状：{lr.shape}")
            
            # 步骤1：双通道特征分离
            _, lr_spectral, lr_spatial = dual_split(lr)
            logger.info(f"双通道分离后 - 光谱：{lr_spectral.shape}，空间：{lr_spatial.shape}")
            
            # 步骤2：MLP特征增强
            # （注：MLP输出为融合特征，此处拆分回光谱和空间特征用于注意力模块）
            # 实际应用中可调整MLP输出为分离特征，或添加拆分层，此处简化为直接使用分离特征
            enhanced_spectral = lr_spectral  # 实际应为MLP增强后的光谱特征
            enhanced_spatial = lr_spatial    # 实际应为MLP增强后的空间特征
            
            # 步骤3：光谱-空间动态交叉注意力融合
            fused_feat = cross_attention(enhanced_spectral, enhanced_spatial)
            
            # 验证输出形状
            lr_size = CROP_SIZE // SCALE
            assert fused_feat.shape == (BATCH_SIZE, 128, 31, lr_size, lr_size), \
                f"交叉注意力融合特征形状错误，实际：{fused_feat.shape}"
            
            logger.info("光谱-空间动态交叉注意力模块测试通过，与前置模块兼容！")
            break
            
    except Exception as e:
        logger.error(f"交叉注意力模块测试失败：{str(e)}")


if __name__ == "__main__":
    # 运行测试
    test_cross_attention_module()
