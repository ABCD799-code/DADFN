import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from torch.utils.data import DataLoader
# 导入前面的模块（确保路径正确）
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

# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class SpectralMLP(nn.Module):
    """
    光谱特征MLP：对双通道分离后的光谱特征进行非线性增强
    作用：捕捉波段间复杂的非线性相关性（如非线性散射、反射特性）
    """
    def __init__(self, in_features=64, hidden_features=128, out_features=64):
        super().__init__()
        self.mlp = nn.Sequential(
            # 输入：光谱特征通道数（64）
            nn.Linear(in_features, hidden_features),
            nn.BatchNorm1d(hidden_features),  # 1D批归一化，稳定训练
            nn.GELU(),  # 高斯误差线性单元，适合高维特征
            
            # 中间层：增强非线性表达
            nn.Linear(hidden_features, hidden_features),
            nn.BatchNorm1d(hidden_features),
            nn.GELU(),
            
            # 输出：与输入特征通道数一致，便于残差连接
            nn.Linear(hidden_features, out_features)
        )

    def forward(self, spectral_feat):
        """
        输入：spectral_feat → (N, 64, BANDS, H, W) （双通道分离的光谱特征）
        输出：enhanced_spectral → (N, 64, BANDS, H, W) （增强后的光谱特征）
        """
        N, C, B, H, W = spectral_feat.shape  # C=64（光谱通道数）
        
        # 1. 调整形状：(N, C, B, H, W) → (N*B*H*W, C)（展平为向量）
        feat_flat = spectral_feat.permute(0, 2, 3, 4, 1).contiguous()  # (N, B, H, W, C)
        feat_flat = feat_flat.view(-1, C)  # (N*B*H*W, C)
        
        # 2. MLP非线性映射
        mlp_out = self.mlp(feat_flat)  # (N*B*H*W, out_features=64)
        
        # 3. 恢复原始形状
        enhanced_spectral = mlp_out.view(N, B, H, W, C)  # (N, B, H, W, C)
        enhanced_spectral = enhanced_spectral.permute(0, 4, 1, 2, 3).contiguous()  # (N, C, B, H, W)
        
        # 残差连接：保留原始特征，增强稳定性
        return enhanced_spectral + spectral_feat


class SpatialMLP(nn.Module):
    """
    空间特征MLP：对双通道分离后的空间特征进行非线性增强
    作用：捕捉空间结构的非线性关联（如边缘突变、纹理交互）
    """
    def __init__(self, in_features=64, hidden_features=128, out_features=64):
        super().__init__()
        self.mlp = nn.Sequential(
            # 输入：空间特征通道数（64）
            nn.Linear(in_features, hidden_features),
            nn.BatchNorm1d(hidden_features),
            nn.GELU(),
            
            # 中间层：增强非线性表达
            nn.Linear(hidden_features, hidden_features),
            nn.BatchNorm1d(hidden_features),
            nn.GELU(),
            
            # 输出：与输入特征通道数一致，便于残差连接
            nn.Linear(hidden_features, out_features)
        )

    def forward(self, spatial_feat):
        """
        输入：spatial_feat → (N, 64, BANDS, H, W) （双通道分离的空间特征）
        输出：enhanced_spatial → (N, 64, BANDS, H, W) （增强后的空间特征）
        """
        N, C, B, H, W = spatial_feat.shape  # C=64（空间通道数）
        
        # 1. 调整形状：(N, C, B, H, W) → (N*B*H*W, C)
        feat_flat = spatial_feat.permute(0, 2, 3, 4, 1).contiguous()  # (N, B, H, W, C)
        feat_flat = feat_flat.view(-1, C)  # (N*B*H*W, C)
        
        # 2. MLP非线性映射
        mlp_out = self.mlp(feat_flat)  # (N*B*H*W, out_features=64)
        
        # 3. 恢复原始形状
        enhanced_spatial = mlp_out.view(N, B, H, W, C)  # (N, B, H, W, C)
        enhanced_spatial = enhanced_spatial.permute(0, 4, 1, 2, 3).contiguous()  # (N, C, B, H, W)
        
        # 残差连接
        return enhanced_spatial + spatial_feat


class DualMLPEnhancer(nn.Module):
    """双通道MLP增强器：组合光谱MLP和空间MLP，增强双通道特征"""
    def __init__(self):
        super().__init__()
        # 初始化光谱和空间MLP
        self.spectral_mlp = SpectralMLP()
        self.spatial_mlp = SpatialMLP()
        
        # 特征融合（增强后再次融合）
        self.post_fusion = nn.Conv3d(
            in_channels=64 + 64,  # 增强后的光谱+空间特征
            out_channels=128,
            kernel_size=(3, 3, 3),
            padding=(1, 1, 1),
            bias=False
        )

    def forward(self, spectral_feat, spatial_feat):
        """
        输入：
            spectral_feat → (N, 64, BANDS, H, W) （光谱特征）
            spatial_feat → (N, 64, BANDS, H, W) （空间特征）
        输出：
            enhanced_fused → (N, 128, BANDS, H, W) （增强并融合后的特征）
        """
        # 1. 分别增强光谱和空间特征
        enhanced_spectral = self.spectral_mlp(spectral_feat)
        enhanced_spatial = self.spatial_mlp(spatial_feat)
        
        # 2. 再次融合
        enhanced_fused = torch.cat([enhanced_spectral, enhanced_spatial], dim=1)
        enhanced_fused = self.post_fusion(enhanced_fused)
        
        return enhanced_fused


# -------------------------- 模块测试 --------------------------
def test_mlp_modules():
    """测试MLP模块与双通道特征分离模块的兼容性"""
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
        logger.info("数据集加载成功，开始测试MLP模块...")
        
        # 2. 初始化相关模块
        dual_split = DualChannelSplit().to(DEVICE)  # 双通道分离模块
        mlp_enhancer = DualMLPEnhancer().to(DEVICE)  # MLP增强器
        
        # 3. 测试前向传播
        for lr, hr in train_loader:
            lr, hr = lr.to(DEVICE), hr.to(DEVICE)
            logger.info(f"输入LR形状：{lr.shape}，输入HR形状：{hr.shape}")
            
            # 先进行双通道特征分离
            _, lr_spectral, lr_spatial = dual_split(lr)
            logger.info(f"LR光谱特征形状：{lr_spectral.shape}，LR空间特征形状：{lr_spatial.shape}")
            
            # MLP增强特征
            enhanced_lr = mlp_enhancer(lr_spectral, lr_spatial)
            
            # 验证输出形状
            lr_size = CROP_SIZE // SCALE
            assert enhanced_lr.shape == (BATCH_SIZE, 128, 31, lr_size, lr_size), \
                f"MLP增强后特征形状错误，实际：{enhanced_lr.shape}"
            
            logger.info("MLP模块测试通过，与双通道特征分离模块兼容！")
            break
            
    except Exception as e:
        logger.error(f"MLP模块测试失败：{str(e)}")


if __name__ == "__main__":
    # 运行测试
    test_mlp_modules()
