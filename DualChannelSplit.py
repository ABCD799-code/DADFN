# dual_channel_split.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import logging

import sys
sys.path.append("/home/featurize/work/DADFN_1027/HARVARD")
from data_preprocessing import (
    CAVEDataset, 
    CAVE_ROOT, 
    SCALE, 
    CROP_SIZE, 
    DEVICE,
    BATCH_SIZE
)

# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class DualChannelSplit(nn.Module):
    """
    双通道特征分离模块：
    - 光谱通道（Spectral Channel）：捕捉波段间相关性
    - 空间通道（Spatial Channel）：捕捉空间结构信息
    """
    def __init__(self, in_channels=1, spectral_ch=64, spatial_ch=64):
        super().__init__()
        # 光谱通道：强化波段维度相关性
        self.spectral_channel = nn.Sequential(
            nn.Conv3d(
                in_channels=in_channels,
                out_channels=spectral_ch,
                kernel_size=(7, 1, 1),  # 7×1×1卷积核，聚焦波段相关性
                padding=(3, 0, 0),      # 保持波段数不变
                bias=False
            ),
            nn.BatchNorm3d(spectral_ch),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            
            nn.Conv3d(
                in_channels=spectral_ch,
                out_channels=spectral_ch,
                kernel_size=(5, 1, 1),  # 细化光谱特征
                padding=(2, 0, 0),
                bias=False
            ),
            nn.BatchNorm3d(spectral_ch),
            nn.LeakyReLU(negative_slope=0.2, inplace=True)
        )
        
        # 空间通道：强化空间维度结构
        self.spatial_channel = nn.Sequential(
            nn.Conv3d(
                in_channels=in_channels,
                out_channels=spatial_ch,
                kernel_size=(1, 5, 5),  # 1×5×5卷积核，聚焦空间结构
                padding=(0, 2, 2),      # 保持空间尺寸不变
                bias=False
            ),
            nn.BatchNorm3d(spatial_ch),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            
            nn.Conv3d(
                in_channels=spatial_ch,
                out_channels=spatial_ch,
                kernel_size=(1, 3, 3),  # 细化空间特征
                padding=(0, 1, 1),
                bias=False
            ),
            nn.BatchNorm3d(spatial_ch),
            nn.LeakyReLU(negative_slope=0.2, inplace=True)
        )
        
        # 特征融合（光谱+空间）
        self.feature_fusion = nn.Sequential(
            nn.Conv3d(
                in_channels=spectral_ch + spatial_ch,
                out_channels=128,
                kernel_size=(3, 3, 3),  # 联合优化光谱-空间特征
                padding=(1, 1, 1),
                bias=False
            ),
            nn.BatchNorm3d(128),
            nn.LeakyReLU(negative_slope=0.2, inplace=True)
        )

    def forward(self, x):
        """
        输入：x → (N, 1, BANDS, H, W) （高光谱图像）
        输出：
            fused_feat → (N, 128, BANDS, H, W) （融合特征）
            spectral_feat → (N, 64, BANDS, H, W) （光谱特征）
            spatial_feat → (N, 64, BANDS, H, W) （空间特征）
        """
        spectral_feat = self.spectral_channel(x)  # 光谱通道输出
        spatial_feat = self.spatial_channel(x)    # 空间通道输出
        fused_feat = torch.cat([spectral_feat, spatial_feat], dim=1)  # 通道拼接
        fused_feat = self.feature_fusion(fused_feat)
        return fused_feat, spectral_feat, spatial_feat


def test_dual_channel_module():
    """测试双通道特征分离模块与预处理数据的兼容性"""
    try:
        # 加载预处理数据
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
        logger.info("数据集加载成功，开始测试双通道模块...")
    except Exception as e:
        logger.error(f"数据集加载失败：{str(e)}")
        return
    
    # 初始化模块
    dual_module = DualChannelSplit().to(DEVICE)
    
    # 测试前向传播
    for lr, hr in train_loader:
        lr, hr = lr.to(DEVICE), hr.to(DEVICE)
        logger.info(f"输入LR形状：{lr.shape}，输入HR形状：{hr.shape}")
        
        # 特征分离
        lr_fused, lr_spectral, lr_spatial = dual_module(lr)
        hr_fused, hr_spectral, hr_spatial = dual_module(hr)
        
        # 验证维度
        # 动态计算预期尺寸
        lr_size = CROP_SIZE // SCALE  # LR尺寸 = HR尺寸 / 超分辨因子
        hr_size = CROP_SIZE           # HR尺寸 = 裁剪尺寸
        
        # 动态断言
        assert lr_fused.shape == (BATCH_SIZE, 128, 31, lr_size, lr_size), \
            f"LR融合特征形状错误，实际：{lr_fused.shape}，预期：{(BATCH_SIZE, 128, 31, lr_size, lr_size)}"
        assert hr_fused.shape == (BATCH_SIZE, 128, 31, hr_size, hr_size), \
            f"HR融合特征形状错误，实际：{hr_fused.shape}，预期：{(BATCH_SIZE, 128, 31, hr_size, hr_size)}"
        
        logger.info("双通道特征分离模块测试通过，维度完全匹配！")
        break


if __name__ == "__main__":
    # 运行模块测试
    test_dual_channel_module()
