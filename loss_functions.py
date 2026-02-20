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
from cross_attention import DynamicFusion

# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class SpectralLoss(nn.Module):
    """光谱损失：确保超分辨结果与HR的光谱特性一致"""
    def __init__(self, reduction='mean'):
        super().__init__()
        self.reduction = reduction

    def forward(self, sr, hr):
        """
        输入：
            sr → (N, 1, BANDS, H, W) 超分辨结果
            hr → (N, 1, BANDS, H, W) 高分辨率真值
        输出：光谱损失（MSE + 光谱角损失）
        """
        # 1. 光谱MSE损失（像素级光谱值一致性）
        mse_loss = F.mse_loss(sr, hr, reduction=self.reduction)
        
        # 2. 光谱角损失（Spectral Angle Mapper, SAM）：衡量光谱向量方向一致性
        # 展平空间维度：(N, 1, BANDS, H, W) → (N*H*W, BANDS)
        sr_flat = sr.squeeze(1).permute(0, 2, 3, 1).contiguous().view(-1, sr.shape[2])
        hr_flat = hr.squeeze(1).permute(0, 2, 3, 1).contiguous().view(-1, hr.shape[2])
        
        # 计算余弦相似度
        cos_sim = F.cosine_similarity(sr_flat, hr_flat, dim=1, eps=1e-8)
        # 光谱角 = arccos(cos_sim)，取均值作为损失
        sam_loss = torch.mean(torch.acos(torch.clamp(cos_sim, -1.0, 1.0)))
        
        # 总光谱损失：MSE + SAM
        return mse_loss + 0.1 * sam_loss


class SpatialLoss(nn.Module):
    """空间损失：确保超分辨结果与HR的空间结构一致"""
    def __init__(self, window_size=7, bands=31, reduction='mean'):
        super().__init__()
        self.window_size = window_size
        self.bands = bands  # 波段数
        self.reduction = reduction
        self.gaussian_kernel = self._create_gaussian_kernel(window_size)  # 生成适配波段的核

    def _create_gaussian_kernel(self, window_size, sigma=1.5):
        """生成适配指定波段的高斯核，形状为(bands, 1, 1, window_size, window_size)"""
        # 1. 生成2D高斯核
        kernel_1d = torch.exp(-(torch.arange(window_size) - window_size//2)**2 / (2 * sigma**2))
        kernel_2d = torch.outer(kernel_1d, kernel_1d)  # 外积生成2D核
        kernel_2d = kernel_2d / kernel_2d.sum()  # 归一化

        # 2. 适配波段数：输出通道数=bands，输入通道数=1
        kernel_3d = kernel_2d.view(1, 1, 1, window_size, window_size)  # 扩展为3D卷积核格式
        kernel_3d = kernel_3d.repeat(self.bands, 1, 1, 1, 1)  # 复制对应波段数

        return kernel_3d

    def forward(self, sr, hr):
        """
        输入：
            sr → (N, 1, BANDS, H, W) 超分辨结果
            hr → (N, 1, BANDS, H, W) 高分辨率真值
        输出：空间损失（SSIM损失 + 梯度损失）
        """
        N, C, B, H, W = sr.shape
        assert B == self.bands, f"波段数不匹配，预期{self.bands}，实际{B}"

        # 交换通道维度和波段维度，使输入通道数=波段数
        sr = sr.permute(0, 2, 1, 3, 4).contiguous()  # (N, BANDS, 1, H, W)
        hr = hr.permute(0, 2, 1, 3, 4).contiguous()  # (N, BANDS, 1, H, W)

        # 将高斯核移动到输入数据所在设备
        gaussian_kernel = self.gaussian_kernel.to(sr.device)

        # 1. 计算SSIM损失（分组卷积，每组对应一个波段）
        mu_sr = F.conv3d(
            sr,
            gaussian_kernel,
            padding=(0, self.window_size//2, self.window_size//2),
            groups=self.bands
        )
        mu_hr = F.conv3d(
            hr,
            gaussian_kernel,
            padding=(0, self.window_size//2, self.window_size//2),
            groups=self.bands
        )
        
        # 计算方差和协方差
        sigma_sr = F.conv3d(sr**2, gaussian_kernel, padding=(0, self.window_size//2, self.window_size//2), groups=self.bands) - mu_sr**2
        sigma_hr = F.conv3d(hr**2, gaussian_kernel, padding=(0, self.window_size//2, self.window_size//2), groups=self.bands) - mu_hr**2
        sigma_sr_hr = F.conv3d(sr*hr, gaussian_kernel, padding=(0, self.window_size//2, self.window_size//2), groups=self.bands) - mu_sr*mu_hr

        # SSIM计算
        C1, C2 = (0.01 * 1)**2, (0.03 * 1)** 2
        ssim = (2*mu_sr*mu_hr + C1) * (2*sigma_sr_hr + C2) / ((mu_sr**2 + mu_hr**2 + C1) * (sigma_sr + sigma_hr + C2))
        ssim_loss = 1 - torch.mean(ssim)

        # 2. 梯度损失（使用Sobel算子）
        sobel_x = torch.tensor([[[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]]], dtype=torch.float32).to(sr.device)
        sobel_y = torch.tensor([[[[1, 2, 1], [0, 0, 0], [-1, -2, -1]]]], dtype=torch.float32).to(sr.device)
        sobel_x = sobel_x.repeat(self.bands, 1, 1, 1, 1)  # 适配波段数
        sobel_y = sobel_y.repeat(self.bands, 1, 1, 1, 1)

        # 计算梯度
        sr_grad_x = F.conv3d(sr, sobel_x, padding=(0, 1, 1), groups=self.bands)
        sr_grad_y = F.conv3d(sr, sobel_y, padding=(0, 1, 1), groups=self.bands)
        hr_grad_x = F.conv3d(hr, sobel_x, padding=(0, 1, 1), groups=self.bands)
        hr_grad_y = F.conv3d(hr, sobel_y, padding=(0, 1, 1), groups=self.bands)

        grad_loss = F.l1_loss(sr_grad_x, hr_grad_x, reduction=self.reduction) + \
                    F.l1_loss(sr_grad_y, hr_grad_y, reduction=self.reduction)
        
        return ssim_loss + 0.5 * grad_loss


class FeatureMatchingLoss(nn.Module):
    """特征匹配损失：确保中间特征与HR特征分布一致"""
    def __init__(self, reduction='mean'):
        super().__init__()
        self.reduction = reduction
        self.l1_loss = nn.L1Loss(reduction=reduction)

    def forward(self, sr_features, hr_features):
        """
        输入：
            sr_features → 超分辨分支的中间特征列表或单特征
            hr_features → HR分支的中间特征列表或单特征
        输出：特征匹配损失（L1损失）
        """
        # 处理多尺度特征列表
        if isinstance(sr_features, list) and isinstance(hr_features, list):
            # 确保特征列表长度一致
            assert len(sr_features) == len(hr_features), "特征列表长度不匹配"
            total_loss = 0.0
            
            # 对每个尺度的特征计算损失
            for sr_feat, hr_feat in zip(sr_features, hr_features):
                # 尺寸匹配
                if sr_feat.shape != hr_feat.shape:
                    sr_feat = F.interpolate(
                        sr_feat, 
                        size=hr_feat.shape[2:],  # 适配3D特征（BANDS, H, W）
                        mode='trilinear', 
                        align_corners=True
                    )
                total_loss += self.l1_loss(sr_feat, hr_feat)
            
            # 平均多尺度损失
            return total_loss / len(sr_features)
        
        # 处理单特征
        else:
            if sr_features.shape != hr_features.shape:
                sr_features = F.interpolate(
                    sr_features, 
                    size=hr_features.shape[2:], 
                    mode='trilinear', 
                    align_corners=True
                )
            return self.l1_loss(sr_features, hr_features)


class TotalLoss(nn.Module):
    """总损失：融合光谱损失、空间损失和特征匹配损失"""
    def __init__(self, alpha=0.4, beta=0.3, gamma=0.3, bands=31):  # 调整为光谱优先的权重
        super().__init__()
        self.alpha = alpha  # 光谱损失权重（优先）
        self.beta = beta    # 空间损失权重
        self.gamma = gamma  # 特征匹配损失权重
        self.bands = bands  # 波段数
        
        # 初始化各子损失
        self.spectral_loss = SpectralLoss()
        self.spatial_loss = SpatialLoss(bands=bands)
        self.feature_loss = FeatureMatchingLoss()

    def forward(self, sr, hr, sr_features, hr_features):
        """
        输入：
            sr → (N, 1, BANDS, H, W) 超分辨结果（可多尺度列表）
            hr → (N, 1, BANDS, H, W) 高分辨率真值（可多尺度列表）
            sr_features → 超分辨分支中间特征（可多尺度列表）
            hr_features → HR分支对应中间特征（可多尺度列表）
        输出：
            total_loss → 总损失
            loss_dict → 各子损失字典（便于监控）
        """
        # 处理多尺度输入
        if isinstance(sr, list) and isinstance(hr, list):
            assert len(sr) == len(hr), "SR和HR尺度数量不匹配"
            spec_loss = 0.0
            spat_loss = 0.0
            
            # 计算每个尺度的光谱和空间损失
            for s, h in zip(sr, hr):
                spec_loss += self.spectral_loss(s, h)
                spat_loss += self.spatial_loss(s, h)
            
            # 平均多尺度损失
            spec_loss /= len(sr)
            spat_loss /= len(hr)
        else:
            # 单尺度计算
            spec_loss = self.spectral_loss(sr, hr)
            spat_loss = self.spatial_loss(sr, hr)
        
        # 计算特征匹配损失（支持多尺度特征列表）
        feat_loss = self.feature_loss(sr_features, hr_features)
        
        # 总损失
        total_loss = self.alpha * spec_loss + self.beta * spat_loss + self.gamma * feat_loss
        
        # 损失字典
        loss_dict = {
            'total_loss': total_loss.item(),
            'spectral_loss': spec_loss.item(),
            'spatial_loss': spat_loss.item(),
            'feature_loss': feat_loss.item()
        }
        return total_loss, loss_dict


# -------------------------- 损失函数测试 --------------------------
def test_loss_functions():
    """测试损失函数与前置模块的兼容性"""
    try:
        # 1. 加载数据
        train_dataset = CAVEDataset(
            root=CAVE_ROOT,
            scale=SCALE,
            is_train=True,
            field_name='ref'
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=2
        )
        logger.info("数据集加载成功，开始测试损失函数...")
        
        # 2. 初始化前置模块
        dual_split = DualChannelSplit().to(DEVICE)
        mlp_enhancer = DualMLPEnhancer().to(DEVICE)
        cross_attention = DynamicFusion().to(DEVICE)
        
        # 3. 初始化损失函数（光谱优先配置）
        total_loss_fn = TotalLoss(alpha=0.4, beta=0.3, gamma=0.3)
        
        # 4. 生成测试数据并计算损失
        for lr, hr in train_loader:
            lr, hr = lr.to(DEVICE), hr.to(DEVICE)
            logger.info(f"输入LR形状：{lr.shape}，HR形状：{hr.shape}")
            
            # 生成多尺度SR模拟结果
            sr1 = F.interpolate(lr, size=hr.shape[2:], mode='trilinear', align_corners=True)
            sr2 = F.interpolate(lr, size=[hr.shape[2], hr.shape[3]//2, hr.shape[4]//2], mode='trilinear', align_corners=True)
            multi_sr = [sr1, sr2]
            multi_hr = [hr, F.interpolate(hr, size=sr2.shape[2:], mode='trilinear', align_corners=True)]
            
            # 生成多尺度中间特征
            def get_features(x):
                _, spectral, spatial = dual_split(x)
                enhanced_spectral = mlp_enhancer.spectral_mlp(spectral)
                enhanced_spatial = mlp_enhancer.spatial_mlp(spatial)
                return cross_attention(enhanced_spectral, enhanced_spatial)
            
            # 多尺度特征
            sr_features = [get_features(sr1), get_features(sr2)]
            hr_features = [get_features(hr), get_features(multi_hr[1])]
            
            # 测试多尺度损失计算
            total_loss, loss_dict = total_loss_fn(multi_sr, multi_hr, sr_features, hr_features)
            
            # 验证损失有效性
            assert not torch.isnan(total_loss), "损失计算出现NaN"
            assert all(not torch.isnan(v) for v in loss_dict.values()), "子损失出现NaN"
            
            logger.info(f"多尺度损失函数测试通过，各损失值：{loss_dict}")
            break
            
    except Exception as e:
        logger.error(f"损失函数测试失败：{str(e)}")


if __name__ == "__main__":
    # 运行测试
    test_loss_functions()