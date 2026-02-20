#定量指标计算代码
#包含高光谱超分辨核心指标（PSNR、SSIM、SAM、SID）的 PyTorch 实现

import torch
import torch.nn.functional as F
import math

def calculate_psnr(sr, hr, data_range=1.0):
    """
    计算峰值信噪比（PSNR），适配高光谱图像（多波段）
    :param sr: 超分辨结果，形状 (N, 1, BANDS, H, W)
    :param hr: 高分辨率真值，形状 (N, 1, BANDS, H, W)
    :param data_range: 数据范围（如归一化后为1.0）
    :return: 平均PSNR值（按波段和样本平均）
    """
    # 展平空间维度，计算MSE（按波段和样本）
    mse = F.mse_loss(sr, hr, reduction='none')  # (N,1,B,H,W)
    mse = mse.squeeze(1).mean(dim=(2,3))  # (N,B)：每个样本每个波段的MSE
    psnr = 10 * torch.log10((data_range ** 2) / (mse + 1e-8))  # 避免除以0
    return psnr.mean().item()  # 所有样本所有波段的平均PSNR


def calculate_ssim(sr, hr, window_size=11, data_range=1.0, bands=31):
    """
    计算结构相似性（SSIM），适配高光谱图像（多波段分组计算）
    :param sr: 超分辨结果，形状 (N, 1, BANDS, H, W)
    :param hr: 高分辨率真值，形状 (N, 1, BANDS, H, W)
    :param window_size: 局部窗口大小
    :param data_range: 数据范围
    :param bands: 高光谱波段数（默认31）
    :return: 平均SSIM值
    """
    # 调整形状：(N,1,B,H,W) → (N,B,1,H,W)，适配分组卷积（按波段分组）
    sr = sr.permute(0, 2, 1, 3, 4).contiguous()
    hr = hr.permute(0, 2, 1, 3, 4).contiguous()

    # 生成高斯窗口（适配3D卷积，窗口仅作用于空间维度）
    gauss = torch.exp(-(torch.arange(window_size) - window_size//2) ** 2 / (2 * 1.5 ** 2))
    gauss = gauss / gauss.sum()
    window = gauss.view(1, 1, 1, window_size, 1) * gauss.view(1, 1, 1, 1, window_size)
    window = window.repeat(bands, 1, 1, 1, 1).to(sr.device)  # (B,1,1,Ws,Ws)

    # 计算局部均值（分组卷积，每个波段独立计算）
    mu_sr = F.conv3d(sr, window, padding=(0, window_size//2, window_size//2), groups=bands)
    mu_hr = F.conv3d(hr, window, padding=(0, window_size//2, window_size//2), groups=bands)

    # 计算局部方差和协方差
    mu_sr_sq = mu_sr ** 2
    mu_hr_sq = mu_hr ** 2
    mu_sr_hr = mu_sr * mu_hr

    sigma_sr_sq = F.conv3d(sr**2, window, padding=(0, window_size//2, window_size//2), groups=bands) - mu_sr_sq
    sigma_hr_sq = F.conv3d(hr**2, window, padding=(0, window_size//2, window_size//2), groups=bands) - mu_hr_sq
    sigma_sr_hr = F.conv3d(sr*hr, window, padding=(0, window_size//2, window_size//2), groups=bands) - mu_sr_hr

    # SSIM计算（添加稳定性常数）
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    ssim = ((2 * mu_sr_hr + C1) * (2 * sigma_sr_hr + C2)) / ((mu_sr_sq + mu_hr_sq + C1) * (sigma_sr_sq + sigma_hr_sq + C2))
    return ssim.mean().item()  # 所有样本所有波段的平均SSIM


def calculate_sam(sr, hr):
    """
    计算光谱角映射（SAM），衡量光谱保真度（单位：弧度，值越小越好）
    :param sr: 超分辨结果，形状 (N, 1, BANDS, H, W)
    :param hr: 高分辨率真值，形状 (N, 1, BANDS, H, W)
    :return: 平均SAM值
    """
    # 展平为“样本-像素-波段”格式：(N*H*W, BANDS)
    sr_flat = sr.squeeze(1).permute(0, 2, 3, 1).contiguous().view(-1, sr.shape[2])
    hr_flat = hr.squeeze(1).permute(0, 2, 3, 1).contiguous().view(-1, hr.shape[2])

    # 计算光谱向量的余弦相似度（避免除以0）
    sr_norm = F.normalize(sr_flat, dim=1, p=2)
    hr_norm = F.normalize(hr_flat, dim=1, p=2)
    cos_sim = torch.clamp(torch.sum(sr_norm * hr_norm, dim=1), -1.0 + 1e-8, 1.0 - 1e-8)

    # 计算光谱角（arccos）并求平均
    sam = torch.acos(cos_sim)
    return sam.mean().item()


def calculate_sid(sr, hr, eps=1e-8):
    """
    计算光谱信息散度（SID），衡量光谱分布差异（值越小越好）
    :param sr: 超分辨结果，形状 (N, 1, BANDS, H, W)
    :param hr: 高分辨率真值，形状 (N, 1, BANDS, H, W)
    :return: 平均SID值
    """
    # 展平为“样本-像素-波段”格式，并归一化到[eps, 1]（避免log(0)）
    sr_flat = sr.squeeze(1).permute(0, 2, 3, 1).contiguous().view(-1, sr.shape[2])
    hr_flat = hr.squeeze(1).permute(0, 2, 3, 1).contiguous().view(-1, hr.shape[2])

    # 光谱向量归一化（每个像素的光谱和为1）
    sr_norm = (sr_flat + eps) / (torch.sum(sr_flat + eps, dim=1, keepdim=True))
    hr_norm = (hr_flat + eps) / (torch.sum(hr_flat + eps, dim=1, keepdim=True))

    # 计算SID（KL散度的对称形式）
    kl1 = torch.sum(sr_norm * torch.log(sr_norm / hr_norm), dim=1)
    kl2 = torch.sum(hr_norm * torch.log(hr_norm / sr_norm), dim=1)
    sid = kl1 + kl2
    return sid.mean().item()


# -------------------------- 指标测试（验证正确性） --------------------------
def test_metrics():
    """测试指标计算函数是否正常工作"""
    # 生成模拟数据（N=2, C=1, B=31, H=128, W=128）
    sr = torch.randn(2, 1, 31, 128, 128).clamp(0, 1).cuda()
    hr = torch.randn(2, 1, 31, 128, 128).clamp(0, 1).cuda()

    # 计算各指标
    psnr = calculate_psnr(sr, hr)
    ssim = calculate_ssim(sr, hr)
    sam = calculate_sam(sr, hr)
    sid = calculate_sid(sr, hr)

    # 验证指标值合理性
    assert psnr > 0, "PSNR计算错误（值应大于0）"
    assert 0 < ssim < 1, "SSIM计算错误（值应在0-1之间）"
    assert 0 < sam < math.pi/2, "SAM计算错误（值应在0-π/2弧度之间）"
    assert sid >= 0, "SID计算错误（值应非负）"

    print(f"指标测试通过：")
    print(f"PSNR: {psnr:.2f} dB, SSIM: {ssim:.4f}, SAM: {sam:.4f} rad, SID: {sid:.4f}")


if __name__ == "__main__":
    test_metrics()
