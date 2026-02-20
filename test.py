import os
import torch
import numpy as np
import logging
from torch.utils.data import DataLoader
from data_preprocessing import CAVEDataset  # 导入你的数据集类
from metrics import calculate_psnr, calculate_ssim, calculate_sam, calculate_sid  # 导入指标函数
from train import DADFN  # 导入你的模型类（确保与训练时一致）

# -------------------------- 配置日志（便于记录结果） --------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('test_results.log'),  # 日志保存到文件
        logging.StreamHandler()  # 同时输出到控制台
    ]
)
logger = logging.getLogger(__name__)

# -------------------------- 配置参数（根据你的实验修改） --------------------------
class TestConfig:
    model_path = "./checkpoints/best_model_33.87.pth"  # 最佳模型权重路径
    cave_root = "/home/featurize/data/CAVE"  # CAVE数据集根目录（含1.mat~31.mat）
    scale = 2  # 超分辨因子（需与训练时一致）
    batch_size = 2  # 测试批大小（根据GPU显存调整）
    device = "cuda" if torch.cuda.is_available() else "cpu"  # 优先使用GPU
    bands = 31  # CAVE数据集波段数
    field_name = "ref"  # 高光谱图像在.mat文件中的字段名

# -------------------------- 测试主函数 --------------------------
def test():
    config = TestConfig()
    logger.info("="*50)
    logger.info("开始测试集评估（CAVE数据集最后6张图像）")
    logger.info(f"模型路径: {config.model_path}")
    logger.info(f"设备: {config.device}")
    logger.info(f"超分辨因子: {config.scale}")
    logger.info("="*50)

    # 1. 加载测试集数据
    logger.info("加载测试集数据...")
    test_dataset = CAVEDataset(
        root=config.cave_root,
        scale=config.scale,
        split='test',  # 对应最后6张图像（26~31.mat）
        field_name=config.field_name
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,  # 测试集不打乱，确保结果可复现
        num_workers=2,
        pin_memory=True if config.device == "cuda" else False
    )
    logger.info(f"测试集加载完成：共{len(test_dataset)}个样本，{len(test_loader)}个批次")

    # 2. 加载模型
    logger.info("加载模型...")
    model = DADFN().to(config.device)
    # 加载权重（忽略可能的键不匹配警告，确保模型结构一致）
    model.load_state_dict(torch.load(config.model_path, map_location=config.device), strict=True)
    model.eval()  # 切换到评估模式
    logger.info("模型加载完成")

    # 3. 计算测试集指标
    logger.info("开始计算指标...")
    metrics = {
        "psnr": 0.0,
        "ssim": 0.0,
        "sam": 0.0,
        "sid": 0.0,
        "batch_count": 0
    }

    with torch.no_grad():  # 关闭梯度计算，节省显存
        for batch_idx, (lr, hr) in enumerate(test_loader):
            # 数据预处理：添加通道维度（适配模型输入 [N, 1, BANDS, H, W]）
            #lr = lr.unsqueeze(1).to(config.device)  # 原始lr形状 [N, BANDS, H, W] → [N, 1, BANDS, H, W]
            #hr = hr.unsqueeze(1).to(config.device)
            # 修改后代码（直接使用已有通道维度）
            lr = lr.to(config.device)  # 此时lr形状为[N, 1, B, H, W]（5D）
            hr = hr.to(config.device)  # 此时hr形状为[N, 1, B, H, W]（5D）

            # 模型推理
            sr, _ = model(lr)  # 仅需超分辨结果sr

            # 计算当前批次指标并累加
            metrics["psnr"] += calculate_psnr(sr, hr, data_range=1.0)
            metrics["ssim"] += calculate_ssim(sr, hr, bands=config.bands, data_range=1.0)
            metrics["sam"] += calculate_sam(sr, hr)
            metrics["sid"] += calculate_sid(sr, hr)
            metrics["batch_count"] += 1

            # 打印批次进度
            if (batch_idx + 1) % 5 == 0:
                logger.info(f"完成批次 {batch_idx+1}/{len(test_loader)}")

    # 4. 计算平均指标
    avg_psnr = metrics["psnr"] / metrics["batch_count"]
    avg_ssim = metrics["ssim"] / metrics["batch_count"]
    avg_sam = metrics["sam"] / metrics["batch_count"]
    avg_sid = metrics["sid"] / metrics["batch_count"]

    # 5. 输出最终结果
    logger.info("\n" + "="*50)
    logger.info("CAVE测试集最终评估指标（6张图像）：")
    logger.info(f"PSNR: {avg_psnr:.2f} dB")
    logger.info(f"SSIM: {avg_ssim:.4f}")
    logger.info(f"SAM: {avg_sam:.4f} rad")
    logger.info(f"SID: {avg_sid:.4f}")
    logger.info("="*50)

    # 保存指标到文本文件（便于后续整理表格）
    with open("test_metrics.txt", "w") as f:
        f.write(f"PSNR: {avg_psnr:.2f} dB\n")
        f.write(f"SSIM: {avg_ssim:.4f}\n")
        f.write(f"SAM: {avg_sam:.4f} rad\n")
        f.write(f"SID: {avg_sid:.4f}\n")

if __name__ == "__main__":
    test()