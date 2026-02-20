import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import scipy.io
from torch.utils.data import DataLoader
from data_preprocessing import CAVEDataset  # 导入数据集类
from scipy.ndimage import zoom  # 用于二维插值
from train import DADFN  # 导入你的模型类
# 若有其他Baseline模型（如HyperSR、SRCNN），需导入其模型类
import sys
sys.path.append("/home/featurize/work/EDSR/")
from edsr import EDSR
# from hypersr import HyperSR
# from srcnn3d import SRCNN3D

import torch.nn as nn
import torch.nn.functional as F

# 设备配置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 加载EDSR模型
def load_edsr_model(checkpoint_path):
    model = Net().to(device)
    # 加载预训练权重
    model.load_state_dict(torch.load(checkpoint_path, map_location=device)['state_dict'] if 'state_dict' in torch.load(checkpoint_path) else torch.load(checkpoint_path, map_location=device).state_dict())
    model.eval()  # 切换到评估模式
    return model

# 初始化EDSR模型（替换为你的模型权重路径）
edsr_checkpoint = "/home/featurize/work/EDSR/EDSR-master/checkpoints/model_edsr.pth"
edsr_model = load_edsr_model(edsr_checkpoint)


def edsr_super_resolve(model, lr_image_path, scale=4):
    # 图像预处理
    transform = transforms.Compose([
        transforms.ToTensor(),
        # EDSR训练时使用了均值偏移，推理时需保持一致
    ])
    
    # 读取LR图像
    lr_img = Image.open(lr_image_path).convert('RGB')
    lr_tensor = transform(lr_img).unsqueeze(0).to(device)  # 增加批次维度
    
    # 推理（关闭梯度计算）
    with torch.no_grad():
        sr_tensor = model(lr_tensor)
    
    # 后处理：转换为PIL图像
    sr_np = sr_tensor.squeeze(0).cpu().numpy()  # 移除批次维度
    sr_np = np.transpose(sr_np, (1, 2, 0))  # (C, H, W) -> (H, W, C)
    sr_np = np.clip(sr_np * 255.0, 0, 255).astype(np.uint8)  # 缩放至0-255
    sr_img = Image.fromarray(sr_np)
    
    return sr_img

# -------------------------- 配置参数（根据你的环境修改） --------------------------
class Config:
    # 数据配置
    cave_root = "/home/featurize/data/CAVE"  # CAVE数据集根目录
    test_image_idx = 26  # 测试集图像索引（如26.mat）
    rgb_bands = (20, 10, 5)  # 伪彩色波段组合（R=21, G=11, B=6，索引从0开始）
    scale = 2  # 超分辨因子
    field_name = "HSI"  # .mat文件中高光谱图像的字段名
    
    # 模型配置（替换为你的模型和Baseline模型路径）
    model_paths = {
        "DADFN": "./checkpoints/best_model_33.87.pth",  # 你的最佳模型
        "EDSR": "/home/featurize/work/EDSR/EDSR-master/checkpoints/model_edsr.pth",  # 若有HyperSR模型
        #"SRCNN(3D)": "./checkpoints/baseline_srcnn3d.pth"  # 若有SRCNN模型
    }
    
    # 局部放大区域（根据图像内容调整，确保包含丰富细节）
    zoom_region = (100, 250, 150, 300)  # (x1, x2, y1, y2)，即裁剪[x1:x2, y1:y2]区域
    
    # 输出配置
    save_path = "./visual_results"  # 结果保存路径
    dpi = 300  # 图像分辨率
    figsize = (16, 8)  # 总图像尺寸（宽×高）

# -------------------------- 工具函数 --------------------------
def load_hsi(mat_path, field_name="HSI"):
    """加载高光谱图像（.mat文件）"""
    mat = scipy.io.loadmat(mat_path)
    hsi = mat[field_name].astype(np.float32)  # 形状 [H, W, BANDS]
    hsi = np.transpose(hsi, (2, 0, 1))  # 转换为 [BANDS, H, W]
    hsi = hsi / hsi.max()  # 归一化到[0,1]
    return hsi

def hsi_to_rgb(hsi, rgb_bands):
    """将高光谱图像转换为伪彩色RGB图像"""
    r = hsi[rgb_bands[0]]
    g = hsi[rgb_bands[1]]
    b = hsi[rgb_bands[2]]
    rgb = np.stack([r, g, b], axis=-1)  # [H, W, 3]
    # 归一化到[0,1]以保证颜色显示一致
    rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)
    return rgb

def load_model(model_name, model_path, device):
    """加载模型（根据模型名称选择对应类）"""
    if model_name == "DADFN":
        model = DADFN().to(device)
    elif model_name == "EDSR":
        model =  EDSR(scale=2, num_bands=31, num_features=64, num_blocks=16).to(device)
    # elif model_name == "SRCNN(3D)":
    #     model = SRCNN3D().to(device)
    else:
        raise ValueError(f"未知模型: {model_name}")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model

def get_reconstruction(model, lr, device):
    """获取模型重建结果"""
    with torch.no_grad():
        lr_tensor = torch.tensor(lr).unsqueeze(0).unsqueeze(0).to(device)  # [1,1,BANDS,H,W]
        sr_tensor, _ = model(lr_tensor)  # 模型输出
        sr = sr_tensor.squeeze().cpu().numpy()  # [BANDS, H, W]
    return sr

# -------------------------- 主程序 --------------------------
def generate_visual_comparison():
    config = Config()
    os.makedirs(config.save_path, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    # 1. 加载测试图像（LR和HR）
    test_mat_path = os.path.join(config.cave_root, f"{config.test_image_idx}.mat")
    hr_hsi = load_hsi(test_mat_path, config.field_name)  # [BANDS, H, W]
    #h, w = hr_hsi.shape[1], hr_hsi.shape[2]

    # 定义图像高度和宽度变量
    hr_h = hr_hsi.shape[1]  # 高光谱图像的高度（H）
    hr_w = hr_hsi.shape[2]  # 高光谱图像的宽度（W）
    
    # 生成LR（下采样）
    lr_hsi = hr_hsi[:, ::config.scale, ::config.scale]  # [BANDS, H/2, W/2]

    # 2. LR上采样到HR尺寸（使用双线性插值，支持二维）
    reconstructions = {}
    lr_upsampled = np.zeros_like(hr_hsi)  # [BANDS, H, W]
    for b in range(hr_hsi.shape[0]):
        # 对每个波段的二维图像进行上采样（scale倍）
        lr_upsampled[b] = zoom(
            lr_hsi[b],  # 输入二维图像 [H/2, W/2]
            zoom=config.scale,  # 放大倍数
            order=1  # 1=双线性插值（平滑效果好），0=最近邻
        )
    reconstructions["LR输入"] = lr_upsampled

    # 3. 加载模型并重建
    for model_name, model_path in config.model_paths.items():
        print(f"加载模型 {model_name}...")
        model = load_model(model_name, model_path, device)
        sr_hsi = get_reconstruction(model, lr_hsi, device)
        reconstructions[model_name] = sr_hsi

    # 4. 添加真值HR
    reconstructions["真值HR"] = hr_hsi

    # 5. 转换为伪彩色图像
    rgb_images = {
        name: hsi_to_rgb(hsi, config.rgb_bands)
        for name, hsi in reconstructions.items()
    }

    # 6. 生成局部放大图
    x1, x2, y1, y2 = config.zoom_region

    # 确保索引为整数且范围合法
    x1, x2, y1, y2 = map(int, [x1, x2, y1, y2])
    # 限制区域在图像范围内
    x1 = max(0, min(x1, hr_h-1))
    x2 = max(x1+1, min(x2, hr_h))  # 确保x2 > x1
    y1 = max(0, min(y1, hr_w-1))
    y2 = max(y1+1, min(y2, hr_w))  # 确保y2 > y1
    print(f"调整后的局部放大区域: x[{x1}:{x2}], y[{y1}:{y2}]")
    
    # 生成局部放大图
    zoom_images = {}
    for name in rgb_images:
        rgb_img = rgb_images[name]  # 获取RGB图像（[H, W, 3]）
        zoom_img = rgb_img[x1:x2, y1:y2]  # 切片放大区域
        zoom_images[name] = zoom_img

    # 7. 绘制对比图（上：全局图；下：局部放大图）
    plt.rcParams.update({
        "font.family":"sans-serif",  # 系统默认无衬线字体（如DejaVu Sans）
        "font.size": 14,
        "axes.titlesize": 16,
        "axes.edgecolor": "black",
        "axes.linewidth": 1.5,
        "axes.unicode_minus": False  # 避免负号显示异常
    })

    num_models = len(rgb_images)
    fig, axes = plt.subplots(2, num_models, figsize=config.figsize)  # 2行（全局+放大）

    # 绘制全局图（第1行）
    for col, (name, rgb_img) in enumerate(rgb_images.items()):
        axes[0, col].imshow(rgb_img)
        axes[0, col].set_title(name, pad=10)
        axes[0, col].axis("off")  # 隐藏坐标轴

    # 绘制局部放大图（第2行）
    for col, (name, zoom_img) in enumerate(zoom_images.items()):
        axes[1, col].imshow(zoom_img)
        axes[1, col].axis("off")
        # 在第一列标注“局部放大”
        if col == 0:
            axes[1, col].text(-0.1, 0.5, "Zoomed In", transform=axes[1, col].transAxes,
                             va="center", ha="right", rotation=90, fontsize=14)

    # 添加整体标题
    plt.suptitle(
        f"Super-Resolution Results of Test Image {config.test_image_idx}.mat "
        f"(Pseudocolor: R={config.rgb_bands[0]+1}, G={config.rgb_bands[1]+1}, B={config.rgb_bands[2]+1})",
        y=0.98, fontsize=18
    )

    # 调整布局并保存
    plt.tight_layout()
    save_file = os.path.join(config.save_path, f"visual_comparison_{config.test_image_idx}.pdf")
    plt.savefig(save_file, dpi=config.dpi, bbox_inches="tight")
    print(f"Visual comparison saved to: {save_file}")
    plt.show()

if __name__ == "__main__":
    generate_visual_comparison()
