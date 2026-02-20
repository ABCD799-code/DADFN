import torch
import os

# -------------------------- 训练参数配置 --------------------------
SCALE = 2  # 超分辨因子（×2）
BATCH_SIZE = 2  # 单GPU批量大小（双GPU总批量=4）
EPOCHS = 300  # 总训练轮数
INIT_LR =1e-3  # 初始学习率
MIN_LR = 1e-6  # 最小学习率（余弦退火下限）
WEIGHT_DECAY = 1e-5  # Adam优化器权重衰减
BETA1 = 0.9  # Adam一阶矩系数
BETA2 = 0.99  # Adam二阶矩系数

# -------------------------- 损失函数权重 --------------------------
L_DK_WEIGHT = 0.3  # 动态核损失权重α
L_MSpec_WEIGHT = 0.4  # 多尺度光谱损失权重β（光谱优先）
L_MSpat_WEIGHT = 0.3  # 多尺度空间损失权重γ

# -------------------------- 数据增强与划分 --------------------------
CAVE_ROOT = "./data/Harvard"  # CAVE数据集路径（含1.mat~31.mat）
CROP_SIZE = 128  # 训练子块大小（HR图像）
VAL_INTERVAL = 5  # 验证间隔（每5个epoch验证一次）
TRAIN_IDX = list(range(1, 22))  # 训练集图像索引（1~21）
VAL_IDX = list(range(22, 26))  # 验证集图像索引（22~25）
TEST_IDX = list(range(26, 32))  # 测试集图像索引（26~31）

# -------------------------- 多尺度光谱约束 --------------------------
SCALE_LEVELS = [1.0, 0.5, 0.25]  # 多尺度光谱约束尺度（原始、1/2、1/4）

# -------------------------- 设备配置 --------------------------
WORLD_SIZE = torch.cuda.device_count()  # GPU数量（自动获取）
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------- 日志与保存 --------------------------
SAVE_DIR = "./checkpoints"  # 模型保存路径
os.makedirs(SAVE_DIR, exist_ok=True)  # 自动创建文件夹
