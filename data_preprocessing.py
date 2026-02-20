# data_preprocessing.py
import os
import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.io import loadmat
from scipy.ndimage import convolve
import random
from tqdm import tqdm
import logging

# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# 全局参数（可根据实际环境修改）
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CAVE_ROOT = "/home/featurize/data/Harvard"  # 1.mat~31.mat存放目录
CROP_SIZE = 128         # HR子块尺寸
SCALE = 2               # 超分辨因子
BANDS = 31              # 高光谱波段数
BATCH_SIZE = 2          # 批量大小定义


def generate_dynamic_blur_kernel(kernel_size_range=(5, 25), sigma_range=(0.5, 2.5)):
    """生成动态模糊核（用于HR退化）"""
    while True:
        sigma = random.uniform(*sigma_range)
        kernel_size = random.choice([k for k in range(kernel_size_range[0], kernel_size_range[1]+1) if k % 2 == 1])
        center = kernel_size // 2
        kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
        for i in range(kernel_size):
            for j in range(kernel_size):
                kernel[i, j] = np.exp(-((i - center)**2 + (j - center)** 2) / (2 * sigma**2))
        if kernel.sum() < 1e-8:
            continue
        kernel /= kernel.sum()
        return kernel


def add_dynamic_noise(img, sigma_range=(0.001, 0.01)):
    """为图像添加动态高斯噪声（保持[0,1]范围）"""
    sigma = random.uniform(*sigma_range)
    noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
    return np.clip(img + noise, 0.0, 1.0)


def augment_subblock(subblock):
    """对单个子块进行随机数据增强（翻转和旋转）"""
    # 随机水平翻转 (50%概率)
    if random.random() > 0.5:
        subblock = np.flip(subblock, axis=2)  # 沿宽度维度翻转
    
    # 随机垂直翻转 (50%概率)
    if random.random() > 0.5:
        subblock = np.flip(subblock, axis=1)  # 沿高度维度翻转
    
    # 随机旋转 (0°, 90°, 180°, 270°)
    rot_k = random.choice([0, 1, 2, 3])
    if rot_k > 0:
        subblock = np.rot90(subblock, k=rot_k, axes=(1, 2))  # 沿空间维度旋转
    
    return subblock


class CAVEDataset(Dataset):
    """CAVE数据集预处理类（生成LR-HR对子块）"""
    def __init__(self, root=CAVE_ROOT, scale=SCALE, split='train', 
                 field_name='ref', use_augmentation=True):
        """
        Args:
            split: 数据集划分类型，可选'train'/'val'/'test'
            use_augmentation: 是否使用数据增强（仅对训练集有效）
        """
        self.root = root
        self.scale = scale
        self.split = split
        self.field_name = field_name
        self.use_augmentation = use_augmentation and (split == 'train')  # 仅训练集增强
        self.hr_data, self.lr_data = self._load_and_preprocess()

    def _load_single_hsi(self, file_path):
        """加载单个.mat文件的高光谱数据（H, W, 31）→（31, H, W）"""
        mat_data = loadmat(file_path)
        if self.field_name not in mat_data:
            raise KeyError(f"文件{file_path}中无'{self.field_name}'字段")
        
        hsi = mat_data[self.field_name]
        hsi = np.squeeze(hsi)  # 移除冗余维度
        if hsi.ndim != 3 or hsi.shape[-1] != BANDS:
            raise ValueError(f"文件{file_path}形状错误，需为(H,W,31)，实际为{hsi.shape}")
        
        # 转置为（31, H, W）并归一化到[0,1]
        hsi = np.transpose(hsi, (2, 0, 1)).astype(np.float32)
        #增强归一化鲁棒性，避免除以 0  2025-10-28
        max_val = np.max(hsi)
        if max_val < 1e-8:  # 防止除以0
            logger.warning(f"文件 {file_path} 数据值接近0，可能异常")
            max_val = 1e-8
        hsi = hsi / max_val  # 归一化到 [0, 1]
        return hsi #/ np.max(hsi)

    def _crop_subblocks(self, img, crop_size, stride):
        """裁剪子块：（31, H, W）→ 列表[(31, crop_size, crop_size)]"""
        bands, h, w = img.shape
        if h < crop_size or w < crop_size:
            raise ValueError(f"图像尺寸({h}×{w})小于裁剪尺寸({crop_size}×{crop_size})")
        
        subblocks = []
        for i in range(0, h - crop_size + 1, stride):
            for j in range(0, w - crop_size + 1, stride):
                subblocks.append(img[:, i:i+crop_size, j:j+crop_size])
        return subblocks

    def _degrade_hr_to_lr(self, hr_subblock):
        """HR子块退化：模糊→下采样→加噪声"""
        kernel = generate_dynamic_blur_kernel()
        blurred = np.zeros_like(hr_subblock)
        for b in range(BANDS):
            blurred[b] = convolve(hr_subblock[b], kernel, mode='nearest')
        lr_down = blurred[:, ::self.scale, ::self.scale]  # 下采样
        return add_dynamic_noise(lr_down)  # 加噪声

    def _load_and_preprocess(self):
        """加载数据并生成LR-HR对子块"""
        logger.info(f"预处理{self.split}集...")
        
        # 按21-4-6划分图像索引 (1-based)
        if self.split == 'train':
            file_indices = list(range(1, 22))  # 1-21
        elif self.split == 'val':
            file_indices = list(range(22, 26))  # 22-25
        elif self.split == 'test':
            file_indices = list(range(26, 32))  # 26-31
        else:
            raise ValueError(f"无效的划分类型: {self.split}，可选'train'/'val'/'test'")
        
        file_list = [f"{i}.mat" for i in file_indices]
        missing_files = [f for f in file_list if not os.path.exists(os.path.join(self.root, f))]
        if missing_files:
            raise FileNotFoundError(f"缺少文件：{missing_files}")
        
        # 加载所有文件并裁剪子块
        all_hr_subblocks = []
        for file_name in tqdm(file_list, desc="加载文件并裁剪"):
            file_path = os.path.join(self.root, file_name)
            hsi = self._load_single_hsi(file_path)
            subblocks = self._crop_subblocks(hsi, CROP_SIZE, CROP_SIZE//2)  # 50%重叠
            
            # 对训练集子块应用数据增强
            if self.use_augmentation:
                augmented_subblocks = []
                for sub in subblocks:
                    # 每个子块生成一个增强版本
                    augmented = augment_subblock(sub)
                    augmented_subblocks.append(augmented)
                subblocks.extend(augmented_subblocks)  # 原始+增强
                
            all_hr_subblocks.extend(subblocks)
        
        # 生成LR子块
        selected_lr = [self._degrade_hr_to_lr(hr) for hr in tqdm(all_hr_subblocks, desc="生成LR子块")]
        
        # 转换为Tensor（形状：(N, 31, H, W)）
        hr_tensor = torch.tensor(np.stack(all_hr_subblocks), dtype=torch.float32)
        lr_tensor = torch.tensor(np.stack(selected_lr), dtype=torch.float32)
        logger.info(f"预处理完成：HR={hr_tensor.shape}，LR={lr_tensor.shape}")
        return hr_tensor, lr_tensor

    def __len__(self):
        return len(self.hr_data)

    def __getitem__(self, idx):
        # 默认已在CPU，但明确不移动到GPU
        return self.lr_data[idx].unsqueeze(0), self.hr_data[idx].unsqueeze(0)


# 测试代码（单独运行时验证预处理是否正常）
if __name__ == "__main__":
    try:
        # 测试训练集加载
        train_dataset = CAVEDataset(
            split='train',
            field_name='ref'
        )
        logger.info(f"训练集样本数：{len(train_dataset)}")
        
        # 测试验证集加载
        val_dataset = CAVEDataset(
            split='val',
            field_name='ref',
            use_augmentation=False
        )
        logger.info(f"验证集样本数：{len(val_dataset)}")
        
        # 测试测试集加载
        test_dataset = CAVEDataset(
            split='test',
            field_name='ref',
            use_augmentation=False
        )
        logger.info(f"测试集样本数：{len(test_dataset)}")
        
        # 验证数据形状
        lr, hr = train_dataset[0]
        logger.info(f"单个样本形状 - LR: {lr.shape}, HR: {hr.shape}")
    except Exception as e:
        logger.error(f"预处理测试失败：{str(e)}")