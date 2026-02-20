import os
import time
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import CosineAnnealingLR
import logging
from config import *
from data_preprocessing import CAVEDataset
from loss_functions import TotalLoss
from metrics import calculate_psnr, calculate_ssim, calculate_sam, calculate_sid
# 导入模型组件（确保与你的模块文件名一致）
from DualChannelSplit import DualChannelSplit
from mlp_module import DualMLPEnhancer
from cross_attention import DynamicFusion

# 配置日志（仅主进程打印）
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DADFN(nn.Module):
    """完整模型：双通道分离+MLP增强+交叉注意力融合+超分辨头"""
    def __init__(self):
        super().__init__()
        self.dual_split = DualChannelSplit()
        self.mlp_enhancer = DualMLPEnhancer()
        self.cross_attention = DynamicFusion()
        # 超分辨重建头
        self.sr_head = nn.Sequential(
            nn.Conv3d(128, 64, kernel_size=(3,3,3), padding=(1,1,1)),
            nn.ReLU(inplace=True),
            nn.Conv3d(64, 1, kernel_size=(1,1,1))  # 输出1个通道（匹配输入格式）
        )
        # 上采样层（光谱维度不变，空间×scale）
        self.upsampler = nn.Upsample(
            scale_factor=(1, SCALE, SCALE),
            mode='trilinear',
            align_corners=True
        )

    def forward(self, lr):
        # 双通道分离（假设输出为：(共享特征, 光谱特征, 空间特征)）
        _, spectral, spatial = self.dual_split(lr)
        # MLP增强光谱和空间特征
        enhanced_spectral = self.mlp_enhancer.spectral_mlp(spectral)
        enhanced_spatial = self.mlp_enhancer.spatial_mlp(spatial)
        # 交叉注意力融合
        fused_feat = self.cross_attention(enhanced_spectral, enhanced_spatial)
        # 上采样特征
        up_feat = self.upsampler(fused_feat)
        # 超分辨输出
        sr = self.sr_head(up_feat)
        sr = torch.sigmoid(sr)
        return sr, fused_feat

def setup(rank, world_size):
    """初始化分布式训练环境"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '29501' #端口可自行指定
    dist.init_process_group('nccl', rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)  # 绑定GPU设备

def cleanup():
    """清理分布式环境"""
    dist.destroy_process_group()

def validate(model, val_loader, rank):
    """验证函数：计算PSNR/SSIM/SAM/SID指标"""
    model.eval()
    metrics = {'psnr': [], 'ssim': [], 'sam': [], 'sid': []}
    
    with torch.no_grad():
        for lr, hr in val_loader:
            lr, hr = lr.to(rank), hr.to(rank)  # (N,1,B,H,W)
            sr, _ = model(lr)  # 前向传播
            
            # 计算指标并添加到列表
            metrics['psnr'].append(calculate_psnr(sr, hr))
            metrics['ssim'].append(calculate_ssim(sr, hr, bands=hr.shape[2]))
            metrics['sam'].append(calculate_sam(sr, hr))
            metrics['sid'].append(calculate_sid(sr, hr))
    
    # 计算平均指标
    avg_metrics = {k: sum(v)/len(v) for k, v in metrics.items()}
    return avg_metrics

def train(rank, world_size):
    """训练主函数"""
    setup(rank, world_size)
    if rank == 0:
        logger.info(f"分布式训练初始化完成，总GPU数: {world_size}")

    # 1. 加载数据集
    train_dataset = CAVEDataset(split='train', use_augmentation=True)
    val_dataset = CAVEDataset(split='val', use_augmentation=False)
    
    # 分布式采样器（确保各GPU数据不重复）
    train_sampler = DistributedSampler(train_dataset, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, shuffle=False)
    
    # 数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=train_sampler,
        num_workers=4,
        pin_memory=True,
        drop_last=True  # 丢弃最后一个不完整的batch
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        sampler=val_sampler,
        num_workers=2,
        pin_memory=True
    )

    # 2. 初始化模型、损失函数、优化器
    model = DADFN().to(rank)
    ddp_model = DDP(
        model,
        device_ids=[rank],
        find_unused_parameters=True  # 允许未使用的参数（消融实验兼容）
    )
    criterion = TotalLoss().to(rank)
    optimizer = optim.Adam(
        ddp_model.parameters(),
        lr=INIT_LR,
        betas=(BETA1, BETA2),
        weight_decay=WEIGHT_DECAY
    )
    # 学习率调度：前200 epoch固定1e-4，200-300 epoch余弦退火至1e-6
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=100,  # 退火周期（100 epoch）
        eta_min=MIN_LR,
        last_epoch=-1
    )

    # 3. 训练循环
    best_psnr = 0.0  # 最佳验证PSNR
    for epoch in range(EPOCHS):
        # 设置采样器epoch（确保shuffle生效）
        train_sampler.set_epoch(epoch)
        ddp_model.train()
        epoch_loss = 0.0
        start_time = time.time()

        # 训练阶段
        for lr, hr in train_loader:
            lr, hr = lr.to(rank), hr.to(rank)
            optimizer.zero_grad()

            # 前向传播
            sr, sr_feat = ddp_model(lr)
            # 生成HR特征（用于动态核损失）
            _, hr_spectral, hr_spatial = ddp_model.module.dual_split(hr)
            hr_enhanced_spectral = ddp_model.module.mlp_enhancer.spectral_mlp(hr_spectral)
            hr_enhanced_spatial = ddp_model.module.mlp_enhancer.spatial_mlp(hr_spatial)
            hr_feat = ddp_model.module.cross_attention(hr_enhanced_spectral, hr_enhanced_spatial)

            # 计算损失
            #loss, (dk_loss, spec_loss, spat_loss) = criterion(sr, hr, sr_feat, hr_feat)
            loss, _ = criterion(sr, hr, sr_feat, hr_feat)
            epoch_loss += loss.item()

            # 反向传播与参数更新
            loss.backward()
            optimizer.step()

        # 学习率调度（200 epoch后开始退火）
        if epoch >= 200:
            scheduler.step()

        # 打印训练损失（仅主进程）
        avg_loss = epoch_loss / len(train_loader)
        if rank == 0:
            current_lr = optimizer.param_groups[0]['lr']
            logger.info(
                f"Epoch {epoch+1}/{EPOCHS} | "
                f"平均损失: {avg_loss:.6f} | "
                f"学习率: {current_lr:.8f} | "
                f"耗时: {time.time()-start_time:.2f}s"
            )

        # 验证环节（每VAL_INTERVAL个epoch）
        if (epoch + 1) % VAL_INTERVAL == 0:
            if rank == 0:
                logger.info("开始验证...")
            val_metrics = validate(ddp_model, val_loader, rank)
            
            # 打印验证指标（仅主进程）
            if rank == 0:
                logger.info(
                    f"验证指标 | "
                    f"PSNR: {val_metrics['psnr']:.2f} dB | "
                    f"SSIM: {val_metrics['ssim']:.4f} | "
                    f"SAM: {val_metrics['sam']:.4f} rad | "
                    f"SID: {val_metrics['sid']:.4f}"
                )
                
                # 保存最佳模型
                if val_metrics['psnr'] > best_psnr:
                    best_psnr = val_metrics['psnr']
                    save_path = os.path.join(SAVE_DIR, f"HARVARD_best_model_{best_psnr:.2f}.pth")
                    torch.save(ddp_model.module.state_dict(), save_path)
                    logger.info(f"保存最佳模型至: {save_path}")

    # 训练结束：保存最终模型（仅主进程）
    if rank == 0:
        final_path = os.path.join(SAVE_DIR, "HARVARD_final_model.pth")
        torch.save(ddp_model.module.state_dict(), final_path)
        logger.info(f"训练完成，最终模型保存至: {final_path}")

    cleanup()

if __name__ == "__main__":
    # 启动多进程训练（每个GPU一个进程）
    torch.multiprocessing.spawn(
        train,
        args=(WORLD_SIZE,),
        nprocs=WORLD_SIZE,
        join=True
    )