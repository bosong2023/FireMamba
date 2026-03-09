"""
数据读取模块
功能：读取Landsat8卫星图像和对应的火点标签数据
实现原理：
1. 支持读取tif格式的多波段卫星图像
2. 支持读取tif格式的二值标签图像（0和1）
3. 实现数据预处理和增强功能
4. 支持多波段组合选择（默认使用765波段）
注意事项：
1. 确保图像和标签的尺寸一致
2. 数据路径需要正确设置
3. 波段索引从0开始计数
"""

import os
import numpy as np
from PIL import Image
import rasterio
from torch.utils.data import Dataset
import torch
import torchvision.transforms as transforms


class LandsatFireDataset(Dataset):
    """Landsat8火点识别数据集"""
    
    def __init__(self, image_dir, mask_dir,  bands=[7, 6, 5], transform=None, target_size=(256, 256)):
        """
        初始化数据集
        Args:
            img_dir: 原始图像文件夹路径
            mask_dir: 标签图像文件夹路径  
            bands: 选择的波段组合（默认[6,5,4]对应765波段）
            transform: 数据变换
            target_size: 目标图像尺寸
        """
        self.img_dir = image_dir
        self.mask_dir = mask_dir
        self.bands = bands
        self.transform = transform
        
        # 获取所有图像文件名
        self.img_files = [f for f in os.listdir(self.img_dir) if f.endswith('.tif')]
        self.img_files.sort()
        
    def __len__(self):
        return len(self.img_files)
    
    def read_tif(self, file_path, bands=None):
        """读取tif文件"""
        with rasterio.open(file_path) as src:
            if bands is None:
                # 读取所有波段
                data = src.read()
            else:
                # 读取指定波段
                data = src.read(bands)
            return data
        
    def __getitem__(self, idx):
        """获取单个数据样本"""
        # 读取图像文件
        img_name = self.img_files[idx]
        img_path = os.path.join(self.img_dir, img_name)
        # 构建掩码文件名（添加_mask后缀）
        #mask_name = img_name.replace('.tif', '_mask.tif')
        mask_path = os.path.join(self.mask_dir, img_name)
        
        # 读取多波段图像
        image = self.read_tif(img_path, self.bands)  # rasterio波段从1开始
        
        # 读取标签图像
        mask = self.read_tif(mask_path)
        if len(mask.shape) > 2:
            mask = mask[0]  # 只取第一个波段
            
        # 调整尺寸
        #image = self.resize_data(image, self.target_size)
        #mask = self.resize_data(mask, self.target_size)
        
        
        # 转换为tensor
        image = torch.from_numpy(image.astype(np.float32))
        mask = torch.from_numpy(mask.astype(np.int64))
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)
            
        return image, mask


def create_dataloaders(img_dir, mask_dir, batch_size=4,  bands=[7, 6, 5], 
                      train_split=0.8, val_split=0.1, target_size=(256, 256)):
    """
    创建数据加载器
    Args:
        img_dir: 图像文件夹路径
        mask_dir: 标签文件夹路径
        batch_size: 批次大小
        bands: 波段组合
        train_split: 训练集比例
        val_split: 验证集比例
        target_size: 目标尺寸
    Returns:
        train_loader, val_loader, test_loader
    """
    
    # 创建数据集
    dataset = LandsatFireDataset(img_dir, mask_dir, bands=bands, target_size=target_size)
    
    # 计算数据集大小
    total_size = len(dataset)
    train_size = int(total_size * train_split)
    val_size = int(total_size * val_split)
    test_size = total_size - train_size - val_size
    
    # 随机划分数据集
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size, test_size]
    )
    
    # 创建数据加载器
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )
    
    return train_loader, val_loader, test_loader


class LandsatFireDatasetWithNames(LandsatFireDataset):
    """Landsat8火点识别数据集 - 带图像名称返回版本"""
    
    def __getitem__(self, idx):
        """获取单个数据样本，额外返回图像名称"""
        # 读取图像文件
        img_name = self.img_files[idx]
        img_path = os.path.join(self.img_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name)
        
        # 读取多波段图像
        image = self.read_tif(img_path, self.bands)
        
        # 读取标签图像
        mask = self.read_tif(mask_path)
        if len(mask.shape) > 2:
            mask = mask[0]  # 只取第一个波段
            
        # 转换为tensor
        image = torch.from_numpy(image.astype(np.float32))
        mask = torch.from_numpy(mask.astype(np.int64))
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)
            
        return image, mask, img_name  # 返回图像名称


if __name__ == "__main__":
    TRAIN_IMG_DIR = "G:\Asia\\newAsia_split\\train\images"
    TRAIN_MASK_DIR = "G:\Asia\\newAsia_split\\train\labels"
    VAL_IMG_DIR = "G:\Asia\\newAsia_split\\val\images"
    VAL_MASK_DIR= "G:\Asia\\newAsia_split\\val\labels"
    dataset = LandsatFireDataset(VAL_IMG_DIR, VAL_MASK_DIR, bands=[7, 6, 5])
    print(f"LandsatFireDataset 样本数: {len(dataset)}")
    print(f"第一个样本的图像形状: {dataset[0][0].shape}")
    print(f"第一个样本的标签形状: {dataset[0][1].shape}")