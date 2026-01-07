#!/usr/bin/env python3
"""
数据下载脚本
下载并解压MovieLens-1M数据集
"""

import os
import urllib.request
import zipfile
import shutil
import logging

def download_movielens_data(data_dir: str = "../data/raw/"):
    """
    下载MovieLens-1M数据集
    
    Args:
        data_dir: 数据存储目录
    """
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # 确保目录存在
    os.makedirs(data_dir, exist_ok=True)
    
    # MovieLens-1M数据集URL
    url = "http://files.grouplens.org/datasets/movielens/ml-1m.zip"
    zip_path = os.path.join(data_dir, "ml-1m.zip")
    extract_path = os.path.join(data_dir, "ml-1m")
    
    try:
        # 检查是否已经下载
        if os.path.exists(os.path.join(data_dir, "ratings.dat")):
            logger.info("数据集已存在，跳过下载")
            return
        
        # 下载数据集
        logger.info(f"开始下载MovieLens-1M数据集...")
        urllib.request.urlretrieve(url, zip_path)
        logger.info(f"下载完成: {zip_path}")
        
        # 解压文件
        logger.info("解压数据集...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)
        
        # 移动文件到正确位置
        if os.path.exists(extract_path):
            for file_name in os.listdir(extract_path):
                src = os.path.join(extract_path, file_name)
                dst = os.path.join(data_dir, file_name)
                shutil.move(src, dst)
            
            # 删除空目录
            os.rmdir(extract_path)
        
        # 删除zip文件
        os.remove(zip_path)
        
        logger.info("数据集下载和解压完成")
        
        # 验证文件
        required_files = ["ratings.dat", "movies.dat", "users.dat"]
        for file_name in required_files:
            file_path = os.path.join(data_dir, file_name)
            if os.path.exists(file_path):
                file_size = os.path.getsize(file_path)
                logger.info(f"✓ {file_name}: {file_size} bytes")
            else:
                logger.error(f"✗ {file_name}: 文件不存在")
        
    except Exception as e:
        logger.error(f"下载数据集失败: {e}")
        raise

if __name__ == "__main__":
    download_movielens_data()