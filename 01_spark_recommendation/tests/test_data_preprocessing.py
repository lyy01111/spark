#!/usr/bin/env python3
"""
数据预处理模块的单元测试
"""

import pytest
import os
import sys
import tempfile
import shutil
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, IntegerType, FloatType, LongType

# 添加src目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_preprocessing import DataPreprocessor


@pytest.fixture(scope="module")
def spark_session():
    """创建测试用的Spark会话"""
    spark = SparkSession.builder \
        .appName("TestDataPreprocessing") \
        .master("local[2]") \
        .config("spark.sql.warehouse.dir", tempfile.mkdtemp()) \
        .getOrCreate()
    
    yield spark
    spark.stop()


@pytest.fixture
def test_config():
    """测试配置"""
    temp_dir = tempfile.mkdtemp()
    return {
        'data': {
            'raw_data_path': os.path.join(temp_dir, 'raw'),
            'processed_data_path': os.path.join(temp_dir, 'processed'),
            'ratings_file': 'ratings.dat',
            'movies_file': 'movies.dat',
            'users_file': 'users.dat',
            'train_ratio': 0.8,
            'test_ratio': 0.2
        }
    }


@pytest.fixture
def sample_ratings_data(test_config):
    """创建示例评分数据"""
    raw_data_path = test_config['data']['raw_data_path']
    os.makedirs(raw_data_path, exist_ok=True)
    
    # 创建示例评分数据
    ratings_file = os.path.join(raw_data_path, 'ratings.dat')
    with open(ratings_file, 'w') as f:
        f.write("1::1193::5::978300760\n")
        f.write("1::661::3::978302109\n")
        f.write("1::914::3::978301968\n")
        f.write("2::1193::4::978298413\n")
        f.write("2::661::2::978297878\n")
        f.write("3::1193::3::978299282\n")
    
    yield ratings_file
    
    # 清理
    shutil.rmtree(os.path.dirname(raw_data_path))


class TestDataPreprocessor:
    """数据预处理器测试类"""
    
    def test_init(self, spark_session, test_config):
        """测试初始化"""
        preprocessor = DataPreprocessor(spark_session, test_config)
        
        assert preprocessor.spark == spark_session
        assert preprocessor.config == test_config
        assert preprocessor.raw_data_path == test_config['data']['raw_data_path']
        assert preprocessor.processed_data_path == test_config['data']['processed_data_path']
    
    def test_load_ratings(self, spark_session, test_config, sample_ratings_data):
        """测试加载评分数据"""
        preprocessor = DataPreprocessor(spark_session, test_config)
        
        df = preprocessor.load_ratings()
        
        # 检查数据结构
        expected_columns = ["userId", "movieId", "rating", "timestamp"]
        assert df.columns == expected_columns
        
        # 检查数据量
        assert df.count() == 6
        
        # 检查数据类型
        schema = df.schema
        assert schema["userId"].dataType == IntegerType()
        assert schema["movieId"].dataType == IntegerType()
        assert schema["rating"].dataType == FloatType()
        assert schema["timestamp"].dataType == LongType()
    
    def test_load_ratings_file_not_found(self, spark_session, test_config):
        """测试评分文件不存在的情况"""
        preprocessor = DataPreprocessor(spark_session, test_config)
        
        with pytest.raises(FileNotFoundError):
            preprocessor.load_ratings()
    
    def test_clean_data(self, spark_session, test_config, sample_ratings_data):
        """测试数据清洗"""
        preprocessor = DataPreprocessor(spark_session, test_config)
        
        # 加载原始数据
        df = preprocessor.load_ratings()
        original_count = df.count()
        
        # 清洗数据
        clean_df = preprocessor.clean_data(df)
        
        # 检查清洗后的数据
        assert clean_df.count() <= original_count
        
        # 检查评分范围
        ratings = [row.rating for row in clean_df.select("rating").collect()]
        assert all(1.0 <= rating <= 5.0 for rating in ratings)
    
    def test_split_data(self, spark_session, test_config, sample_ratings_data):
        """测试数据分割"""
        preprocessor = DataPreprocessor(spark_session, test_config)
        
        # 加载和清洗数据
        df = preprocessor.load_ratings()
        clean_df = preprocessor.clean_data(df)
        
        # 分割数据
        train_df, test_df = preprocessor.split_data(clean_df, train_ratio=0.8)
        
        # 检查分割结果
        total_count = clean_df.count()
        train_count = train_df.count()
        test_count = test_df.count()
        
        assert train_count + test_count == total_count
        assert train_count > test_count  # 训练集应该更大
    
    def test_generate_data_quality_report(self, spark_session, test_config, sample_ratings_data):
        """测试数据质量报告生成"""
        preprocessor = DataPreprocessor(spark_session, test_config)
        
        df = preprocessor.load_ratings()
        report = preprocessor.generate_data_quality_report(df)
        
        # 检查报告内容
        assert "total_records" in report
        assert "total_users" in report
        assert "total_movies" in report
        assert "rating_stats" in report
        assert "sparsity" in report
        
        assert report["total_records"] == 6
        assert report["total_users"] == 3
        assert report["total_movies"] == 3


if __name__ == "__main__":
    pytest.main([__file__])