#!/usr/bin/env python3
"""
数据预处理模块
负责加载、清洗和预处理MovieLens数据集
"""

import os
import logging
from typing import Tuple, Dict, Any
import pandas as pd
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, count, isnan, when
from pyspark.sql.types import StructType, StructField, IntegerType, FloatType, LongType, StringType


class DataPreprocessor:
    """数据预处理器"""
    
    def __init__(self, spark: SparkSession, config: Dict[str, Any]):
        """
        初始化数据预处理器
        
        Args:
            spark: Spark会话
            config: 配置字典
        """
        self.spark = spark
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # 数据路径配置
        self.raw_data_path = config['data']['raw_data_path']
        self.processed_data_path = config['data']['processed_data_path']
        self.ratings_file = config['data']['ratings_file']
        self.movies_file = config['data']['movies_file']
        self.users_file = config['data']['users_file']
        
        # 确保目录存在
        os.makedirs(self.raw_data_path, exist_ok=True)
        os.makedirs(self.processed_data_path, exist_ok=True)
    
    def load_ratings(self) -> DataFrame:
        """
        加载评分数据
        
        Returns:
            DataFrame: 包含userId, movieId, rating, timestamp列的DataFrame
            
        Raises:
            FileNotFoundError: 当评分文件不存在时
        """
        ratings_path = os.path.join(self.raw_data_path, self.ratings_file)
        
        if not os.path.exists(ratings_path):
            raise FileNotFoundError(f"评分文件不存在: {ratings_path}")
        
        # 定义评分数据的schema
        ratings_schema = StructType([
            StructField("userId", IntegerType(), True),
            StructField("movieId", IntegerType(), True),
            StructField("rating", FloatType(), True),
            StructField("timestamp", LongType(), True)
        ])
        
        # 读取数据，使用双冒号作为分隔符
        df = self.spark.read.csv(
            ratings_path,
            sep="::",
            schema=ratings_schema,
            header=False
        )
        
        self.logger.info(f"成功加载评分数据，共 {df.count()} 条记录")
        return df
    
    def load_movies(self) -> DataFrame:
        """
        加载电影数据
        
        Returns:
            DataFrame: 包含movieId, title, genres列的DataFrame
        """
        movies_path = os.path.join(self.raw_data_path, self.movies_file)
        
        if not os.path.exists(movies_path):
            self.logger.warning(f"电影文件不存在: {movies_path}")
            return None
        
        # 定义电影数据的schema
        movies_schema = StructType([
            StructField("movieId", IntegerType(), True),
            StructField("title", StringType(), True),
            StructField("genres", StringType(), True)
        ])
        
        # 读取数据
        df = self.spark.read.csv(
            movies_path,
            sep="::",
            schema=movies_schema,
            header=False
        )
        
        self.logger.info(f"成功加载电影数据，共 {df.count()} 条记录")
        return df
    
    def load_users(self) -> DataFrame:
        """
        加载用户数据
        
        Returns:
            DataFrame: 包含userId, gender, age, occupation, zipCode列的DataFrame
        """
        users_path = os.path.join(self.raw_data_path, self.users_file)
        
        if not os.path.exists(users_path):
            self.logger.warning(f"用户文件不存在: {users_path}")
            return None
        
        # 定义用户数据的schema
        users_schema = StructType([
            StructField("userId", IntegerType(), True),
            StructField("gender", StringType(), True),
            StructField("age", IntegerType(), True),
            StructField("occupation", IntegerType(), True),
            StructField("zipCode", StringType(), True)
        ])
        
        # 读取数据
        df = self.spark.read.csv(
            users_path,
            sep="::",
            schema=users_schema,
            header=False
        )
        
        self.logger.info(f"成功加载用户数据，共 {df.count()} 条记录")
        return df
    
    def clean_data(self, df: DataFrame) -> DataFrame:
        """
        清洗数据
        
        Args:
            df: 原始数据DataFrame
            
        Returns:
            DataFrame: 清洗后的DataFrame
        """
        self.logger.info("开始数据清洗...")
        
        # 记录原始数据量
        original_count = df.count()
        self.logger.info(f"原始数据量: {original_count}")
        
        # 1. 去除空值
        df_cleaned = df.dropna()
        after_dropna_count = df_cleaned.count()
        self.logger.info(f"去除空值后数据量: {after_dropna_count}")
        
        # 2. 去除评分异常值（评分应该在1-5之间）
        df_cleaned = df_cleaned.filter(
            (col("rating") >= 1.0) & (col("rating") <= 5.0)
        )
        after_rating_filter_count = df_cleaned.count()
        self.logger.info(f"去除评分异常值后数据量: {after_rating_filter_count}")
        
        # 3. 去除重复记录（同一用户对同一电影的重复评分）
        df_cleaned = df_cleaned.dropDuplicates(["userId", "movieId"])
        final_count = df_cleaned.count()
        self.logger.info(f"去除重复记录后数据量: {final_count}")
        
        # 计算数据清洗统计
        removed_count = original_count - final_count
        removal_rate = removed_count / original_count * 100
        self.logger.info(f"数据清洗完成，移除 {removed_count} 条记录 ({removal_rate:.2f}%)")
        
        return df_cleaned
    
    def generate_data_quality_report(self, df: DataFrame) -> Dict[str, Any]:
        """
        生成数据质量报告
        
        Args:
            df: 数据DataFrame
            
        Returns:
            Dict: 数据质量报告
        """
        self.logger.info("生成数据质量报告...")
        
        report = {}
        
        # 基本统计
        report['total_records'] = df.count()
        report['total_users'] = df.select("userId").distinct().count()
        report['total_movies'] = df.select("movieId").distinct().count()
        
        # 评分分布
        rating_stats = df.select("rating").describe().collect()
        report['rating_stats'] = {row['summary']: float(row['rating']) for row in rating_stats}
        
        # 稀疏性分析
        total_possible_ratings = report['total_users'] * report['total_movies']
        sparsity = 1.0 - (report['total_records'] / total_possible_ratings)
        report['sparsity'] = sparsity
        
        # 用户活跃度分析
        user_activity = df.groupBy("userId").count().describe().collect()
        report['user_activity_stats'] = {row['summary']: float(row['count']) for row in user_activity}
        
        # 电影流行度分析
        movie_popularity = df.groupBy("movieId").count().describe().collect()
        report['movie_popularity_stats'] = {row['summary']: float(row['count']) for row in movie_popularity}
        
        self.logger.info(f"数据质量报告生成完成: {report}")
        return report
    
    def split_data(self, df: DataFrame, train_ratio: float = None) -> Tuple[DataFrame, DataFrame]:
        """
        分割训练集和测试集
        
        Args:
            df: 输入数据DataFrame
            train_ratio: 训练集比例，默认从配置文件读取
            
        Returns:
            Tuple[DataFrame, DataFrame]: (训练集, 测试集)
        """
        if train_ratio is None:
            train_ratio = self.config['data']['train_ratio']
        
        test_ratio = 1.0 - train_ratio
        
        self.logger.info(f"分割数据集，训练集比例: {train_ratio}, 测试集比例: {test_ratio}")
        
        # 随机分割数据
        train_df, test_df = df.randomSplit([train_ratio, test_ratio], seed=42)
        
        train_count = train_df.count()
        test_count = test_df.count()
        
        self.logger.info(f"训练集数量: {train_count}")
        self.logger.info(f"测试集数量: {test_count}")
        
        return train_df, test_df
    
    def save_processed_data(self, train_df: DataFrame, test_df: DataFrame) -> None:
        """
        保存处理后的数据为Parquet格式
        
        Args:
            train_df: 训练集DataFrame
            test_df: 测试集DataFrame
        """
        self.logger.info("保存处理后的数据...")
        
        # 保存训练集
        train_path = os.path.join(self.processed_data_path, "train.parquet")
        train_df.write.mode("overwrite").parquet(train_path)
        self.logger.info(f"训练集已保存到: {train_path}")
        
        # 保存测试集
        test_path = os.path.join(self.processed_data_path, "test.parquet")
        test_df.write.mode("overwrite").parquet(test_path)
        self.logger.info(f"测试集已保存到: {test_path}")
    
    def load_processed_data(self) -> Tuple[DataFrame, DataFrame]:
        """
        加载已处理的数据
        
        Returns:
            Tuple[DataFrame, DataFrame]: (训练集, 测试集)
        """
        train_path = os.path.join(self.processed_data_path, "train.parquet")
        test_path = os.path.join(self.processed_data_path, "test.parquet")
        
        if not os.path.exists(train_path) or not os.path.exists(test_path):
            raise FileNotFoundError("处理后的数据文件不存在，请先运行数据预处理")
        
        train_df = self.spark.read.parquet(train_path)
        test_df = self.spark.read.parquet(test_path)
        
        self.logger.info(f"加载训练集: {train_df.count()} 条记录")
        self.logger.info(f"加载测试集: {test_df.count()} 条记录")
        
        return train_df, test_df
    
    def preprocess_pipeline(self) -> Tuple[DataFrame, DataFrame]:
        """
        完整的数据预处理流水线
        
        Returns:
            Tuple[DataFrame, DataFrame]: (训练集, 测试集)
        """
        self.logger.info("开始数据预处理流水线...")
        
        # 1. 加载原始数据
        ratings_df = self.load_ratings()
        
        # 2. 数据清洗
        clean_df = self.clean_data(ratings_df)
        
        # 3. 生成数据质量报告
        quality_report = self.generate_data_quality_report(clean_df)
        
        # 4. 分割数据集
        train_df, test_df = self.split_data(clean_df)
        
        # 5. 保存处理后的数据
        self.save_processed_data(train_df, test_df)
        
        self.logger.info("数据预处理流水线完成")
        return train_df, test_df


def main():
    """主函数，用于测试数据预处理模块"""
    import yaml
    from pyspark.sql import SparkSession
    
    # 加载配置
    with open("../config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    # 创建Spark会话
    spark = SparkSession.builder \
        .appName(config['spark']['app_name']) \
        .master(config['spark']['master']) \
        .config("spark.executor.memory", config['spark']['executor_memory']) \
        .config("spark.driver.memory", config['spark']['driver_memory']) \
        .getOrCreate()
    
    try:
        # 创建数据预处理器
        preprocessor = DataPreprocessor(spark, config)
        
        # 运行预处理流水线
        train_df, test_df = preprocessor.preprocess_pipeline()
        
        print("数据预处理完成！")
        
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
