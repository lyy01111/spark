#!/usr/bin/env python3
"""
模型训练模块
负责使用Spark MLlib的ALS算法训练推荐模型
"""

import os
import json
import time
import logging
from typing import Dict, Any, Optional
from pyspark.sql import SparkSession, DataFrame
from pyspark.ml.recommendation import ALS, ALSModel
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator


class ModelTrainer:
    """ALS模型训练器"""
    
    def __init__(self, spark: SparkSession, config: Dict[str, Any]):
        """
        初始化模型训练器
        
        Args:
            spark: Spark会话
            config: 配置字典
        """
        self.spark = spark
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # 模型配置
        self.model_config = config['model']
        self.model_path = self.model_config['model_path']
        
        # 确保模型目录存在
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        
        # ALS参数
        self.rank = self.model_config['rank']
        self.max_iter = self.model_config['max_iter']
        self.reg_param = self.model_config['reg_param']
        self.implicit_prefs = self.model_config['implicit_prefs']
        self.alpha = self.model_config['alpha']
        self.num_user_blocks = self.model_config['num_user_blocks']
        self.num_item_blocks = self.model_config['num_item_blocks']
        self.checkpoint_interval = self.model_config['checkpoint_interval']
        self.cold_start_strategy = self.model_config['cold_start_strategy']
    
    def create_als_model(self) -> ALS:
        """
        创建ALS模型
        
        Returns:
            ALS: 配置好的ALS模型
        """
        self.logger.info("创建ALS模型...")
        
        als = ALS(
            rank=self.rank,
            maxIter=self.max_iter,
            regParam=self.reg_param,
            userCol="userId",
            itemCol="movieId",
            ratingCol="rating",
            implicitPrefs=self.implicit_prefs,
            alpha=self.alpha,
            numUserBlocks=self.num_user_blocks,
            numItemBlocks=self.num_item_blocks,
            checkpointInterval=self.checkpoint_interval,
            coldStartStrategy=self.cold_start_strategy,
            seed=42
        )
        
        self.logger.info(f"ALS模型参数: rank={self.rank}, maxIter={self.max_iter}, "
                        f"regParam={self.reg_param}")
        
        return als
    
    def train_model(self, train_df: DataFrame) -> ALSModel:
        """
        训练ALS模型
        
        Args:
            train_df: 训练数据DataFrame
            
        Returns:
            ALSModel: 训练好的模型
        """
        self.logger.info("开始训练ALS模型...")
        
        # 记录训练开始时间
        start_time = time.time()
        
        # 创建ALS模型
        als = self.create_als_model()
        
        # 训练模型
        model = als.fit(train_df)
        
        # 记录训练结束时间
        end_time = time.time()
        training_time = end_time - start_time
        
        self.logger.info(f"模型训练完成，耗时: {training_time:.2f} 秒")
        
        return model
    
    def evaluate_model(self, model: ALSModel, test_df: DataFrame) -> Dict[str, float]:
        """
        评估模型性能
        
        Args:
            model: 训练好的模型
            test_df: 测试数据DataFrame
            
        Returns:
            Dict[str, float]: 评估指标
        """
        self.logger.info("评估模型性能...")
        
        # 生成预测
        predictions = model.transform(test_df)
        
        # 去除包含NaN的预测结果（冷启动问题）
        predictions = predictions.filter(predictions.prediction.isNotNull())
        
        # 计算RMSE
        rmse_evaluator = RegressionEvaluator(
            metricName="rmse",
            labelCol="rating",
            predictionCol="prediction"
        )
        rmse = rmse_evaluator.evaluate(predictions)
        
        # 计算MAE
        mae_evaluator = RegressionEvaluator(
            metricName="mae",
            labelCol="rating",
            predictionCol="prediction"
        )
        mae = mae_evaluator.evaluate(predictions)
        
        # 计算R²
        r2_evaluator = RegressionEvaluator(
            metricName="r2",
            labelCol="rating",
            predictionCol="prediction"
        )
        r2 = r2_evaluator.evaluate(predictions)
        
        metrics = {
            "rmse": rmse,
            "mae": mae,
            "r2": r2
        }
        
        self.logger.info(f"模型评估结果: RMSE={rmse:.4f}, MAE={mae:.4f}, R²={r2:.4f}")
        
        return metrics
    
    def hyperparameter_tuning(self, train_df: DataFrame, validation_df: DataFrame) -> ALSModel:
        """
        超参数调优
        
        Args:
            train_df: 训练数据DataFrame
            validation_df: 验证数据DataFrame
            
        Returns:
            ALSModel: 调优后的最佳模型
        """
        self.logger.info("开始超参数调优...")
        
        # 创建基础ALS模型
        als = ALS(
            userCol="userId",
            itemCol="movieId",
            ratingCol="rating",
            coldStartStrategy="drop",
            seed=42
        )
        
        # 定义参数网格
        param_grid = ParamGridBuilder() \
            .addGrid(als.rank, [8, 10, 12]) \
            .addGrid(als.regParam, [0.01, 0.1, 0.15]) \
            .addGrid(als.maxIter, [10, 15, 20]) \
            .build()
        
        # 定义评估器
        evaluator = RegressionEvaluator(
            metricName="rmse",
            labelCol="rating",
            predictionCol="prediction"
        )
        
        # 创建交叉验证器
        cv = CrossValidator(
            estimator=als,
            estimatorParamMaps=param_grid,
            evaluator=evaluator,
            numFolds=3,
            seed=42
        )
        
        # 执行交叉验证
        cv_model = cv.fit(train_df)
        
        # 获取最佳模型
        best_model = cv_model.bestModel
        
        # 获取最佳参数
        best_params = {
            "rank": best_model.rank,
            "regParam": best_model._java_obj.regParam(),
            "maxIter": best_model._java_obj.maxIter()
        }
        
        self.logger.info(f"最佳参数: {best_params}")
        
        return best_model
    
    def save_model(self, model: ALSModel, metadata: Dict[str, Any] = None) -> None:
        """
        保存模型
        
        Args:
            model: 训练好的模型
            metadata: 模型元数据
        """
        self.logger.info(f"保存模型到: {self.model_path}")
        
        # 保存模型
        model.write().overwrite().save(self.model_path)
        
        # 保存模型元数据
        if metadata:
            metadata_path = os.path.join(os.path.dirname(self.model_path), "model_metadata.json")
            with open(metadata_path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
            self.logger.info(f"模型元数据已保存到: {metadata_path}")
        
        self.logger.info("模型保存完成")
    
    def load_model(self) -> ALSModel:
        """
        加载已保存的模型
        
        Returns:
            ALSModel: 加载的模型
            
        Raises:
            FileNotFoundError: 当模型文件不存在时
        """
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")
        
        self.logger.info(f"加载模型: {self.model_path}")
        model = ALSModel.load(self.model_path)
        self.logger.info("模型加载完成")
        
        return model
    
    def load_model_metadata(self) -> Optional[Dict[str, Any]]:
        """
        加载模型元数据
        
        Returns:
            Optional[Dict[str, Any]]: 模型元数据，如果不存在则返回None
        """
        metadata_path = os.path.join(os.path.dirname(self.model_path), "model_metadata.json")
        
        if not os.path.exists(metadata_path):
            self.logger.warning("模型元数据文件不存在")
            return None
        
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        
        self.logger.info("模型元数据加载完成")
        return metadata
    
    def training_pipeline(self, train_df: DataFrame, test_df: DataFrame, 
                         enable_tuning: bool = False) -> ALSModel:
        """
        完整的模型训练流水线
        
        Args:
            train_df: 训练数据DataFrame
            test_df: 测试数据DataFrame
            enable_tuning: 是否启用超参数调优
            
        Returns:
            ALSModel: 训练好的模型
        """
        self.logger.info("开始模型训练流水线...")
        
        # 记录训练开始时间
        pipeline_start_time = time.time()
        
        # 1. 训练模型
        if enable_tuning:
            # 将训练集进一步分割为训练和验证集
            train_split, validation_split = train_df.randomSplit([0.8, 0.2], seed=42)
            model = self.hyperparameter_tuning(train_split, validation_split)
        else:
            model = self.train_model(train_df)
        
        # 2. 评估模型
        metrics = self.evaluate_model(model, test_df)
        
        # 3. 准备模型元数据
        pipeline_end_time = time.time()
        total_training_time = pipeline_end_time - pipeline_start_time
        
        metadata = {
            "model_type": "ALS",
            "training_time": total_training_time,
            "training_data_count": train_df.count(),
            "test_data_count": test_df.count(),
            "hyperparameter_tuning": enable_tuning,
            "parameters": {
                "rank": self.rank if not enable_tuning else model.rank,
                "max_iter": self.max_iter if not enable_tuning else model._java_obj.maxIter(),
                "reg_param": self.reg_param if not enable_tuning else model._java_obj.regParam(),
                "implicit_prefs": self.implicit_prefs,
                "alpha": self.alpha,
                "cold_start_strategy": self.cold_start_strategy
            },
            "evaluation_metrics": metrics,
            "timestamp": time.time()
        }
        
        # 4. 保存模型和元数据
        self.save_model(model, metadata)
        
        self.logger.info(f"模型训练流水线完成，总耗时: {total_training_time:.2f} 秒")
        
        return model
    
    def get_user_factors(self, model: ALSModel) -> DataFrame:
        """
        获取用户因子矩阵
        
        Args:
            model: 训练好的模型
            
        Returns:
            DataFrame: 用户因子矩阵
        """
        return model.userFactors
    
    def get_item_factors(self, model: ALSModel) -> DataFrame:
        """
        获取物品因子矩阵
        
        Args:
            model: 训练好的模型
            
        Returns:
            DataFrame: 物品因子矩阵
        """
        return model.itemFactors


def main():
    """主函数，用于测试模型训练模块"""
    import yaml
    from pyspark.sql import SparkSession
    from data_preprocessing import DataPreprocessor
    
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
        # 创建数据预处理器并加载数据
        preprocessor = DataPreprocessor(spark, config)
        train_df, test_df = preprocessor.load_processed_data()
        
        # 创建模型训练器
        trainer = ModelTrainer(spark, config)
        
        # 运行训练流水线
        model = trainer.training_pipeline(train_df, test_df, enable_tuning=False)
        
        print("模型训练完成！")
        
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
