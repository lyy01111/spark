#!/usr/bin/env python3
"""
模型评估模块
负责评估推荐模型的性能，包括RMSE、MAE、精确率、召回率等指标
"""

import os
import json
import logging
import numpy as np
from typing import Dict, Any, List, Tuple
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, collect_list, explode, lit
from pyspark.ml.recommendation import ALSModel
from pyspark.ml.evaluation import RegressionEvaluator


class ModelEvaluator:
    """模型评估器"""
    
    def __init__(self, spark: SparkSession, config: Dict[str, Any]):
        """
        初始化模型评估器
        
        Args:
            spark: Spark会话
            config: 配置字典
        """
        self.spark = spark
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # 评估配置
        self.eval_config = config['evaluation']
        self.metrics = self.eval_config['metrics']
        self.k_values = self.eval_config['k_values']
    
    def calculate_rmse_mae(self, model: ALSModel, test_df: DataFrame) -> Dict[str, float]:
        """
        计算RMSE和MAE
        
        Args:
            model: 训练好的模型
            test_df: 测试数据DataFrame
            
        Returns:
            Dict[str, float]: RMSE和MAE指标
        """
        self.logger.info("计算RMSE和MAE...")
        
        # 生成预测
        predictions = model.transform(test_df)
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
        
        return {"rmse": rmse, "mae": mae}
    
    def calculate_precision_recall_at_k(self, model: ALSModel, test_df: DataFrame, 
                                       k: int = 10, rating_threshold: float = 3.0) -> Dict[str, float]:
        """
        计算Precision@K和Recall@K
        
        Args:
            model: 训练好的模型
            test_df: 测试数据DataFrame
            k: 推荐列表长度
            rating_threshold: 相关性阈值
            
        Returns:
            Dict[str, float]: Precision@K和Recall@K
        """
        self.logger.info(f"计算Precision@{k}和Recall@{k}...")
        
        # 获取所有用户
        users = test_df.select("userId").distinct()
        
        # 为每个用户生成Top-K推荐
        user_recs = model.recommendForUserSubset(users, k)
        
        # 获取测试集中每个用户的高评分电影（相关电影）
        relevant_items = test_df.filter(col("rating") >= rating_threshold) \
                               .groupBy("userId") \
                               .agg(collect_list("movieId").alias("relevant_movies"))
        
        # 展开推荐结果
        user_recs_exploded = user_recs.select(
            col("userId"),
            explode(col("recommendations")).alias("rec")
        ).select(
            col("userId"),
            col("rec.movieId").alias("recommended_movieId")
        )
        
        # 计算每个用户的推荐电影列表
        recommended_items = user_recs_exploded.groupBy("userId") \
                                            .agg(collect_list("recommended_movieId").alias("recommended_movies"))
        
        # 合并相关电影和推荐电影
        evaluation_data = relevant_items.join(recommended_items, "userId", "inner")
        
        # 计算precision和recall
        def calculate_metrics(row):
            relevant = set(row.relevant_movies)
            recommended = set(row.recommended_movies)
            
            if len(recommended) == 0:
                precision = 0.0
            else:
                precision = len(relevant.intersection(recommended)) / len(recommended)
            
            if len(relevant) == 0:
                recall = 0.0
            else:
                recall = len(relevant.intersection(recommended)) / len(relevant)
            
            return (precision, recall)
        
        # 收集数据到driver并计算指标
        eval_data = evaluation_data.collect()
        precisions = []
        recalls = []
        
        for row in eval_data:
            precision, recall = calculate_metrics(row)
            precisions.append(precision)
            recalls.append(recall)
        
        avg_precision = np.mean(precisions) if precisions else 0.0
        avg_recall = np.mean(recalls) if recalls else 0.0
        
        return {
            f"precision_at_{k}": avg_precision,
            f"recall_at_{k}": avg_recall
        }
    
    def evaluate_model(self, model: ALSModel, test_df: DataFrame) -> Dict[str, Any]:
        """
        完整的模型评估
        
        Args:
            model: 训练好的模型
            test_df: 测试数据DataFrame
            
        Returns:
            Dict[str, Any]: 完整的评估结果
        """
        self.logger.info("开始完整模型评估...")
        
        results = {}
        
        # 1. 计算RMSE和MAE
        if "rmse" in self.metrics or "mae" in self.metrics:
            rmse_mae_results = self.calculate_rmse_mae(model, test_df)
            results.update(rmse_mae_results)
        
        # 2. 计算Precision@K和Recall@K
        if "precision_at_k" in self.metrics or "recall_at_k" in self.metrics:
            for k in self.k_values:
                precision_recall_results = self.calculate_precision_recall_at_k(model, test_df, k)
                results.update(precision_recall_results)
        
        self.logger.info(f"模型评估完成: {results}")
        return results
    
    def save_evaluation_results(self, results: Dict[str, Any], 
                              output_path: str = None) -> None:
        """
        保存评估结果
        
        Args:
            results: 评估结果
            output_path: 输出路径
        """
        if output_path is None:
            output_path = "./evaluation_results.json"
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"评估结果已保存到: {output_path}")


def main():
    """主函数，用于测试模型评估模块"""
    import yaml
    from pyspark.sql import SparkSession
    from data_preprocessing import DataPreprocessor
    from model_training import ModelTrainer
    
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
        # 加载数据
        preprocessor = DataPreprocessor(spark, config)
        train_df, test_df = preprocessor.load_processed_data()
        
        # 加载模型
        trainer = ModelTrainer(spark, config)
        model = trainer.load_model()
        
        # 评估模型
        evaluator = ModelEvaluator(spark, config)
        results = evaluator.evaluate_model(model, test_df)
        
        # 保存结果
        evaluator.save_evaluation_results(results)
        
        print("模型评估完成！")
        
    finally:
        spark.stop()


if __name__ == "__main__":
    main()