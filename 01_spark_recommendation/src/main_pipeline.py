#!/usr/bin/env python3
"""
主流水线脚本
执行完整的推荐系统训练和评估流程
"""

import os
import sys
import yaml
import logging
import argparse
from pyspark.sql import SparkSession
from download_data import download_movielens_data
from data_preprocessing import DataPreprocessor
from model_training import ModelTrainer
from model_evaluation import ModelEvaluator


def setup_logging(config: dict):
    """设置日志配置"""
    log_config = config.get('logging', {})
    
    logging.basicConfig(
        level=getattr(logging, log_config.get('level', 'INFO')),
        format=log_config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s'),
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_config.get('log_file', '../logs/pipeline.log'))
        ]
    )


def create_spark_session(config: dict) -> SparkSession:
    """创建Spark会话"""
    spark_config = config['spark']
    
    spark = SparkSession.builder \
        .appName(spark_config['app_name']) \
        .master(spark_config['master']) \
        .config("spark.executor.memory", spark_config['executor_memory']) \
        .config("spark.driver.memory", spark_config['driver_memory']) \
        .config("spark.driver.maxResultSize", spark_config.get('max_result_size', '1g')) \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
        .getOrCreate()
    
    # 设置日志级别
    spark.sparkContext.setLogLevel("WARN")
    
    return spark


def run_pipeline(config_path: str, skip_download: bool = False, 
                skip_preprocessing: bool = False, enable_tuning: bool = False):
    """
    运行完整的推荐系统流水线
    
    Args:
        config_path: 配置文件路径
        skip_download: 是否跳过数据下载
        skip_preprocessing: 是否跳过数据预处理
        enable_tuning: 是否启用超参数调优
    """
    # 加载配置
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    # 设置日志
    setup_logging(config)
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 60)
    logger.info("开始执行推荐系统训练流水线")
    logger.info("=" * 60)
    
    # 创建Spark会话
    spark = create_spark_session(config)
    
    try:
        # 步骤1: 下载数据
        if not skip_download:
            logger.info("步骤1: 下载MovieLens数据集")
            download_movielens_data(config['data']['raw_data_path'])
            logger.info("数据下载完成")
        else:
            logger.info("跳过数据下载步骤")
        
        # 步骤2: 数据预处理
        if not skip_preprocessing:
            logger.info("步骤2: 数据预处理")
            preprocessor = DataPreprocessor(spark, config)
            train_df, test_df = preprocessor.preprocess_pipeline()
            logger.info("数据预处理完成")
        else:
            logger.info("跳过数据预处理，加载已处理的数据")
            preprocessor = DataPreprocessor(spark, config)
            train_df, test_df = preprocessor.load_processed_data()
        
        # 步骤3: 模型训练
        logger.info("步骤3: 模型训练")
        trainer = ModelTrainer(spark, config)
        model = trainer.training_pipeline(train_df, test_df, enable_tuning=enable_tuning)
        logger.info("模型训练完成")
        
        # 步骤4: 模型评估
        logger.info("步骤4: 模型评估")
        evaluator = ModelEvaluator(spark, config)
        evaluation_results = evaluator.evaluate_model(model, test_df)
        
        # 保存评估结果
        results_path = "../evaluation_results.json"
        evaluator.save_evaluation_results(evaluation_results, results_path)
        logger.info(f"评估结果已保存到: {results_path}")
        
        # 输出评估结果
        logger.info("=" * 60)
        logger.info("模型评估结果:")
        for metric, value in evaluation_results.items():
            logger.info(f"  {metric}: {value:.4f}")
        logger.info("=" * 60)
        
        # 检查是否达到目标指标
        target_rmse = 0.95
        target_precision_10 = 0.65
        
        rmse = evaluation_results.get('rmse', float('inf'))
        precision_10 = evaluation_results.get('precision_at_10', 0.0)
        
        logger.info("目标指标检查:")
        logger.info(f"  RMSE: {rmse:.4f} (目标: < {target_rmse}) - {'✓' if rmse < target_rmse else '✗'}")
        logger.info(f"  Precision@10: {precision_10:.4f} (目标: > {target_precision_10}) - {'✓' if precision_10 > target_precision_10 else '✗'}")
        
        if rmse < target_rmse and precision_10 > target_precision_10:
            logger.info("🎉 所有目标指标均已达成！")
        else:
            logger.warning("⚠️ 部分目标指标未达成，建议进行超参数调优")
        
        logger.info("=" * 60)
        logger.info("推荐系统训练流水线执行完成")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"流水线执行失败: {e}")
        raise
    finally:
        spark.stop()


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="推荐系统训练流水线")
    parser.add_argument("--config", default="../config.yaml", help="配置文件路径")
    parser.add_argument("--skip-download", action="store_true", help="跳过数据下载")
    parser.add_argument("--skip-preprocessing", action="store_true", help="跳过数据预处理")
    parser.add_argument("--enable-tuning", action="store_true", help="启用超参数调优")
    
    args = parser.parse_args()
    
    run_pipeline(
        config_path=args.config,
        skip_download=args.skip_download,
        skip_preprocessing=args.skip_preprocessing,
        enable_tuning=args.enable_tuning
    )


if __name__ == "__main__":
    main()