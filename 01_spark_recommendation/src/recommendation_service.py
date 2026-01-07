#!/usr/bin/env python3
"""
推荐服务API模块
提供RESTful API接口，为用户提供个性化推荐服务
"""

import os
import json
import time
import logging
import yaml
import redis
from typing import Dict, Any, List, Optional
from flask import Flask, request, jsonify
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lit
from pyspark.ml.recommendation import ALSModel
from data_preprocessing import DataPreprocessor
from model_training import ModelTrainer


class RecommendationService:
    """推荐服务类"""
    
    def __init__(self, config_path: str = "../config.yaml"):
        """
        初始化推荐服务
        
        Args:
            config_path: 配置文件路径
        """
        # 加载配置
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        
        # 设置日志
        self.logger = logging.getLogger(__name__)
        
        # 初始化Spark会话
        self._init_spark()
        
        # 加载模型
        self._load_model()
        
        # 初始化Redis缓存
        self._init_redis()
        
        # 加载电影数据
        self._load_movies()
        
        # 推荐配置
        self.rec_config = self.config['recommendation']
        self.top_n = self.rec_config['top_n']
        self.min_rating_threshold = self.rec_config['min_rating_threshold']
        self.exclude_seen = self.rec_config['exclude_seen']
    
    def _init_spark(self):
        """初始化Spark会话"""
        spark_config = self.config['spark']
        self.spark = SparkSession.builder \
            .appName(spark_config['app_name']) \
            .master(spark_config['master']) \
            .config("spark.executor.memory", spark_config['executor_memory']) \
            .config("spark.driver.memory", spark_config['driver_memory']) \
            .config("spark.sql.adaptive.enabled", "true") \
            .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
            .getOrCreate()
        
        self.logger.info("Spark会话初始化完成")
    
    def _load_model(self):
        """加载训练好的模型"""
        try:
            trainer = ModelTrainer(self.spark, self.config)
            self.model = trainer.load_model()
            self.model_metadata = trainer.load_model_metadata()
            self.logger.info("模型加载成功")
        except Exception as e:
            self.logger.error(f"模型加载失败: {e}")
            raise
    
    def _init_redis(self):
        """初始化Redis连接"""
        try:
            redis_config = self.config['redis']
            self.redis_client = redis.Redis(
                host=redis_config['host'],
                port=redis_config['port'],
                db=redis_config['db'],
                password=redis_config.get('password'),
                decode_responses=True
            )
            # 测试连接
            self.redis_client.ping()
            self.cache_ttl = redis_config['cache_ttl']
            self.logger.info("Redis连接成功")
        except Exception as e:
            self.logger.warning(f"Redis连接失败，将不使用缓存: {e}")
            self.redis_client = None
    
    def _load_movies(self):
        """加载电影数据"""
        try:
            preprocessor = DataPreprocessor(self.spark, self.config)
            self.movies_df = preprocessor.load_movies()
            if self.movies_df:
                self.logger.info("电影数据加载成功")
            else:
                self.logger.warning("电影数据加载失败，推荐结果将不包含电影标题")
        except Exception as e:
            self.logger.warning(f"电影数据加载失败: {e}")
            self.movies_df = None
    
    def _get_cache_key(self, user_id: int, n: int) -> str:
        """生成缓存键"""
        return f"recommendations:user_{user_id}:top_{n}"
    
    def _get_from_cache(self, cache_key: str) -> Optional[List[Dict]]:
        """从缓存获取推荐结果"""
        if not self.redis_client:
            return None
        
        try:
            cached_data = self.redis_client.get(cache_key)
            if cached_data:
                return json.loads(cached_data)
        except Exception as e:
            self.logger.warning(f"缓存读取失败: {e}")
        
        return None
    
    def _save_to_cache(self, cache_key: str, data: List[Dict]) -> None:
        """保存推荐结果到缓存"""
        if not self.redis_client:
            return
        
        try:
            self.redis_client.setex(
                cache_key,
                self.cache_ttl,
                json.dumps(data, ensure_ascii=False)
            )
        except Exception as e:
            self.logger.warning(f"缓存保存失败: {e}")
    
    def get_user_recommendations(self, user_id: int, n: int = None) -> List[Dict]:
        """
        为用户生成推荐
        
        Args:
            user_id: 用户ID
            n: 推荐数量，默认使用配置中的值
            
        Returns:
            List[Dict]: 推荐结果列表
        """
        if n is None:
            n = self.top_n
        
        # 检查缓存
        cache_key = self._get_cache_key(user_id, n)
        cached_recommendations = self._get_from_cache(cache_key)
        if cached_recommendations:
            self.logger.info(f"从缓存获取用户 {user_id} 的推荐")
            return cached_recommendations
        
        start_time = time.time()
        
        try:
            # 创建用户DataFrame
            user_df = self.spark.createDataFrame([(user_id,)], ["userId"])
            
            # 生成推荐
            recommendations = self.model.recommendForUserSubset(user_df, n)
            
            # 提取推荐结果
            recs_data = recommendations.collect()
            
            if not recs_data:
                self.logger.warning(f"用户 {user_id} 没有推荐结果")
                return []
            
            # 解析推荐结果
            user_recs = recs_data[0]['recommendations']
            
            # 构建推荐列表
            recommendations_list = []
            for rec in user_recs:
                movie_id = rec['movieId']
                predicted_rating = float(rec['rating'])
                
                # 获取电影信息
                movie_info = self._get_movie_info(movie_id)
                
                rec_item = {
                    "movieId": movie_id,
                    "predictedRating": round(predicted_rating, 3),
                    "title": movie_info.get("title", f"Movie {movie_id}"),
                    "genres": movie_info.get("genres", "Unknown")
                }
                
                recommendations_list.append(rec_item)
            
            # 保存到缓存
            self._save_to_cache(cache_key, recommendations_list)
            
            end_time = time.time()
            self.logger.info(f"为用户 {user_id} 生成 {len(recommendations_list)} 个推荐，耗时: {end_time - start_time:.3f}s")
            
            return recommendations_list
            
        except Exception as e:
            self.logger.error(f"生成推荐失败: {e}")
            raise
    
    def _get_movie_info(self, movie_id: int) -> Dict[str, str]:
        """
        获取电影信息
        
        Args:
            movie_id: 电影ID
            
        Returns:
            Dict[str, str]: 电影信息
        """
        if not self.movies_df:
            return {"title": f"Movie {movie_id}", "genres": "Unknown"}
        
        try:
            movie_info = self.movies_df.filter(col("movieId") == movie_id).collect()
            if movie_info:
                return {
                    "title": movie_info[0]["title"],
                    "genres": movie_info[0]["genres"]
                }
        except Exception as e:
            self.logger.warning(f"获取电影 {movie_id} 信息失败: {e}")
        
        return {"title": f"Movie {movie_id}", "genres": "Unknown"}
    
    def get_health_status(self) -> Dict[str, Any]:
        """
        获取服务健康状态
        
        Returns:
            Dict[str, Any]: 健康状态信息
        """
        status = {
            "status": "healthy",
            "timestamp": time.time(),
            "spark_status": "connected",
            "model_status": "loaded",
            "redis_status": "connected" if self.redis_client else "disconnected"
        }
        
        # 检查Spark状态
        try:
            self.spark.sql("SELECT 1").collect()
        except Exception:
            status["spark_status"] = "error"
            status["status"] = "unhealthy"
        
        # 检查模型状态
        if not self.model:
            status["model_status"] = "not_loaded"
            status["status"] = "unhealthy"
        
        # 检查Redis状态
        if self.redis_client:
            try:
                self.redis_client.ping()
            except Exception:
                status["redis_status"] = "error"
        
        return status
    
    def get_metrics(self) -> Dict[str, Any]:
        """
        获取服务指标
        
        Returns:
            Dict[str, Any]: 服务指标
        """
        metrics = {
            "model_metadata": self.model_metadata,
            "cache_info": {},
            "system_info": {
                "spark_version": self.spark.version,
                "python_version": "3.8+",
                "service_uptime": time.time()
            }
        }
        
        # 获取缓存信息
        if self.redis_client:
            try:
                info = self.redis_client.info()
                metrics["cache_info"] = {
                    "connected_clients": info.get("connected_clients", 0),
                    "used_memory": info.get("used_memory_human", "0B"),
                    "keyspace_hits": info.get("keyspace_hits", 0),
                    "keyspace_misses": info.get("keyspace_misses", 0)
                }
            except Exception as e:
                metrics["cache_info"] = {"error": str(e)}
        
        return metrics


# Flask应用
app = Flask(__name__)

# 全局推荐服务实例
recommendation_service = None


@app.before_first_request
def initialize_service():
    """初始化推荐服务"""
    global recommendation_service
    try:
        recommendation_service = RecommendationService()
        app.logger.info("推荐服务初始化成功")
    except Exception as e:
        app.logger.error(f"推荐服务初始化失败: {e}")
        raise


@app.route('/recommend/<int:user_id>', methods=['GET'])
def get_recommendations(user_id):
    """
    获取用户推荐
    
    Args:
        user_id: 用户ID
        
    Returns:
        JSON: 推荐结果
    """
    try:
        # 获取参数
        n = request.args.get('n', default=10, type=int)
        
        # 参数验证
        if n <= 0 or n > 100:
            return jsonify({
                "error": "参数n必须在1-100之间",
                "code": 400
            }), 400
        
        # 生成推荐
        recommendations = recommendation_service.get_user_recommendations(user_id, n)
        
        return jsonify({
            "userId": user_id,
            "recommendations": recommendations,
            "count": len(recommendations),
            "timestamp": time.time()
        })
        
    except Exception as e:
        app.logger.error(f"推荐生成失败: {e}")
        return jsonify({
            "error": "推荐生成失败",
            "message": str(e),
            "code": 500
        }), 500


@app.route('/health', methods=['GET'])
def health_check():
    """健康检查接口"""
    try:
        status = recommendation_service.get_health_status()
        status_code = 200 if status["status"] == "healthy" else 503
        return jsonify(status), status_code
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e),
            "timestamp": time.time()
        }), 500


@app.route('/metrics', methods=['GET'])
def get_metrics():
    """获取服务指标"""
    try:
        metrics = recommendation_service.get_metrics()
        return jsonify(metrics)
    except Exception as e:
        return jsonify({
            "error": "获取指标失败",
            "message": str(e)
        }), 500


@app.errorhandler(404)
def not_found(error):
    """404错误处理"""
    return jsonify({
        "error": "接口不存在",
        "code": 404
    }), 404


@app.errorhandler(500)
def internal_error(error):
    """500错误处理"""
    return jsonify({
        "error": "内部服务器错误",
        "code": 500
    }), 500


def main():
    """主函数，启动Flask应用"""
    import yaml
    
    # 加载配置
    with open("../config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    api_config = config['api']
    
    # 启动应用
    app.run(
        host=api_config['host'],
        port=api_config['port'],
        debug=api_config['debug'],
        threaded=api_config['threaded']
    )


if __name__ == "__main__":
    main()