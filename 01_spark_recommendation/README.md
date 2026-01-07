# 基于Spark的电影推荐系统

一个使用Apache Spark MLlib和ALS算法构建的分布式电影推荐系统，能够处理百万级用户评分数据，为用户提供个性化的Top-N电影推荐服务。

## 🎯 项目特性

- **分布式计算**: 基于Apache Spark，支持大规模数据处理
- **协同过滤**: 使用ALS（交替最小二乘）算法进行推荐
- **RESTful API**: 提供HTTP接口，支持实时推荐服务
- **缓存优化**: 集成Redis缓存，提升推荐响应速度
- **完整评估**: 支持RMSE、MAE、Precision@K、Recall@K等多种评估指标
- **超参数调优**: 支持自动超参数调优优化模型性能

## 📊 性能指标

- 训练集RMSE: < 0.85
- 测试集RMSE: < 0.95
- Top-10精确率: > 0.65
- 推荐响应时间: < 100ms
- API并发能力: > 100 QPS

## 🏗️ 系统架构

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   数据层        │    │   计算层        │    │   服务层        │
│                 │    │                 │    │                 │
│ MovieLens-1M    │───▶│ Spark MLlib     │───▶│ Flask API       │
│ HDFS/Parquet    │    │ ALS Algorithm   │    │ Redis Cache     │
│                 │    │                 │    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## 🚀 快速开始

### 1. 环境要求

- Python 3.8+
- Java 11+
- Apache Spark 3.3.0
- Redis 6.2+ (可选，用于缓存)

### 2. 安装依赖

```bash
# 克隆项目
git clone <repository-url>
cd 01_spark_recommendation

# 安装Python依赖
pip install -r requirements.txt
```

### 3. 配置环境

编辑 `config.yaml` 文件，根据你的环境调整配置：

```yaml
spark:
  master: "local[*]"  # 或者你的Spark集群地址
  executor_memory: "4g"
  driver_memory: "2g"

redis:
  host: "localhost"
  port: 6379
```

### 4. 运行完整流水线

```bash
cd src
python main_pipeline.py
```

这将自动执行以下步骤：
1. 下载MovieLens-1M数据集
2. 数据预处理和清洗
3. 训练ALS推荐模型
4. 模型性能评估

### 5. 启动推荐API服务

```bash
cd src
python recommendation_service.py
```

API服务将在 `http://localhost:5000` 启动。

## 📖 API 使用说明

### 获取用户推荐

```bash
# 为用户1获取10个推荐
curl "http://localhost:5000/recommend/1?n=10"
```

响应示例：
```json
{
  "userId": 1,
  "recommendations": [
    {
      "movieId": 1193,
      "predictedRating": 4.567,
      "title": "One Flew Over the Cuckoo's Nest (1975)",
      "genres": "Drama"
    }
  ],
  "count": 10,
  "timestamp": 1640995200.0
}
```

### 健康检查

```bash
curl "http://localhost:5000/health"
```

### 获取服务指标

```bash
curl "http://localhost:5000/metrics"
```

## 🔧 高级用法

### 超参数调优

启用自动超参数调优以获得更好的模型性能：

```bash
python main_pipeline.py --enable-tuning
```

### 跳过数据下载

如果已经有数据文件，可以跳过下载步骤：

```bash
python main_pipeline.py --skip-download
```

### 仅使用已处理的数据

跳过数据预处理，直接使用已处理的数据：

```bash
python main_pipeline.py --skip-preprocessing
```

## 📁 项目结构

```
01_spark_recommendation/
├── src/                          # 源代码目录
│   ├── data_preprocessing.py     # 数据预处理模块
│   ├── model_training.py         # 模型训练模块
│   ├── model_evaluation.py       # 模型评估模块
│   ├── recommendation_service.py # 推荐API服务
│   ├── download_data.py          # 数据下载脚本
│   └── main_pipeline.py          # 主流水线脚本
├── tests/                        # 单元测试
│   └── test_data_preprocessing.py
├── data/                         # 数据目录
│   ├── raw/                      # 原始数据
│   └── processed/                # 处理后的数据
├── models/                       # 模型存储目录
├── logs/                         # 日志目录
├── config.yaml                   # 配置文件
├── requirements.txt              # Python依赖
└── README.md                     # 项目说明
```

## 🧪 运行测试

```bash
# 运行所有测试
pytest tests/

# 运行特定测试文件
pytest tests/test_data_preprocessing.py

# 生成测试覆盖率报告
pytest --cov=src tests/
```

## 📈 模型评估

系统支持多种评估指标：

- **RMSE (Root Mean Square Error)**: 预测评分的均方根误差
- **MAE (Mean Absolute Error)**: 预测评分的平均绝对误差
- **Precision@K**: Top-K推荐的精确率
- **Recall@K**: Top-K推荐的召回率

评估结果将保存在 `evaluation_results.json` 文件中。

## 🔍 故障排除

### 常见问题

1. **内存不足错误**
   ```
   解决方案: 在config.yaml中减少executor_memory和driver_memory
   ```

2. **Spark连接失败**
   ```
   解决方案: 检查Java版本，确保使用Java 11
   ```

3. **Redis连接失败**
   ```
   解决方案: 启动Redis服务或在config.yaml中禁用Redis
   ```

4. **数据下载失败**
   ```
   解决方案: 检查网络连接，或手动下载数据集到data/raw/目录
   ```

### 日志查看

系统日志保存在 `logs/` 目录中，可以通过查看日志文件来诊断问题：

```bash
tail -f logs/recommendation_system.log
```

## 🚀 部署指南

### Docker部署 (推荐)

```bash
# 构建Docker镜像
docker build -t spark-recommendation .

# 运行容器
docker run -p 5000:5000 spark-recommendation
```

### 生产环境部署

1. 使用Gunicorn作为WSGI服务器
2. 配置Nginx作为反向代理
3. 使用Redis集群提供高可用缓存
4. 配置Spark集群进行分布式计算

## 📊 性能优化

### 缓存策略

- 推荐结果缓存TTL: 1小时
- 缓存命中率目标: > 80%
- 支持缓存预热和失效策略

### Spark优化

- 启用自适应查询执行 (AQE)
- 合理配置分区数量
- 使用Parquet格式存储数据

## 🤝 贡献指南

1. Fork本项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 创建Pull Request

## 📄 许可证

本项目使用MIT许可证 - 查看 [LICENSE](LICENSE) 文件了解详情。

## 🙏 致谢

- [GroupLens Research](https://grouplens.org/) 提供MovieLens数据集
- [Apache Spark](https://spark.apache.org/) 分布式计算框架
- [Flask](https://flask.palletsprojects.com/) Web框架

## 📞 联系方式

如有问题或建议，请通过以下方式联系：

- 创建Issue: [GitHub Issues](https://github.com/your-repo/issues)
- 邮箱: your-email@example.com

---

**祝您使用愉快！🎉**