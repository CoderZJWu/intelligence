# GPBS-Intelligence: AI Pricing Simulator

## 项目概述
基于LightGBM的银行定价模拟器，根据输入参数（客户细分、产品层级、交易量等）预测建议价格（ecp_usd）。

## 核心功能
1. **模拟数据生成**：符合银行定价逻辑的10,000条样本
2. **特征工程**：生成avg_cp_at_*等关键衍生特征
3. **模型训练**：LightGBM回归模型（RMSE < 0.05）
4. **决策解释**：SHAP可视化分析
5. **API服务**：实时价格预测

## 快速开始
```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 生成模拟数据 & 训练模型
python app.py --mode generate-data --n-samples 2000
python app.py --mode train-model

# 3. 运行API
python app.py --mode run-api

# 4. 测试API
curl -X 'POST' \
  'http://localhost:8000/predict' \
  -H 'Content-Type: application/json' \
  -d '{
    "country": "SG",
    "segment_code": 600,
    "tier": "Gold",
    "volume": 5000,
    "currency": "USD",
    "product_level1": "Payments",
    "product_level2": "ACH"
  }'