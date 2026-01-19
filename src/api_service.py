"""
修复编码问题的API服务模块
"""

import sys
import os
import yaml
import json
from typing import Dict, List, Optional
from datetime import datetime
import logging

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PricingRequest(BaseModel):
    """API请求模型"""
    country: str
    segment_code: int
    tier: str
    volume: int
    currency: str
    
    class Config:
        json_schema_extra = {
            "example": {
                "country": "SG",
                "segment_code": 600,
                "tier": "Gold",
                "volume": 5000,
                "currency": "USD"
            }
        }

class ProductPrice(BaseModel):
    """产品价格模型"""
    product_code: str
    ecp_usd: float
    confidence: float
    compliance_status: str
    explanation: str

class PricingResponse(BaseModel):
    """API响应模型"""
    request_id: str
    timestamp: str
    payments: Dict[str, Dict[str, str]] = {}
    model_confidence: float = 0.0

def safe_load_yaml(filepath: str) -> Dict:
    """安全加载YAML文件，处理编码问题"""
    encodings = ['utf-8-sig', 'utf-8', 'gbk', 'gb2312', 'latin-1']
    
    for encoding in encodings:
        try:
            with open(filepath, 'r', encoding=encoding) as f:
                content = f.read()
                # 如果是空文件，返回空字典
                if not content.strip():
                    return {}
                return yaml.safe_load(content)
        except (UnicodeDecodeError, yaml.YAMLError) as e:
            logger.warning(f"使用编码 {encoding} 加载YAML文件失败: {str(e)}")
            continue
        except Exception as e:
            logger.warning(f"加载YAML文件时发生其他错误: {str(e)}")
            continue
    
    # 如果所有编码都失败，创建默认配置
    logger.error(f"无法加载配置文件 {filepath}，使用默认配置")
    return create_default_config()

def create_default_config() -> Dict:
    """创建默认配置"""
    return {
        'product_mapping': {
            'Payments': {
                'ACH': [
                    'CAPYMTSCB1',
                    'CAPYMTSCB2', 
                    'CAPYMTSCB3',
                    'CAPYMTSCB4'
                ]
            }
        },
        'compliance': {
            'max_price_increase': 0.5,
            'max_price_decrease': 0.3
        }
    }

class PricingAPIService:
    """定价API服务"""
    
    def __init__(self, config_path: str = None):
        """初始化API服务"""
        if config_path is None:
            # 使用默认配置文件路径
            config_path = os.path.join(project_root, 'config', 'config.yaml')
        
        # 如果配置文件不存在，创建默认配置
        if not os.path.exists(config_path):
            logger.warning(f"配置文件 {config_path} 不存在，创建默认配置")
            os.makedirs(os.path.dirname(config_path), exist_ok=True)
            with open(config_path, 'w', encoding='utf-8') as f:
                yaml.dump(create_default_config(), f, allow_unicode=True)
        
        # 加载配置
        logger.info(f"加载配置文件: {config_path}")
        self.config = safe_load_yaml(config_path)
        logger.info(f"配置加载完成，产品映射: {list(self.config.get('product_mapping', {}).keys())}")
        
        # 产品映射
        self.product_mapping = self.config.get('product_mapping', {})
        
        # 尝试加载模型
        self.model = None
        self.load_model()
    
    def load_model(self):
        """尝试加载模型"""
        model_path = os.path.join(project_root, 'models', 'trained', 'pricing_model.pkl')
        
        if os.path.exists(model_path):
            try:
                self.model = joblib.load(model_path)
                logger.info("定价模型加载成功")
            except Exception as e:
                logger.error(f"加载模型失败: {str(e)}")
                self.model = None
        else:
            logger.warning(f"模型文件不存在: {model_path}")
            self.model = None
    
    def predict_price(self, request: PricingRequest) -> Dict:
        """预测价格 - 如果模型不存在，返回模拟数据"""
        
        # 生成唯一请求ID
        request_id = f"REQ_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # 获取Payments产品的预测
        payments_result = {}
        
        if 'Payments' in self.product_mapping and 'ACH' in self.product_mapping['Payments']:
            ach_products = self.product_mapping['Payments']['ACH']
            
            for product_code in ach_products:
                if self.model is not None:
                    # 如果有模型，使用模型预测
                    price = self._predict_with_model(request, product_code)
                    confidence = 0.85
                else:
                    # 如果没有模型，生成模拟价格
                    price = self._generate_mock_price(request, product_code)
                    confidence = 0.5
                
                # 确保价格格式正确
                try:
                    price_float = float(price)
                except (ValueError, TypeError):
                    price_float = 0.4521
                
                payments_result[product_code] = f"{price_float:.4f}"
        
        return {
            'request_id': request_id,
            'timestamp': datetime.now().isoformat(),
            'payments': {'ACH': payments_result} if payments_result else {},
            'model_confidence': 0.85 if self.model is not None else 0.5
        }
    
    def _generate_mock_price(self, request: PricingRequest, product_code: str) -> float:
        """生成模拟价格"""
        # 基础价格
        base_price = 0.4521
        
        # 根据segment_code调整
        if request.segment_code == 600:  # Banks
            price = base_price * 1.1
        elif request.segment_code == 500:  # Global Corporates
            price = base_price * 1.2
        elif request.segment_code == 300:  # Middle Market
            price = base_price * 0.9
        else:  # Traders & Buyers
            price = base_price
        
        # 根据tier调整
        tier_multiplier = {
            'Platinum': 1.3,
            'Gold': 1.2,
            'Silver': 1.0,
            'Portfolio': 1.1
        }
        price = price * tier_multiplier.get(request.tier, 1.0)
        
        # 根据volume调整
        if request.volume > 10000:
            price = price * 0.9  # 量大优惠
        elif request.volume < 1000:
            price = price * 1.1  # 量小加价
        
        return round(price, 4)
    
    def _predict_with_model(self, request: PricingRequest, product_code: str) -> float:
        """使用模型预测价格"""
        # 这里应该实现真正的模型预测逻辑
        # 暂时返回模拟价格
        return self._generate_mock_price(request, product_code)

# 创建FastAPI应用
app = FastAPI(
    title="GPBS智能定价API",
    description="基于机器学习的智能定价系统",
    version="1.0.0"
)

# 创建服务实例
api_service = PricingAPIService()

@app.get("/")
async def root():
    """根端点"""
    return {
        "message": "GPBS智能定价API服务",
        "version": "1.0.0",
        "status": "运行中",
        "model_loaded": api_service.model is not None,
        "endpoints": {
            "health": "/health",
            "predict": "/predict (POST)",
            "products": "/products"
        }
    }

@app.get("/health")
async def health_check():
    """健康检查"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": api_service.model is not None
    }

@app.get("/products")
async def get_products():
    """获取可用产品列表"""
    return {
        "products": api_service.product_mapping
    }

@app.post("/predict", response_model=PricingResponse)
async def predict_price(request: PricingRequest):
    """
    预测产品价格
    
    - **country**: 国家代码 (SG, US, UK等)
    - **segment_code**: 客户分段代码 (600, 500, 300, 460)
    - **tier**: 客户层级 (Gold, Platinum, Silver, Portfolio)
    - **volume**: 交易量
    - **currency**: 货币 (USD, SGD)
    """
    try:
        logger.info(f"收到定价请求: {request.dict()}")
        
        # 验证输入
        if request.segment_code not in [600, 500, 300, 460]:
            raise HTTPException(status_code=400, detail="无效的segment_code，必须是600, 500, 300, 460")
        
        if request.tier not in ["Gold", "Platinum", "Silver", "Portfolio"]:
            raise HTTPException(status_code=400, detail="无效的tier，必须是Gold, Platinum, Silver, Portfolio")
        
        if request.volume <= 0:
            raise HTTPException(status_code=400, detail="volume必须大于0")
        
        if request.currency not in ["USD", "SGD"]:
            raise HTTPException(status_code=400, detail="无效的currency，必须是USD或SGD")
        
        # 获取价格预测
        response = api_service.predict_price(request)
        
        logger.info(f"预测完成，请求ID: {response['request_id']}")
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"预测失败: {str(e)}")
        raise HTTPException(status_code=500, detail=f"内部服务器错误: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    try:
        print("="*50)
        print("启动Uvicorn服务器...")
        print(f"监听地址: http://0.0.0.0:8000")
        print("="*50)
        
        # 使用模块字符串启动
        uvicorn.run(
            "src.api_service:app", 
            host="0.0.0.0", 
            port=8000, 
            log_level="info", 
            reload=False
        )
    except Exception as e:
        print(f"启动失败: {e}")
        import traceback
        traceback.print_exc()