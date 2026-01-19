import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import yaml
import os
from typing import Tuple, Dict, List
import warnings
import sys

warnings.filterwarnings('ignore')

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

def load_config_safely(config_path: str) -> Dict:
    """安全加载配置文件"""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    except UnicodeDecodeError:
        try:
            with open(config_path, 'r', encoding='gbk') as f:
                return yaml.safe_load(f)
        except:
            # 如果都失败，使用默认配置
            return get_default_config()

def get_default_config() -> Dict:
    """获取默认配置"""
    return {
        'features': {
            'categorical': [
                'country', 'segment_name', 'segment_code', 'tier',
                'product_level_1', 'product_level_2', 'product_code',
                'charge_code', 'charge_currency', 'computation_method',
                'cash_revenue_bin', 'cib_revenue_bin'
            ],
            'numerical': [
                'ecp_usd', 'esp_usd', 'fy23_fee_in_usd', 'fy23_volume',
                'fy24_fee_in_usd', 'fy24_volume', 'avg_cp_at_country',
                'avg_cp_at_cash_bin', 'avg_cp_at_cib_rev_bin',
                'avg_cp_at_seg', 'avg_cp_at_tier', 'avg_cp_at_wa_volume'
            ]
        },
        'model': {
            'params': {
                'objective': 'regression',
                'metric': 'rmse',
                'num_leaves': 31,
                'learning_rate': 0.05,
                'feature_fraction': 0.8,
                'bagging_fraction': 0.8,
                'bagging_freq': 5,
                'verbosity': -1
            }
        }
    }

class PricingFeatureEngineer:
    """定价特征工程处理器"""
    
    def __init__(self, config_path: str = None):
        """初始化特征工程"""
        if config_path is None:
            config_path = os.path.join(project_root, 'config', 'config.yaml')
        
        # 确保路径是绝对路径
        if not os.path.isabs(config_path):
            config_path = os.path.join(project_root, config_path)
        
        # 加载配置
        self.config = load_config_safely(config_path)
        
        # 设置特征列表
        self.categorical_features = self.config.get('features', {}).get('categorical', [])
        self.numerical_features = self.config.get('features', {}).get('numerical', [])
        
        self.label_encoders = {}
        self.scalers = {}
        self.feature_columns = []
    
    def create_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """创建衍生特征"""
        df = df.copy()
        
        # 1. 历史表现特征
        df['revenue_growth'] = (df['fy24_fee_in_usd'] - df['fy23_fee_in_usd']) / (df['fy23_fee_in_usd'] + 1)
        df['volume_growth'] = (df['fy24_volume'] - df['fy23_volume']) / (df['fy23_volume'] + 1)
        
        # 2. 价格比率特征
        df['ecp_to_country_avg'] = df['ecp_usd'] / (df['avg_cp_at_country'] + 1e-6)
        df['ecp_to_seg_avg'] = df['ecp_usd'] / (df['avg_cp_at_seg'] + 1e-6)
        df['ecp_to_tier_avg'] = df['ecp_usd'] / (df['avg_cp_at_tier'] + 1e-6)
        
        # 3. 客户层级编码
        tier_mapping = {'Platinum': 4, 'Gold': 3, 'Silver': 2, 'Portfolio': 3}
        df['tier_encoded'] = df['tier'].map(tier_mapping)
        
        return df
    
    def encode_categorical_features(self, df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
        """编码分类特征"""
        df_encoded = df.copy()
        
        for col in self.categorical_features:
            if col in df_encoded.columns and col in df_encoded:
                if is_training:
                    le = LabelEncoder()
                    df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                    self.label_encoders[col] = le
                else:
                    if col in self.label_encoders:
                        try:
                            df_encoded[col] = self.label_encoders[col].transform(df_encoded[col].astype(str))
                        except:
                            # 处理未知类别
                            df_encoded[col] = -1
        
        return df_encoded
    
    def scale_numerical_features(self, df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
        """标准化数值特征"""
        df_scaled = df.copy()
        
        for col in self.numerical_features:
            if col in df_scaled.columns and col in df_scaled:
                if is_training:
                    scaler = StandardScaler()
                    df_scaled[col] = scaler.fit_transform(df_scaled[[col]])
                    self.scalers[col] = scaler
                else:
                    if col in self.scalers:
                        df_scaled[col] = self.scalers[col].transform(df_scaled[[col]])
        
        return df_scaled
    
    def prepare_features(self, df: pd.DataFrame, target_col: str = 'ecp_usd', 
                         is_training: bool = True) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
        """准备特征矩阵和目标变量"""
        # 创建衍生特征
        df_enhanced = self.create_derived_features(df)
        
        # 获取所有特征列
        all_features = list(set(
            self.categorical_features + 
            self.numerical_features + 
            [col for col in df_enhanced.columns if col not in df.columns]
        ))
        
        # 移除目标列和其他不需要的列
        exclude_cols = [target_col, 'crm_id', 'customer_name', 'created_date']
        
        feature_cols = [col for col in all_features if col not in exclude_cols and col in df_enhanced.columns]
        
        # 确保所有特征都存在
        for col in feature_cols:
            if col not in df_enhanced.columns:
                df_enhanced[col] = 0
        
        # 编码分类特征
        X_encoded = self.encode_categorical_features(df_enhanced[feature_cols], is_training)
        
        # 缩放数值特征
        X_scaled = self.scale_numerical_features(X_encoded, is_training)
        
        if is_training:
            y = df[target_col]
            return X_scaled, y, feature_cols
        else:
            return X_scaled, feature_cols
    
    def save_encoders(self, path: str = "models/trained/encoders.pkl"):
        """保存编码器和缩放器"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({
            'label_encoders': self.label_encoders,
            'scalers': self.scalers
        }, path)
        print(f"编码器已保存到: {path}")
    
    def load_encoders(self, path: str = "models/trained/encoders.pkl"):
        """加载编码器和缩放器"""
        if os.path.exists(path):
            encoders = joblib.load(path)
            self.label_encoders = encoders['label_encoders']
            self.scalers = encoders['scalers']
            print(f"编码器已从 {path} 加载")

if __name__ == "__main__":
    # 测试代码
    print("测试特征工程...")
    engineer = PricingFeatureEngineer()
    print(f"分类特征: {engineer.categorical_features}")
    print(f"数值特征: {engineer.numerical_features}")