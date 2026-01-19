"""
修复编码问题的数据生成器
"""

import pandas as pd
import numpy as np
from datetime import datetime
import random
from typing import Dict, List, Tuple
import yaml
import os
import sys

class PricingDataGenerator:
    def __init__(self, config_path: str = "config/config.yaml"):
        """初始化数据生成器"""
        # 确保config路径是相对于项目根目录的
        if not os.path.isabs(config_path):
            # 获取项目根目录
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            config_path = os.path.join(project_root, config_path)
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                self.config = yaml.safe_load(f)
        except UnicodeDecodeError:
            # 如果utf-8失败，尝试其他编码
            with open(config_path, 'r', encoding='gbk') as f:
                self.config = yaml.safe_load(f)
        
        # 定义基础数据
        self.countries = ['SG', 'US', 'UK', 'HK', 'AU', 'CN', 'JP', 'DE', 'FR', 'CH']
        
        self.segments = {
            'Banks-600': {'code': 600, 'base_price': 0.5},
            'Global Corporates-500': {'code': 500, 'base_price': 0.8},
            'Middle Market-300': {'code': 300, 'base_price': 0.3},
            'Traders & Buyers-460': {'code': 460, 'base_price': 0.4}
        }
        
        self.tiers = ['Gold', 'Platinum', 'Silver', 'Portfolio']
        self.tier_weights = {'Platinum': 1.5, 'Gold': 1.3, 'Silver': 1.0, 'Portfolio': 1.2}
        
        self.products = {
            'Payments': ['ACH', 'BT'],
            'Clearing': ['Clearing'],
            'Collections': ['CO', 'OTT'],
            'Liquidity': ['CASH']
        }
        
        self.currencies = ['USD', 'SGD']
        self.computation_methods = ['Fixed flat', 'flat absolute']
        
    def generate_customer_data(self, n_customers: int = 1000) -> pd.DataFrame:
        """生成客户主数据"""
        data = []
        
        for i in range(n_customers):
            customer_id = f"CUST{str(i+1).zfill(5)}"
            crm_id = f"CRM{customer_id}"
            customer_name = f"Customer_{i+1}"
            
            # 随机选择属性
            country = random.choice(self.countries)
            segment_name = random.choice(list(self.segments.keys()))
            segment_code = self.segments[segment_name]['code']
            tier = random.choice(self.tiers)
            
            # 为每个客户生成多个产品
            for product_l1 in self.products:
                for product_l2 in self.products[product_l1]:
                    # 生成产品代码
                    if product_l1 == 'Payments':
                        product_code = f"CAPYMT{product_l2}{random.randint(1,4)}"
                    elif product_l1 == 'Clearing':
                        product_code = f"CLR{str(random.randint(1,3)).zfill(3)}"
                    elif product_l1 == 'Collections':
                        product_code = f"COL{str(random.randint(1,3)).zfill(3)}"
                    else:  # Liquidity
                        product_code = f"LIQ{str(random.randint(1,3)).zfill(3)}"
                    
                    charge_code = f"CHG{product_code}"
                    
                    # 生成历史数据
                    base_price = self.segments[segment_name]['base_price']
                    tier_multiplier = self.tier_weights[tier]
                    
                    # 当前ECP和ESP
                    ecp_usd = base_price * tier_multiplier * random.uniform(0.8, 1.2)
                    esp_usd = ecp_usd * random.uniform(0.9, 1.1)
                    
                    # FY23和FY24数据
                    fy23_volume = random.randint(1000, 100000)
                    fy23_fee = fy23_volume * ecp_usd * random.uniform(0.9, 1.1)
                    
                    growth = random.uniform(0.8, 1.3)  # 业务增长
                    fy24_volume = int(fy23_volume * growth)
                    fy24_fee = fy24_volume * ecp_usd * random.uniform(0.9, 1.1)
                    
                    # 市场基准价格
                    avg_cp_country = base_price * random.uniform(0.9, 1.1)
                    avg_cp_seg = base_price * random.uniform(0.95, 1.05)
                    avg_cp_tier = base_price * tier_multiplier * random.uniform(0.95, 1.05)
                    
                    # 收入bin
                    total_revenue = fy23_fee + fy24_fee
                    if total_revenue > 1000000:
                        revenue_bin = 'High'
                    elif total_revenue > 100000:
                        revenue_bin = 'Medium'
                    else:
                        revenue_bin = 'Low'
                    
                    data.append({
                        'country': country,
                        'crm_id': crm_id,
                        'customer_name': customer_name,
                        'segment_name': segment_name,
                        'segment_code': segment_code,
                        'tier': tier,
                        'product_level_1': product_l1,
                        'product_level_2': product_l2,
                        'product_code': product_code,
                        'charge_code': charge_code,
                        'charge_currency': random.choice(self.currencies),
                        'computation_method': random.choice(self.computation_methods),
                        'ecp_usd': round(ecp_usd, 4),
                        'esp_usd': round(esp_usd, 4),
                        'fy23_fee_in_usd': round(fy23_fee, 2),
                        'fy23_volume': fy23_volume,
                        'fy24_fee_in_usd': round(fy24_fee, 2),
                        'fy24_volume': fy24_volume,
                        'cash_revenue_bin': revenue_bin,
                        'cib_revenue_bin': revenue_bin,
                        'avg_cp_at_country': round(avg_cp_country, 4),
                        'avg_cp_at_cash_bin': round(base_price * random.uniform(0.9, 1.1), 4),
                        'avg_cp_at_cib_rev_bin': round(base_price * random.uniform(0.9, 1.1), 4),
                        'avg_cp_at_seg': round(avg_cp_seg, 4),
                        'avg_cp_at_tier': round(avg_cp_tier, 4),
                        'avg_cp_at_wa_volume': round(base_price * random.uniform(0.95, 1.05), 4),
                        'created_date': datetime.now().strftime('%Y-%m-%d')
                    })
        
        return pd.DataFrame(data)
    
    def save_dataset(self, df: pd.DataFrame, filepath: str = "data/raw/pricing_data.csv"):
        """保存数据集"""
        # 确保路径是相对于项目根目录的
        if not os.path.isabs(filepath):
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            filepath = os.path.join(project_root, filepath)
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        df.to_csv(filepath, index=False, encoding='utf-8-sig')
        print(f"数据集已保存到: {filepath}")
        print(f"数据形状: {df.shape}")
        print(f"数据列: {df.columns.tolist()}")
        
    def generate_and_save(self, n_customers: int = 1000):
        """生成并保存数据集"""
        df = self.generate_customer_data(n_customers)
        self.save_dataset(df)
        return df

if __name__ == "__main__":
    generator = PricingDataGenerator()
    df = generator.generate_and_save(1000)
    print("\n前5行数据示例:")
    print(df.head())