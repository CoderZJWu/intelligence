import pandas as pd
import numpy as np
import yaml
from typing import Dict, List, Any
import json
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ComplianceChecker:
    """合规检查器"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.compliance_rules = self.config['compliance']
    
    def check_price_change(self, current_price: float, new_price: float, 
                          tier: str, segment_code: int) -> Dict:
        """检查价格变更是否符合合规要求"""
        
        price_change_pct = (new_price - current_price) / current_price
        tier_constraints = self.compliance_rules['tier_constraints'].get(tier, {})
        
        violations = []
        warnings = []
        
        # 1. 检查最大价格变化
        if price_change_pct > self.compliance_rules['max_price_increase']:
            violations.append(f"价格涨幅{price_change_pct:.1%}超过最大限制{self.compliance_rules['max_price_increase']:.1%}")
        elif price_change_pct < -self.compliance_rules['max_price_decrease']:
            violations.append(f"价格跌幅{abs(price_change_pct):.1%}超过最大限制{self.compliance_rules['max_price_decrease']:.1%}")
        
        # 2. 检查层级特定约束
        if tier in tier_constraints:
            if price_change_pct > tier_constraints.get('max_increase', 0.5):
                violations.append(f"{tier}客户价格涨幅{price_change_pct:.1%}超过层级限制{tier_constraints['max_increase']:.1%}")
            
            min_multiplier = tier_constraints.get('min_price_multiplier', 0.5)
            if new_price < current_price * min_multiplier:
                warnings.append(f"{tier}客户价格低于最低乘数{min_multiplier}")
        
        # 3. 检查segment特定规则
        if segment_code in [600, 500]:  # Banks和Global Corporates
            if price_change_pct > 0.3:  # 对高价值客户更严格
                warnings.append(f"Segment {segment_code}的价格涨幅较高")
        
        # 4. 检查绝对价格
        if new_price <= 0:
            violations.append("价格必须为正数")
        
        # 返回结果
        status = "PASS"
        if violations:
            status = "FAIL"
        elif warnings:
            status = "WARNING"
        
        return {
            'status': status,
            'current_price': current_price,
            'new_price': new_price,
            'change_pct': price_change_pct,
            'violations': violations,
            'warnings': warnings,
            'rules_applied': {
                'max_increase': self.compliance_rules['max_price_increase'],
                'max_decrease': self.compliance_rules['max_price_decrease'],
                'tier_constraints': tier_constraints
            }
        }
    
    def check_batch_compliance(self, pricing_data: List[Dict]) -> pd.DataFrame:
        """批量检查合规性"""
        
        results = []
        
        for data in pricing_data:
            result = self.check_price_change(
                current_price=data.get('current_price', 0),
                new_price=data.get('new_price', 0),
                tier=data.get('tier', 'Silver'),
                segment_code=data.get('segment_code', 300)
            )
            
            result.update({
                'crm_id': data.get('crm_id'),
                'product_code': data.get('product_code'),
                'customer_name': data.get('customer_name')
            })
            
            results.append(result)
        
        return pd.DataFrame(results)

class PricingVisualizer:
    """定价可视化工具"""
    
    def __init__(self):
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        plt.style.use('seaborn-v0_8-darkgrid')
        self.plt = plt
        self.sns = sns
    
    def plot_price_distribution(self, prices: List[float], title: str = "价格分布"):
        """绘制价格分布图"""
        fig, axes = self.plt.subplots(1, 2, figsize=(12, 5))
        
        # 直方图
        axes[0].hist(prices, bins=30, edgecolor='black', alpha=0.7)
        axes[0].axvline(np.mean(prices), color='red', linestyle='--', label=f'平均: ${np.mean(prices):.4f}')
        axes[0].axvline(np.median(prices), color='green', linestyle='--', label=f'中位数: ${np.median(prices):.4f}')
        axes[0].set_xlabel('价格 (USD)')
        axes[0].set_ylabel('频率')
        axes[0].set_title(f'{title} - 直方图')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 箱线图
        axes[1].boxplot(prices, vert=False)
        axes[1].set_xlabel('价格 (USD)')
        axes[1].set_title(f'{title} - 箱线图')
        axes[1].grid(True, alpha=0.3)
        
        self.plt.tight_layout()
        return fig
    
    def plot_compliance_status(self, compliance_results: pd.DataFrame):
        """绘制合规状态图"""
        status_counts = compliance_results['status'].value_counts()
        
        fig, axes = self.plt.subplots(1, 2, figsize=(12, 5))
        
        # 饼图
        axes[0].pie(status_counts.values, labels=status_counts.index, autopct='%1.1f%%')
        axes[0].set_title('合规状态分布')
        
        # 柱状图
        status_counts.plot(kind='bar', ax=axes[1], color=['green', 'orange', 'red'])
        axes[1].set_xlabel('合规状态')
        axes[1].set_ylabel('数量')
        axes[1].set_title('合规状态统计')
        axes[1].grid(True, alpha=0.3)
        
        for i, v in enumerate(status_counts.values):
            axes[1].text(i, v + 0.5, str(v), ha='center')
        
        self.plt.tight_layout()
        return fig
    
    def plot_feature_importance(self, feature_importance: pd.DataFrame, top_n: int = 20):
        """绘制特征重要性图"""
        top_features = feature_importance.head(top_n)
        
        fig, ax = self.plt.subplots(figsize=(10, 8))
        y_pos = np.arange(len(top_features))
        
        ax.barh(y_pos, top_features['importance'])
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_features['feature'])
        ax.invert_yaxis()
        ax.set_xlabel('特征重要性')
        ax.set_title(f'Top {top_n} 特征重要性')
        ax.grid(True, alpha=0.3)
        
        self.plt.tight_layout()
        return fig

class DataValidator:
    """数据验证器"""
    
    @staticmethod
    def validate_pricing_data(df: pd.DataFrame) -> Dict[str, Any]:
        """验证定价数据"""
        validation_results = {
            'is_valid': True,
            'errors': [],
            'warnings': [],
            'summary': {}
        }
        
        # 检查必要列
        required_columns = [
            'country', 'segment_code', 'tier', 'ecp_usd', 'esp_usd',
            'fy24_fee_in_usd', 'fy24_volume'
        ]
        
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            validation_results['is_valid'] = False
            validation_results['errors'].append(f"缺少必要列: {missing_columns}")
        
        # 检查数据类型
        if 'ecp_usd' in df.columns:
            if df['ecp_usd'].min() < 0:
                validation_results['errors'].append("ECP价格不能为负数")
        
        if 'fy24_volume' in df.columns:
            if df['fy24_volume'].min() < 0:
                validation_results['errors'].append("交易量不能为负数")
        
        # 检查分类变量的值
        if 'tier' in df.columns:
            valid_tiers = ['Gold', 'Platinum', 'Silver', 'Portfolio']
            invalid_tiers = set(df['tier'].unique()) - set(valid_tiers)
            if invalid_tiers:
                validation_results['warnings'].append(f"发现无效的tier值: {invalid_tiers}")
        
        if 'segment_code' in df.columns:
            valid_segments = [600, 500, 300, 460]
            invalid_segments = set(df['segment_code'].unique()) - set(valid_segments)
            if invalid_segments:
                validation_results['warnings'].append(f"发现无效的segment_code: {invalid_segments}")
        
        # 统计摘要
        if validation_results['is_valid']:
            validation_results['summary'] = {
                'total_records': len(df),
                'total_columns': len(df.columns),
                'data_types': df.dtypes.to_dict(),
                'missing_values': df.isnull().sum().to_dict(),
                'numeric_summary': df.describe().to_dict() if len(df.select_dtypes(include=[np.number]).columns) > 0 else {}
            }
        
        return validation_results

if __name__ == "__main__":
    # 测试合规检查
    checker = ComplianceChecker()
    
    test_cases = [
        {'current_price': 100, 'new_price': 150, 'tier': 'Gold', 'segment_code': 600},
        {'current_price': 100, 'new_price': 50, 'tier': 'Platinum', 'segment_code': 500},
        {'current_price': 100, 'new_price': 110, 'tier': 'Silver', 'segment_code': 300},
    ]
    
    for i, test in enumerate(test_cases, 1):
        result = checker.check_price_change(**test)
        print(f"测试用例 {i}:")
        print(f"  当前价格: ${test['current_price']}, 新价格: ${test['new_price']}")
        print(f"  状态: {result['status']}")
        print(f"  变更幅度: {result['change_pct']:.1%}")
        if result['violations']:
            print(f"  违规: {result['violations']}")
        if result['warnings']:
            print(f"  警告: {result['warnings']}")
        print()