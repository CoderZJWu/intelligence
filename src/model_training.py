import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import yaml
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class PricingModelTrainer:
    def __init__(self, config_path: str = "config/config.yaml"):
        """初始化模型训练器"""
        # 获取项目根目录
        if not os.path.isabs(config_path):
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            config_path = os.path.join(project_root, config_path)
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                self.config = yaml.safe_load(f)
        except UnicodeDecodeError:
            with open(config_path, 'r', encoding='gbk') as f:
                self.config = yaml.safe_load(f)
        
        self.model = None
        self.feature_importance = None
        self.shap_values = None
        
    def prepare_data(self, df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
        """准备训练和测试数据"""
        from .feature_engineering import PricingFeatureEngineer
        
        engineer = PricingFeatureEngineer()
        X, y, features = engineer.prepare_features(df, is_training=True)
        
        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        return X_train, X_test, y_train, y_test, features, engineer
    
    def train_model(self, X_train, y_train, X_val=None, y_val=None):
        """训练LightGBM模型"""
        # 获取模型参数
        params = self.config['model']['params']
        
        # 创建数据集
        train_data = lgb.Dataset(X_train, label=y_train)
        
        if X_val is not None and y_val is not None:
            val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
            
            # 训练带验证集的模型
            self.model = lgb.train(
                params,
                train_data,
                valid_sets=[val_data],
                callbacks=[
                    lgb.early_stopping(self.config['model']['training']['early_stopping_rounds']),
                    lgb.log_evaluation(100)
                ]
            )
        else:
            # 训练无验证集的模型
            self.model = lgb.train(params, train_data)
        
        # 计算特征重要性
        self.feature_importance = pd.DataFrame({
            'feature': self.model.feature_name(),
            'importance': self.model.feature_importance(importance_type='gain')
        }).sort_values('importance', ascending=False)
        
        return self.model
    
    def cross_validation(self, X, y, n_folds: int = 5):
        """执行交叉验证"""
        params = self.config['model']['params']
        
        # 创建KFold
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        
        cv_scores = []
        fold_models = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):
            print(f"\n训练Fold {fold}/{n_folds}")
            
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            # 训练模型
            train_data = lgb.Dataset(X_train, label=y_train)
            val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
            
            model = lgb.train(
                params,
                train_data,
                valid_sets=[val_data],
                callbacks=[
                    lgb.early_stopping(50),
                    lgb.log_evaluation(0)
                ]
            )
            
            # 预测和评估
            y_pred = model.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, y_pred))
            mae = mean_absolute_error(y_val, y_pred)
            r2 = r2_score(y_val, y_pred)
            
            cv_scores.append({'fold': fold, 'rmse': rmse, 'mae': mae, 'r2': r2})
            fold_models.append(model)
            
            print(f"Fold {fold} - RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")
        
        # 计算平均分数
        cv_results = pd.DataFrame(cv_scores)
        avg_scores = cv_results[['rmse', 'mae', 'r2']].mean()
        
        print("\n" + "="*50)
        print("交叉验证结果:")
        print(f"平均 RMSE: {avg_scores['rmse']:.4f}")
        print(f"平均 MAE: {avg_scores['mae']:.4f}")
        print(f"平均 R²: {avg_scores['r2']:.4f}")
        print("="*50)
        
        return cv_results, fold_models
    
    def evaluate_model(self, X_test, y_test):
        """评估模型性能"""
        if self.model is None:
            raise ValueError("模型未训练，请先调用train_model方法")
        
        # 预测
        y_pred = self.model.predict(X_test)
        
        # 计算指标
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # 创建评估结果
        results = {
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'predictions': y_pred,
            'actual': y_test.values
        }
        
        # 打印结果
        print("\n模型评估结果:")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE: {mae:.4f}")
        print(f"R² Score: {r2:.4f}")
        
        return results
    
    def shap_analysis(self, X, sample_size: int = 100):
        """执行SHAP分析"""
        if self.model is None:
            raise ValueError("模型未训练，请先调用train_model方法")
        
        # 采样以减少计算时间
        if len(X) > sample_size:
            X_sample = X.sample(sample_size, random_state=42)
        else:
            X_sample = X
        
        # 计算SHAP值
        explainer = shap.TreeExplainer(self.model)
        self.shap_values = explainer.shap_values(X_sample)
        
        # 1. 特征重要性图
        plt.figure(figsize=(10, 8))
        shap.summary_plot(self.shap_values, X_sample, plot_type="bar", show=False)
        plt.title("SHAP Feature Importance (Bar Plot)")
        plt.tight_layout()
        plt.savefig("./reports/shap_feature_importance.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. SHAP摘要图
        plt.figure(figsize=(12, 8))
        shap.summary_plot(self.shap_values, X_sample, show=False)
        plt.title("SHAP Summary Plot")
        plt.tight_layout()
        plt.savefig("./reports/shap_summary.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. 特征依赖图（最重要的特征）
        top_features = self.feature_importance.head(5)['feature'].tolist()
        for feature in top_features:
            plt.figure(figsize=(10, 6))
            shap.dependence_plot(feature, self.shap_values, X_sample, show=False)
            plt.title(f"SHAP Dependence Plot for {feature}")
            plt.tight_layout()
            plt.savefig(f"./reports/shap_dependence_{feature}.png", dpi=300, bbox_inches='tight')
            plt.close()
        
        print("SHAP分析完成，图表已保存到reports目录")
        
        return explainer, self.shap_values
    
    def save_model(self, model_path: str = "./models/trained/pricing_model.pkl"):
        """保存模型和特征"""
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        model_data = {
            'model': self.model,
            'feature_importance': self.feature_importance,
            'config': self.config
        }
        
        joblib.dump(model_data, model_path)
        print(f"模型已保存到: {model_path}")
    
    def load_model(self, model_path: str = "./models/trained/pricing_model.pkl"):
        """加载模型"""
        if os.path.exists(model_path):
            model_data = joblib.load(model_path)
            self.model = model_data['model']
            self.feature_importance = model_data['feature_importance']
            print(f"模型已从 {model_path} 加载")
        else:
            print(f"警告: 模型文件 {model_path} 不存在")
    
    def create_evaluation_report(self, results, save_path: str = "./reports/model_evaluation.txt"):
        """创建模型评估报告"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        with open(save_path, 'w') as f:
            f.write("="*60 + "\n")
            f.write("GPBS 定价模型评估报告\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("="*60 + "\n\n")
            
            f.write("1. 模型性能指标:\n")
            f.write("-"*40 + "\n")
            f.write(f"RMSE: {results['rmse']:.4f}\n")
            f.write(f"MAE: {results['mae']:.4f}\n")
            f.write(f"R² Score: {results['r2']:.4f}\n\n")
            
            f.write("2. 特征重要性 (Top 20):\n")
            f.write("-"*40 + "\n")
            if self.feature_importance is not None:
                for idx, row in self.feature_importance.head(20).iterrows():
                    f.write(f"{row['feature']}: {row['importance']:.4f}\n")
            
            f.write("\n3. 模型参数:\n")
            f.write("-"*40 + "\n")
            for key, value in self.config['model']['params'].items():
                f.write(f"{key}: {value}\n")
        
        print(f"评估报告已保存到: {save_path}")

if __name__ == "__main__":
    # 生成数据并训练模型
    from data_generator import PricingDataGenerator
    from feature_engineering import PricingFeatureEngineer
    
    print("1. 生成模拟数据...")
    generator = PricingDataGenerator()
    df = generator.generate_customer_data(2000)
    
    print(f"数据形状: {df.shape}")
    
    print("\n2. 训练定价模型...")
    trainer = PricingModelTrainer()
    
    # 准备数据
    X_train, X_test, y_train, y_test, features, engineer = trainer.prepare_data(df)
    print(f"训练集形状: {X_train.shape}, 测试集形状: {X_test.shape}")
    
    # 交叉验证
    print("\n3. 执行交叉验证...")
    cv_results, fold_models = trainer.cross_validation(pd.concat([X_train, X_test]), 
                                                      pd.concat([y_train, y_test]))
    
    # 训练最终模型
    print("\n4. 训练最终模型...")
    final_model = trainer.train_model(X_train, y_train)
    
    # 评估模型
    print("\n5. 评估模型性能...")
    results = trainer.evaluate_model(X_test, y_test)
    
    # SHAP分析
    print("\n6. 执行SHAP分析...")
    os.makedirs("./reports", exist_ok=True)
    explainer, shap_values = trainer.shap_analysis(pd.concat([X_train, X_test]))
    
    # 保存模型和编码器
    print("\n7. 保存模型和编码器...")
    trainer.save_model()
    engineer.save_encoders()
    
    # 创建评估报告
    print("\n8. 创建评估报告...")
    trainer.create_evaluation_report(results)
    
    print("\n模型训练完成!")