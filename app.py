#!/usr/bin/env python3
"""
GPBS智能定价系统主应用程序 - 修复版本
"""
import sys
import os
from typing import Optional
import argparse
import yaml
import warnings
warnings.filterwarnings('ignore')

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def main():
    parser = argparse.ArgumentParser(description="GPBS智能定价系统")
    parser.add_argument("--mode", choices=["generate-data", "train-model", "run-api", "test"], 
                       default="run-api", help="运行模式")
    parser.add_argument("--n-samples", type=int, default=2000, 
                       help="生成数据时的样本数量")
    parser.add_argument("--host", default="0.0.0.0", help="API主机地址")
    parser.add_argument("--port", type=int, default=8000, help="API端口")
    parser.add_argument("--config", default="config/config.yaml", help="配置文件路径")
    
    args = parser.parse_args()
    
    # 获取项目根目录
    project_root = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(project_root, args.config)
    
    # 加载配置
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    except UnicodeDecodeError:
        with open(config_path, 'r', encoding='gbk') as f:
            config = yaml.safe_load(f)
    
    print(f"运行模式: {args.mode}")
    print(f"配置文件: {config_path}")
    
    if args.mode == "generate-data":
        print(f"生成模拟数据 (样本数: {args.n_samples})...")
        from src.data_generator import PricingDataGenerator
        generator = PricingDataGenerator(config_path)
        df = generator.generate_and_save(args.n_samples)
        print(f"生成 {len(df)} 条记录")
        
    elif args.mode == "train-model":
        print("训练定价模型...")
        from src.data_generator import PricingDataGenerator
        from src.model_training import PricingModelTrainer
        
        # 生成数据
        generator = PricingDataGenerator(config_path)
        df = generator.generate_customer_data(args.n_samples)
        
        # 训练模型
        trainer = PricingModelTrainer(config_path)
        X_train, X_test, y_train, y_test, features, _ = trainer.prepare_data(df)
        trainer.train_model(X_train, y_train, X_test, y_test)
        results = trainer.evaluate_model(X_test, y_test)
        trainer.shap_analysis(X_test)
        trainer.save_model()
        
    elif args.mode == "run-api":
        print("启动API服务...")
        try:
            import uvicorn
            print(f"API服务将在 http://{args.host}:{args.port} 启动")
            print("按 Ctrl+C 停止服务")
            
            # 使用模块字符串启动
            uvicorn.run(
                "src.api_service:app",
                host=args.host,
                port=args.port,
                log_level="info",
                reload=False
            )
        except Exception as e:
            print(f"启动API服务失败: {e}")
            sys.exit(1)
        
    elif args.mode == "test":
        print("运行测试...")
        from src.data_generator import PricingDataGenerator
        from src.utils import ComplianceChecker
        
        # 测试数据生成
        generator = PricingDataGenerator()
        df = generator.generate_customer_data(100)
        print(f"测试数据形状: {df.shape}")
        print(f"数据列: {list(df.columns)[:10]}...")
        
        # 测试合规检查
        checker = ComplianceChecker()
        test_result = checker.check_price_change(
            current_price=100,
            new_price=150,
            tier="Gold",
            segment_code=600
        )
        print(f"合规测试结果: {test_result['status']}")
        
    else:
        print("未知模式，使用 --help 查看帮助")

if __name__ == "__main__":
    main()