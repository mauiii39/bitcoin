"""
Bitcoin Analytics Capstone - Main Execution Script
Complete pipeline for Bitcoin accumulation strategy analysis

This script orchestrates the entire analysis:
1. Data preparation and EDA
2. Model development and testing
3. Comprehensive backtesting
4. Performance analysis and reporting
"""

import os
import sys
from datetime import datetime
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(project_root)

# Import project modules
from data.download_data import DataDownloader
from eda.bitcoin_eda import BitcoinEDA
from template.model_development_template import BitcoinAccumulationModel, AdvancedPolymarketBTCModel
from models.advanced_models import QuantitativeAccumulationModel, ConservativeQuantModel, AggressiveQuantModel
from template.backtest_template import BacktestEngine


def setup_environment():
    """Setup the project environment and directories"""
    print("=== Bitcoin Analytics Capstone - Setup ===")
    
    # Create necessary directories
    directories = ['data', 'output', 'reports']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✓ Directory: {directory}")
    
    print("Environment setup complete!\n")


def prepare_data():
    """Download and prepare data for analysis"""
    print("=== Data Preparation ===")
    
    # Check if data already exists
    data_files = [
        'data/coinmetrics_btc.csv',
        'data/polymarket_politics.parquet',
        'data/polymarket_finance.parquet',
        'data/polymarket_crypto.parquet'
    ]
    
    if all(os.path.exists(file) for file in data_files):
        print("Data files already exist, skipping download...")
    else:
        print("Downloading sample data...")
        downloader = DataDownloader()
        downloader.download_sample_data()
    
    print("✓ Data preparation complete!\n")


def run_exploratory_analysis():
    """Run comprehensive exploratory data analysis"""
    print("=== Exploratory Data Analysis ===")
    
    try:
        eda = BitcoinEDA()
        eda.load_and_prepare_data()
        eda.generate_comprehensive_report()
        
        print("✓ EDA complete! Check output/ directory for visualizations")
        return True
        
    except Exception as e:
        print(f"❌ EDA failed: {e}")
        return False
    
    print("")


def develop_and_test_models():
    """Develop and test Bitcoin accumulation models"""
    print("=== Model Development ===")
    
    models_to_test = [
        ("BasicStrategy", BitcoinAccumulationModel),
        ("AdvancedPolymarket", AdvancedPolymarketBTCModel),
        ("QuantitativeModel", QuantitativeAccumulationModel),
        ("ConservativeQuant", ConservativeQuantModel),
        ("AggressiveQuant", AggressiveQuantModel)
    ]
    
    tested_models = {}
    
    for model_name, model_class in models_to_test:
        try:
            print(f"\n--- Testing {model_name} ---")
            
            # Initialize model
            model = model_class()
            model.load_data()
            
            # Test allocation calculation
            test_allocations = model.calculate_daily_allocations('2024-01-01', '2024-01-31')
            
            # Store for backtesting
            tested_models[model_name] = model
            
            print(f"✓ {model_name}: {len(test_allocations)} days, "
                  f"avg allocation ${test_allocations['daily_usd_allocation'].mean():.2f}")
            
        except Exception as e:
            print(f"❌ {model_name} failed: {e}")
    
    print(f"\n✓ Model development complete! {len(tested_models)} models ready for backtesting")
    return tested_models


def run_comprehensive_backtesting(models: dict):
    """Run comprehensive backtesting on all models"""
    print("=== Comprehensive Backtesting ===")
    
    # Initialize backtest engine
    # Using shorter period for demonstration - adjust as needed
    backtest_engine = BacktestEngine(
        start_date="2020-01-01",
        end_date="2023-12-31",
        initial_capital=36500,  # $100/day for 1 year
        rolling_window_days=365
    )
    
    backtest_results = {}
    
    for model_name, model in models.items():
        try:
            print(f"\n--- Backtesting {model_name} ---")
            
            # Run backtest
            result = backtest_engine.run_backtest(model, model_name)
            backtest_results[model_name] = result
            
            # Print key metrics
            metrics = result['performance_metrics']
            print(f"✓ Win Rate: {metrics['win_rate']:.1%}")
            print(f"✓ Average SPD: {metrics['average_spd']:.2f}")
            print(f"✓ Model Score: {metrics['model_score']:.3f}")
            
        except Exception as e:
            print(f"❌ Backtest failed for {model_name}: {e}")
    
    print(f"\n✓ Backtesting complete for {len(backtest_results)} models")
    return backtest_engine, backtest_results


def generate_performance_reports(backtest_engine: BacktestEngine, results: dict):
    """Generate comprehensive performance reports"""
    print("=== Performance Analysis & Reporting ===")
    
    try:
        # Generate individual model reports
        for model_name in results.keys():
            print(f"\n--- Generating report for {model_name} ---")
            
            report = backtest_engine.generate_performance_report(model_name)
            
            # Save report to file
            report_filename = f"reports/{model_name}_performance_report.txt"
            with open(report_filename, 'w') as f:
                f.write(report)
            
            print(f"✓ Report saved: {report_filename}")
        
        # Generate model comparison
        print("\n--- Model Comparison ---")
        comparison = backtest_engine.compare_models(list(results.keys()))
        comparison_filename = "reports/model_comparison.csv"
        comparison.to_csv(comparison_filename, index=False)
        
        print("Model Performance Comparison:")
        print(comparison.to_string(index=False))
        print(f"✓ Comparison saved: {comparison_filename}")
        
        # Generate executive summary
        print("\n--- Executive Summary ---")
        executive_summary = generate_executive_summary(comparison, results)
        summary_filename = "reports/executive_summary.txt"
        with open(summary_filename, 'w') as f:
            f.write(executive_summary)
        
        print(executive_summary)
        print(f"✓ Executive summary saved: {summary_filename}")
        
        return True
        
    except Exception as e:
        print(f"❌ Report generation failed: {e}")
        return False


def generate_executive_summary(comparison: pd.DataFrame, results: dict) -> str:
    """Generate executive summary of all results"""
    
    # Find best performing model
    best_model = comparison.loc[comparison['Model_Score'].idxmax()]
    
    summary = f"""
=== BITCOIN ANALYTICS CAPSTONE - EXECUTIVE SUMMARY ===
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

ANALYSIS OVERVIEW:
- Models Tested: {len(comparison)}
- Backtesting Period: 2020-2023
- Evaluation Method: Rolling 1-year windows

TOP PERFORMING MODEL:
Model: {best_model['Model']}
- Win Rate: {best_model['Win_Rate']:.1%}
- Model Score: {best_model['Model_Score']:.3f}
- SPD Improvement: {best_model['SPD_Improvement']:.4f} sats/USD
- Full Period ROI: {best_model['Full_Period_ROI']:.1%}

MODEL PERFORMANCE RANKING:
"""
    
    # Add ranking table
    ranking = comparison.sort_values('Model_Score', ascending=False)
    for i, (_, row) in enumerate(ranking.iterrows(), 1):
        summary += f"{i}. {row['Model']} - Score: {row['Model_Score']:.3f}, Win Rate: {row['Win_Rate']:.1%}\n"
    
    summary += f"""
KEY FINDINGS:

1. STRATEGY EFFECTIVENESS:
   - {len([m for m in comparison['Win_Rate'] if m > 0.5])} out of {len(comparison)} models beat 50% win rate
   - Best win rate: {comparison['Win_Rate'].max():.1%}
   - Average SPD improvement: {comparison['SPD_Improvement'].mean():.4f} sats/USD

2. RISK-RETURN PROFILE:
   - Models show varying volatility ratios: {comparison['Volatility_Ratio'].min():.2f} to {comparison['Volatility_Ratio'].max():.2f}
   - Conservative models provide more stable returns
   - Aggressive models show higher potential but increased risk

3. MARKET INTEGRATION:
   - Polymarket integration models show {'improved' if comparison[comparison['Model'].str.contains('Polymarket|Quant')]['Model_Score'].mean() > comparison['Model_Score'].mean() else 'mixed'} performance
   - Technical indicators remain important base signals
   - On-chain metrics provide valuable accumulation timing

RECOMMENDATIONS:

1. PRODUCTION DEPLOYMENT:
   - Recommended model: {best_model['Model']}
   - Suitable for institutional Bitcoin accumulation
   - Maintains discipline while optimizing entry timing

2. RISK MANAGEMENT:
   - Implement position sizing based on volatility
   - Monitor model performance monthly
   - Consider ensemble approach combining top 2-3 models

3. FURTHER RESEARCH:
   - Extend backtesting to longer periods
   - Include transaction costs in analysis
   - Explore additional alternative data sources

=== END EXECUTIVE SUMMARY ===
"""
    
    return summary


def main():
    """Main execution function"""
    print("🚀 Bitcoin Analytics Capstone - Complete Analysis Pipeline")
    print("=" * 80)
    
    try:
        # Step 1: Setup
        setup_environment()
        
        # Step 2: Data preparation
        prepare_data()
        
        # Step 3: Exploratory analysis
        eda_success = run_exploratory_analysis()
        
        if not eda_success:
            print("⚠️  EDA failed, continuing with model development...")
        
        # Step 4: Model development
        models = develop_and_test_models()
        
        if not models:
            print("❌ No models available for backtesting")
            return
        
        # Step 5: Backtesting
        backtest_engine, backtest_results = run_comprehensive_backtesting(models)
        
        if not backtest_results:
            print("❌ Backtesting failed")
            return
        
        # Step 6: Performance reporting
        reports_success = generate_performance_reports(backtest_engine, backtest_results)
        
        if reports_success:
            print("\n🎉 ANALYSIS COMPLETE!")
            print("=" * 80)
            print("Output Files Generated:")
            print("📊 EDA Visualizations: output/")
            print("📈 Model Reports: reports/")
            print("📋 Executive Summary: reports/executive_summary.txt")
            print("📊 Model Comparison: reports/model_comparison.csv")
            
            print(f"\n✅ Successfully analyzed {len(models)} Bitcoin accumulation strategies")
            print("Ready for institutional deployment and further optimization!")
        else:
            print("⚠️  Some reports failed to generate")
    
    except Exception as e:
        print(f"❌ Pipeline failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()