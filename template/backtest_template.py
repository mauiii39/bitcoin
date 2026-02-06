"""
Bitcoin Analytics Capstone - Backtesting Template
Evaluation engine for Bitcoin accumulation strategies

This module provides comprehensive backtesting functionality to evaluate
Bitcoin accumulation strategies against DCA benchmarks.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
import warnings
warnings.filterwarnings('ignore')

from template.prelude_template import DataLoader
from template.model_development_template import BitcoinAccumulationModel


class BacktestEngine:
    """
    Comprehensive backtesting engine for Bitcoin accumulation strategies
    """
    
    def __init__(self, 
                 start_date: str = "2018-01-01",
                 end_date: str = "2025-12-31",
                 initial_capital: float = 36500.0,  # $100/day for 1 year
                 rolling_window_days: int = 365):
        """
        Initialize the backtest engine
        
        Args:
            start_date: Backtest start date
            end_date: Backtest end date
            initial_capital: Initial capital per rolling window
            rolling_window_days: Rolling window size for evaluation
        """
        self.start_date = pd.to_datetime(start_date)
        self.end_date = pd.to_datetime(end_date)
        self.initial_capital = initial_capital
        self.rolling_window_days = rolling_window_days
        
        # Results storage
        self.backtest_results = {}
        self.performance_metrics = {}
        self.rolling_results = []
        
    def run_backtest(self, model: BitcoinAccumulationModel, model_name: str = None) -> Dict[str, Any]:
        """
        Run comprehensive backtest for a Bitcoin accumulation model
        
        Args:
            model: Initialized BitcoinAccumulationModel instance
            model_name: Optional name override for the model
            
        Returns:
            Dict: Comprehensive backtest results
        """
        if model_name is None:
            model_name = model.model_name
            
        print(f"Running backtest for {model_name}...")
        print(f"Period: {self.start_date.date()} to {self.end_date.date()}")
        print(f"Rolling windows: {self.rolling_window_days} days")
        
        # Ensure model data is loaded
        if model.btc_data is None:
            model.load_data()
        
        # Generate rolling window backtests
        rolling_results = self._run_rolling_windows(model)
        
        # Calculate strategy performance for entire period
        full_period_results = self._run_full_period_backtest(model)
        
        # Generate benchmark comparison (DCA)
        benchmark_results = self._run_dca_benchmark(model)
        
        # Calculate comprehensive metrics
        performance_metrics = self._calculate_performance_metrics(
            rolling_results, full_period_results, benchmark_results
        )
        
        # Store results
        results = {
            'model_name': model_name,
            'backtest_period': f"{self.start_date.date()} to {self.end_date.date()}",
            'rolling_results': rolling_results,
            'full_period_results': full_period_results,
            'benchmark_results': benchmark_results,
            'performance_metrics': performance_metrics,
            'model_config': model.get_model_summary()
        }
        
        self.backtest_results[model_name] = results
        
        print(f"Backtest complete for {model_name}")
        print(f"Win Rate: {performance_metrics['win_rate']:.1%}")
        print(f"Average SPD: {performance_metrics['average_spd']:.6f}")
        print(f"Model Score: {performance_metrics['model_score']:.3f}")
        
        return results
    
    def _run_rolling_windows(self, model: BitcoinAccumulationModel) -> List[Dict]:
        """Run backtests on rolling 1-year windows"""
        rolling_results = []
        
        current_date = self.start_date
        window_count = 0
        
        while current_date + timedelta(days=self.rolling_window_days) <= self.end_date:
            window_start = current_date
            window_end = current_date + timedelta(days=self.rolling_window_days)
            window_count += 1
            
            # Run strategy for this window
            strategy_result = self._backtest_window(
                model, window_start, window_end, f"Window_{window_count}"
            )
            
            # Run DCA benchmark for this window  
            dca_result = self._backtest_dca_window(
                model, window_start, window_end, f"DCA_Window_{window_count}"
            )
            
            # Compare strategy vs DCA
            window_result = {
                'window_id': window_count,
                'start_date': window_start,
                'end_date': window_end,
                'strategy': strategy_result,
                'dca_benchmark': dca_result,
                'strategy_outperformed': strategy_result['final_btc'] > dca_result['final_btc'],
                'btc_outperformance': strategy_result['final_btc'] - dca_result['final_btc'],
                'spd_strategy': strategy_result['sats_per_dollar'],
                'spd_dca': dca_result['sats_per_dollar'],
                'spd_improvement': strategy_result['sats_per_dollar'] - dca_result['sats_per_dollar']
            }
            
            rolling_results.append(window_result)
            
            # Move window forward by 1 day
            current_date += timedelta(days=1)
            
            if window_count % 100 == 0:
                print(f"Processed {window_count} rolling windows...")
        
        print(f"Completed {len(rolling_results)} rolling windows")
        return rolling_results
    
    def _backtest_window(self, model: BitcoinAccumulationModel, start_date, end_date, window_name: str) -> Dict:
        """Backtest strategy for a single window"""
        
        # Get daily allocations from model
        allocations = model.calculate_daily_allocations(
            start_date.strftime('%Y-%m-%d'),
            end_date.strftime('%Y-%m-%d')
        )
        
        # Simulate accumulation
        total_usd_invested = 0
        total_btc_accumulated = 0
        
        for _, row in allocations.iterrows():
            daily_investment = row['daily_usd_allocation']
            btc_purchased = row['daily_btc_purchase']
            
            total_usd_invested += daily_investment
            total_btc_accumulated += btc_purchased
        
        # Calculate final metrics
        final_price = allocations.iloc[-1]['price_usd']
        final_portfolio_value = total_btc_accumulated * final_price
        
        return {
            'window_name': window_name,
            'total_days': len(allocations),
            'total_usd_invested': total_usd_invested,
            'final_btc': total_btc_accumulated,
            'final_price_usd': final_price,
            'final_portfolio_value': final_portfolio_value,
            'sats_per_dollar': (total_btc_accumulated * 100_000_000) / total_usd_invested,  # Sats per USD
            'average_daily_allocation': total_usd_invested / len(allocations),
            'roi': (final_portfolio_value - total_usd_invested) / total_usd_invested
        }
    
    def _backtest_dca_window(self, model: BitcoinAccumulationModel, start_date, end_date, window_name: str) -> Dict:
        """Backtest DCA strategy for a single window"""
        
        # Get price data for the window
        mask = (model.btc_data.index >= start_date) & (model.btc_data.index <= end_date)
        window_prices = model.btc_data[mask]['PriceUSD_coinmetrics']
        
        # DCA: Same amount every day
        daily_dca_amount = model.base_daily_allocation
        
        total_usd_invested = 0
        total_btc_accumulated = 0
        
        for date, price in window_prices.items():
            total_usd_invested += daily_dca_amount
            btc_purchased = daily_dca_amount / price
            total_btc_accumulated += btc_purchased
        
        final_price = window_prices.iloc[-1]
        final_portfolio_value = total_btc_accumulated * final_price
        
        return {
            'window_name': window_name,
            'total_days': len(window_prices),
            'total_usd_invested': total_usd_invested,
            'final_btc': total_btc_accumulated,
            'final_price_usd': final_price,
            'final_portfolio_value': final_portfolio_value,
            'sats_per_dollar': (total_btc_accumulated * 100_000_000) / total_usd_invested,
            'average_daily_allocation': daily_dca_amount,
            'roi': (final_portfolio_value - total_usd_invested) / total_usd_invested
        }
    
    def _run_full_period_backtest(self, model: BitcoinAccumulationModel) -> Dict:
        """Run strategy backtest for the entire period"""
        return self._backtest_window(model, self.start_date, self.end_date, "FullPeriod")
    
    def _run_dca_benchmark(self, model: BitcoinAccumulationModel) -> Dict:
        """Run DCA benchmark for the entire period"""
        return self._backtest_dca_window(model, self.start_date, self.end_date, "DCA_FullPeriod")
    
    def _calculate_performance_metrics(self, rolling_results: List[Dict], 
                                     full_period: Dict, benchmark: Dict) -> Dict:
        """Calculate comprehensive performance metrics"""
        
        # Rolling window metrics
        total_windows = len(rolling_results)
        wins = sum(1 for r in rolling_results if r['strategy_outperformed'])
        win_rate = wins / total_windows if total_windows > 0 else 0
        
        # SPD metrics
        strategy_spds = [r['spd_strategy'] for r in rolling_results]
        dca_spds = [r['spd_dca'] for r in rolling_results]
        spd_improvements = [r['spd_improvement'] for r in rolling_results]
        
        # Portfolio value improvements
        btc_improvements = [r['btc_outperformance'] for r in rolling_results]
        
        # Risk metrics (using rolling returns)
        strategy_returns = [(r['strategy']['roi']) for r in rolling_results]
        dca_returns = [(r['dca_benchmark']['roi']) for r in rolling_results]
        
        # Calculate Model Score (composite metric)
        # Model Score = Win Rate * 0.4 + Normalized SPD Improvement * 0.4 + Risk Adjustment * 0.2
        avg_spd_improvement = np.mean(spd_improvements)
        spd_improvement_normalized = min(avg_spd_improvement / 1000, 1)  # Normalize to [0,1]
        
        strategy_volatility = np.std(strategy_returns)
        dca_volatility = np.std(dca_returns)
        risk_adjustment = max(0, 1 - (strategy_volatility / dca_volatility - 1)) if dca_volatility > 0 else 1
        
        model_score = (
            win_rate * 0.4 + 
            spd_improvement_normalized * 0.4 + 
            risk_adjustment * 0.2
        )
        
        metrics = {
            # Primary KPIs
            'win_rate': win_rate,
            'average_spd': np.mean(strategy_spds),
            'model_score': model_score,
            
            # Detailed rolling metrics
            'total_rolling_windows': total_windows,
            'total_wins': wins,
            'total_losses': total_windows - wins,
            'average_spd_improvement': avg_spd_improvement,
            'median_spd_improvement': np.median(spd_improvements),
            'spd_improvement_std': np.std(spd_improvements),
            
            # BTC accumulation metrics
            'average_btc_improvement': np.mean(btc_improvements),
            'median_btc_improvement': np.median(btc_improvements),
            'max_btc_improvement': np.max(btc_improvements),
            'min_btc_improvement': np.min(btc_improvements),
            
            # Risk metrics
            'strategy_return_volatility': strategy_volatility,
            'dca_return_volatility': dca_volatility,
            'volatility_ratio': strategy_volatility / dca_volatility if dca_volatility > 0 else np.inf,
            
            # Full period comparison
            'full_period_strategy_spd': full_period['sats_per_dollar'],
            'full_period_dca_spd': benchmark['sats_per_dollar'],
            'full_period_spd_improvement': full_period['sats_per_dollar'] - benchmark['sats_per_dollar'],
            'full_period_btc_improvement': full_period['final_btc'] - benchmark['final_btc'],
            'full_period_strategy_roi': full_period['roi'],
            'full_period_dca_roi': benchmark['roi']
        }
        
        return metrics
    
    def generate_performance_report(self, model_name: str) -> str:
        """Generate a comprehensive performance report"""
        if model_name not in self.backtest_results:
            return f"No backtest results found for {model_name}"
        
        results = self.backtest_results[model_name]
        metrics = results['performance_metrics']
        
        report = f"""
=== BITCOIN ACCUMULATION STRATEGY PERFORMANCE REPORT ===
Model: {model_name}
Period: {results['backtest_period']}
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

--- KEY PERFORMANCE INDICATORS ---
Win Rate: {metrics['win_rate']:.1%} ({metrics['total_wins']}/{metrics['total_rolling_windows']} windows)
Average SPD (Sats Per Dollar): {metrics['average_spd']:.2f}
Model Score: {metrics['model_score']:.3f}

--- DETAILED PERFORMANCE ---
Rolling Windows Analysis:
- Total Windows Analyzed: {metrics['total_rolling_windows']}
- Strategy Wins: {metrics['total_wins']}
- Strategy Losses: {metrics['total_losses']}

SPD Performance:
- Average SPD Improvement: {metrics['average_spd_improvement']:.4f} sats/USD
- Median SPD Improvement: {metrics['median_spd_improvement']:.4f} sats/USD
- SPD Consistency (Std): {metrics['spd_improvement_std']:.4f}

BTC Accumulation:
- Average BTC Improvement: {metrics['average_btc_improvement']:.6f} BTC per window
- Best Window Improvement: {metrics['max_btc_improvement']:.6f} BTC
- Worst Window Performance: {metrics['min_btc_improvement']:.6f} BTC

Risk Analysis:
- Strategy Return Volatility: {metrics['strategy_return_volatility']:.3f}
- DCA Return Volatility: {metrics['dca_return_volatility']:.3f}
- Volatility Ratio: {metrics['volatility_ratio']:.3f}

--- FULL PERIOD PERFORMANCE ---
Strategy Total Return: {metrics['full_period_strategy_roi']:.1%}
DCA Total Return: {metrics['full_period_dca_roi']:.1%}
SPD Improvement: {metrics['full_period_spd_improvement']:.4f} sats/USD
BTC Accumulation Advantage: {metrics['full_period_btc_improvement']:.6f} BTC

--- MODEL CONFIGURATION ---
Base Daily Allocation: ${results['model_config']['base_daily_allocation']}
Model Parameters: {results['model_config']['model_parameters']}
Features Used: {results['model_config']['features_count']}

--- RECOMMENDATIONS ---
"""
        
        # Add recommendations based on performance
        if metrics['win_rate'] > 0.6:
            report += "✓ Strong strategy - Win rate above 60%\n"
        elif metrics['win_rate'] > 0.5:
            report += "• Moderate strategy - Win rate above 50%\n"
        else:
            report += "⚠ Strategy needs improvement - Win rate below 50%\n"
            
        if metrics['model_score'] > 0.7:
            report += "✓ Excellent model score - Ready for production\n"
        elif metrics['model_score'] > 0.5:
            report += "• Good model score - Consider further optimization\n"
        else:
            report += "⚠ Low model score - Significant improvements needed\n"
            
        if metrics['volatility_ratio'] < 1.2:
            report += "✓ Risk-controlled strategy - Volatility similar to DCA\n"
        else:
            report += "⚠ Higher volatility than DCA - Monitor risk management\n"
        
        report += "\n=== END REPORT ===\n"
        
        return report
    
    def compare_models(self, model_names: List[str]) -> pd.DataFrame:
        """Compare multiple model performances"""
        comparison_data = []
        
        for model_name in model_names:
            if model_name in self.backtest_results:
                metrics = self.backtest_results[model_name]['performance_metrics']
                comparison_data.append({
                    'Model': model_name,
                    'Win_Rate': metrics['win_rate'],
                    'Average_SPD': metrics['average_spd'],
                    'Model_Score': metrics['model_score'],
                    'SPD_Improvement': metrics['average_spd_improvement'],
                    'BTC_Improvement': metrics['average_btc_improvement'],
                    'Volatility_Ratio': metrics['volatility_ratio'],
                    'Full_Period_ROI': metrics['full_period_strategy_roi']
                })
        
        return pd.DataFrame(comparison_data).round(4)


# Example usage
if __name__ == "__main__":
    from template.model_development_template import BitcoinAccumulationModel, AdvancedPolymarketBTCModel
    
    print("=== Bitcoin Accumulation Strategy Backtesting ===")
    
    # Initialize backtest engine
    backtest_engine = BacktestEngine(
        start_date="2020-01-01",  # Shorter period for testing
        end_date="2022-12-31",
        initial_capital=36500,
        rolling_window_days=365
    )
    
    # Test basic model
    print("\n--- Testing Basic Model ---")
    basic_model = BitcoinAccumulationModel()
    basic_results = backtest_engine.run_backtest(basic_model, "BasicStrategy")
    
    # Test advanced model
    print("\n--- Testing Advanced Model ---") 
    advanced_model = AdvancedPolymarketBTCModel()
    advanced_results = backtest_engine.run_backtest(advanced_model, "AdvancedPolymarket")
    
    # Generate performance reports
    print("\n" + "="*80)
    print("BASIC MODEL REPORT:")
    print(backtest_engine.generate_performance_report("BasicStrategy"))
    
    print("\n" + "="*80)
    print("ADVANCED MODEL REPORT:")
    print(backtest_engine.generate_performance_report("AdvancedPolymarket"))
    
    # Model comparison
    print("\n" + "="*80)
    print("MODEL COMPARISON:")
    comparison = backtest_engine.compare_models(["BasicStrategy", "AdvancedPolymarket"])
    print(comparison)
    
    print("\n=== Backtesting Complete ===")
    print("Next steps:")
    print("1. Analyze the performance reports")
    print("2. Identify which signals contribute most to performance")
    print("3. Optimize model parameters")
    print("4. Test additional model variations")