"""
Bitcoin Analytics Capstone - Test Suite
Unit tests for core functionality
"""

import unittest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from template.prelude_template import DataLoader, PolymarketUtils
from template.model_development_template import BitcoinAccumulationModel
from template.backtest_template import BacktestEngine


class TestDataLoader(unittest.TestCase):
    """Test data loading functionality"""
    
    def setUp(self):
        self.loader = DataLoader()
    
    def test_load_bitcoin_data(self):
        """Test Bitcoin data loading"""
        data = self.loader.load_bitcoin_data()
        
        self.assertIsInstance(data, pd.DataFrame)
        self.assertGreater(len(data), 1000)  # Should have multiple years of data
        self.assertIn('PriceUSD_coinmetrics', data.columns)
        self.assertTrue(data.index.is_monotonic_increasing)
        
    def test_load_polymarket_data(self):
        """Test Polymarket data loading"""
        data = self.loader.load_polymarket_data()
        
        self.assertIsInstance(data, dict)
        self.assertIn('politics', data)
        self.assertIn('finance', data)
        self.assertIn('crypto', data)
        
        for category, df in data.items():
            self.assertIsInstance(df, pd.DataFrame)
            self.assertGreater(len(df), 100)


class TestPolymarketUtils(unittest.TestCase):
    """Test Polymarket utilities"""
    
    def setUp(self):
        self.loader = DataLoader()
        self.btc_data = self.loader.load_bitcoin_data()
        self.polymarket_data = self.loader.load_polymarket_data()
    
    def test_calculate_market_sentiment(self):
        """Test market sentiment calculation"""
        sentiment = PolymarketUtils.calculate_market_sentiment(self.polymarket_data)
        
        self.assertIsInstance(sentiment, pd.Series)
        self.assertEqual(len(sentiment), len(self.btc_data))
        self.assertTrue(sentiment.between(-2, 2).all())  # Reasonable range
    
    def test_detect_market_regime(self):
        """Test market regime detection"""
        regimes = PolymarketUtils.detect_market_regime(self.btc_data, self.polymarket_data)
        
        self.assertIsInstance(regimes, pd.Series)
        self.assertEqual(len(regimes), len(self.btc_data))
        self.assertTrue(regimes.isin(['Bull', 'Bear', 'Neutral']).all())


class TestBitcoinAccumulationModel(unittest.TestCase):
    """Test Bitcoin accumulation model"""
    
    def setUp(self):
        self.model = BitcoinAccumulationModel()
        self.model.load_data()
    
    def test_model_initialization(self):
        """Test model initialization"""
        self.assertEqual(self.model.model_name, "CustomAccumulationStrategy")
        self.assertEqual(self.model.base_daily_allocation, 100.0)
        self.assertIsNotNone(self.model.btc_data)
        self.assertIsNotNone(self.model.polymarket_data)
    
    def test_feature_generation(self):
        """Test feature generation"""
        features = self.model.features
        
        self.assertIsInstance(features, pd.DataFrame)
        self.assertGreater(len(features.columns), 10)  # Should have multiple features
        self.assertIn('buy_opportunity', features.columns)
        self.assertIn('market_sentiment', features.columns)
    
    def test_allocation_calculation(self):
        """Test daily allocation calculation"""
        allocations = self.model.calculate_daily_allocations('2024-01-01', '2024-01-31')
        
        self.assertIsInstance(allocations, pd.DataFrame)
        self.assertEqual(len(allocations), 31)  # January has 31 days
        self.assertIn('daily_usd_allocation', allocations.columns)
        self.assertIn('daily_btc_purchase', allocations.columns)
        
        # Check allocation bounds
        self.assertTrue((allocations['daily_usd_allocation'] >= 0).all())
        self.assertTrue((allocations['daily_btc_purchase'] >= 0).all())
    
    def test_model_summary(self):
        """Test model summary generation"""
        summary = self.model.get_model_summary()
        
        self.assertIsInstance(summary, dict)
        self.assertIn('model_name', summary)
        self.assertIn('data_period', summary)
        self.assertIn('opportunity_score_stats', summary)


class TestBacktestEngine(unittest.TestCase):
    """Test backtesting functionality"""
    
    def setUp(self):
        self.model = BitcoinAccumulationModel()
        self.model.load_data()
        
        # Use shorter test period
        self.engine = BacktestEngine(
            start_date="2024-01-01",
            end_date="2024-03-31", 
            rolling_window_days=30
        )
    
    def test_backtest_initialization(self):
        """Test backtest engine initialization"""
        self.assertEqual(self.engine.initial_capital, 36500.0)
        self.assertEqual(self.engine.rolling_window_days, 30)
    
    def test_single_window_backtest(self):
        """Test single window backtesting"""
        start_date = datetime(2024, 1, 1)
        end_date = datetime(2024, 1, 31)
        
        result = self.engine._backtest_window(self.model, start_date, end_date, "TestWindow")
        
        self.assertIsInstance(result, dict)
        self.assertIn('total_usd_invested', result)
        self.assertIn('final_btc', result)
        self.assertIn('sats_per_dollar', result)
        self.assertGreater(result['total_usd_invested'], 0)
        self.assertGreater(result['final_btc'], 0)
    
    def test_dca_benchmark(self):
        """Test DCA benchmark calculation"""
        start_date = datetime(2024, 1, 1)
        end_date = datetime(2024, 1, 31)
        
        dca_result = self.engine._backtest_dca_window(self.model, start_date, end_date, "DCATest")
        
        self.assertIsInstance(dca_result, dict)
        self.assertIn('sats_per_dollar', dca_result)
        self.assertGreater(dca_result['total_usd_invested'], 0)
    
    def test_performance_metrics_calculation(self):
        """Test performance metrics calculation"""
        # Create mock rolling results
        rolling_results = [{
            'strategy_outperformed': True,
            'spd_strategy': 2500,
            'spd_dca': 2400,
            'spd_improvement': 100,
            'btc_outperformance': 0.001,
            'strategy': {'roi': 0.1},
            'dca_benchmark': {'roi': 0.08}
        }]
        
        full_period = {'sats_per_dollar': 2500, 'final_btc': 1.0, 'roi': 0.1}
        benchmark = {'sats_per_dollar': 2400, 'final_btc': 0.99, 'roi': 0.08}
        
        metrics = self.engine._calculate_performance_metrics(rolling_results, full_period, benchmark)
        
        self.assertIsInstance(metrics, dict)
        self.assertIn('win_rate', metrics)
        self.assertIn('model_score', metrics)
        self.assertEqual(metrics['win_rate'], 1.0)  # 100% win rate for our mock data


class TestIntegration(unittest.TestCase):
    """Integration tests for the complete pipeline"""
    
    def test_end_to_end_pipeline(self):
        """Test complete pipeline from data loading to backtesting"""
        # Initialize model
        model = BitcoinAccumulationModel()
        model.load_data()
        
        # Test allocation calculation
        allocations = model.calculate_daily_allocations('2024-01-01', '2024-01-07')  # 1 week
        self.assertEqual(len(allocations), 7)
        
        # Test backtesting
        engine = BacktestEngine(
            start_date="2024-01-01",
            end_date="2024-01-14",
            rolling_window_days=7
        )
        
        results = engine.run_backtest(model, "IntegrationTest")
        
        self.assertIsInstance(results, dict)
        self.assertIn('performance_metrics', results)
        self.assertIn('win_rate', results['performance_metrics'])


if __name__ == '__main__':
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test cases
    test_suite.addTest(unittest.makeSuite(TestDataLoader))
    test_suite.addTest(unittest.makeSuite(TestPolymarketUtils))
    test_suite.addTest(unittest.makeSuite(TestBitcoinAccumulationModel))
    test_suite.addTest(unittest.makeSuite(TestBacktestEngine))
    test_suite.addTest(unittest.makeSuite(TestIntegration))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"TESTS COMPLETED")
    print(f"{'='*60}")
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    
    if result.failures:
        print(f"\nFAILURES:")
        for test, traceback in result.failures:
            print(f"- {test}")
    
    if result.errors:
        print(f"\nERRORS:")
        for test, traceback in result.errors:
            print(f"- {test}")
    
    if result.wasSuccessful():
        print(f"\n✅ ALL TESTS PASSED!")
    else:
        print(f"\n❌ SOME TESTS FAILED!")
    
    exit(0 if result.wasSuccessful() else 1)