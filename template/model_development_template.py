"""
Bitcoin Analytics Capstone - Model Development Template
IMPLEMENT YOUR MODEL LOGIC HERE

This is the core template where you implement your Bitcoin accumulation strategy.
The framework supports integration of:
- Polymarket prediction market data
- Bitcoin on-chain metrics
- Technical indicators
- Economic indicators
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

from template.prelude_template import DataLoader, PolymarketUtils


class BitcoinAccumulationModel:
    """
    Core model class for Bitcoin accumulation strategies
    
    This template provides a framework for developing data-driven accumulation
    strategies that can outperform standard Dollar Cost Averaging (DCA).
    """
    
    def __init__(self, 
                 model_name: str = "CustomAccumulationStrategy",
                 base_daily_allocation: float = 100.0,  # Base daily USD allocation
                 lookback_window: int = 30):
        """
        Initialize the accumulation model
        
        Args:
            model_name: Name of your strategy
            base_daily_allocation: Base daily USD amount to allocate
            lookback_window: Number of days to look back for signals
        """
        self.model_name = model_name
        self.base_daily_allocation = base_daily_allocation
        self.lookback_window = lookback_window
        
        # Model components
        self.data_loader = DataLoader()
        self.polymarket_utils = PolymarketUtils()
        
        # Data storage
        self.btc_data = None
        self.polymarket_data = None
        self.features = None
        
        # Model parameters (customize these!)
        self.model_params = {
            'ma_short': 50,           # Short moving average period
            'ma_long': 200,           # Long moving average period
            'rsi_oversold': 30,       # RSI oversold threshold
            'rsi_overbought': 70,     # RSI overbought threshold
            'volatility_window': 30,  # Volatility calculation window
            'sentiment_weight': 0.3,  # Weight for sentiment signals
            'technical_weight': 0.4,  # Weight for technical signals
            'onchain_weight': 0.3     # Weight for on-chain signals
        }
    
    def load_data(self):
        """Load and prepare all necessary data"""
        print(f"Loading data for {self.model_name}...")
        
        # Load Bitcoin data
        self.btc_data = self.data_loader.load_bitcoin_data()
        print(f"Loaded Bitcoin data: {len(self.btc_data)} days")
        
        # Load Polymarket data
        self.polymarket_data = self.data_loader.load_polymarket_data()
        total_polymarket_records = sum(len(data) for data in self.polymarket_data.values())
        print(f"Loaded Polymarket data: {total_polymarket_records} records across categories")
        
        # Generate features
        self.features = self._generate_features()
        print(f"Generated {len(self.features.columns)} features")
        
    def _generate_features(self) -> pd.DataFrame:
        """
        Generate features for the accumulation model
        
        CUSTOMIZE THIS METHOD to add your own features!
        """
        features_df = pd.DataFrame(index=self.btc_data.index)
        
        # === PRICE & TECHNICAL FEATURES ===
        price = self.btc_data['PriceUSD_coinmetrics']
        
        # Moving averages
        features_df['ma_short'] = price.rolling(self.model_params['ma_short']).mean()
        features_df['ma_long'] = price.rolling(self.model_params['ma_long']).mean()
        features_df['ma_ratio'] = features_df['ma_short'] / features_df['ma_long']
        features_df['price_vs_ma_long'] = price / features_df['ma_long']
        
        # Volatility
        returns = price.pct_change()
        features_df['volatility'] = returns.rolling(self.model_params['volatility_window']).std() * np.sqrt(365)
        
        # RSI
        if 'RSI' in self.btc_data.columns:
            features_df['rsi'] = self.btc_data['RSI']
        
        # Price momentum
        features_df['momentum_7d'] = price.pct_change(7)
        features_df['momentum_30d'] = price.pct_change(30)
        
        # === ON-CHAIN FEATURES ===
        if 'MVRV' in self.btc_data.columns:
            features_df['mvrv'] = self.btc_data['MVRV']
            features_df['mvrv_zscore'] = (features_df['mvrv'] - features_df['mvrv'].rolling(365).mean()) / features_df['mvrv'].rolling(365).std()
        
        if 'NVT' in self.btc_data.columns:
            features_df['nvt'] = self.btc_data['NVT']
            features_df['nvt_ma'] = features_df['nvt'].rolling(30).mean()
        
        if 'Active_Addresses' in self.btc_data.columns:
            features_df['active_addresses'] = self.btc_data['Active_Addresses']
            features_df['address_growth'] = features_df['active_addresses'].pct_change(30)
        
        # === POLYMARKET FEATURES ===
        # Market sentiment
        features_df['market_sentiment'] = self.polymarket_utils.calculate_market_sentiment(self.polymarket_data)
        
        # Regime detection
        features_df['market_regime'] = self.polymarket_utils.detect_market_regime(self.btc_data, self.polymarket_data)
        features_df['regime_bull'] = (features_df['market_regime'] == 'Bull').astype(int)
        features_df['regime_bear'] = (features_df['market_regime'] == 'Bear').astype(int)
        
        # Specific Polymarket signals
        if 'finance' in self.polymarket_data and 'fed_rate_cut_prob' in self.polymarket_data['finance'].columns:
            features_df['fed_rate_cut_prob'] = self.polymarket_data['finance']['fed_rate_cut_prob']
            
        if 'crypto' in self.polymarket_data and 'btc_100k_prob' in self.polymarket_data['crypto'].columns:
            features_df['btc_100k_prob'] = self.polymarket_data['crypto']['btc_100k_prob']
        
        # === DERIVED FEATURES ===
        # Fear & Greed proxy
        features_df['fear_greed_proxy'] = (
            (features_df['rsi'] - 50) / 50 * 0.4 +  # RSI component
            np.clip(features_df['market_sentiment'], -1, 1) * 0.3 +  # Sentiment component
            np.clip((features_df['volatility'] - features_df['volatility'].rolling(90).mean()) / features_df['volatility'].rolling(90).std(), -2, 2) * 0.3  # Volatility component
        )
        
        # Buy opportunity score
        features_df['buy_opportunity'] = self._calculate_buy_opportunity_score(features_df)
        
        return features_df.fillna(method='ffill').fillna(0)
    
    def _calculate_buy_opportunity_score(self, features: pd.DataFrame) -> pd.Series:
        """
        Calculate a composite buy opportunity score
        
        CUSTOMIZE THIS METHOD to implement your accumulation logic!
        """
        score = pd.Series(0.0, index=features.index)
        
        # Technical signals (40% weight)
        technical_score = 0
        
        # Below long-term MA = buy opportunity
        if 'price_vs_ma_long' in features.columns:
            technical_score += np.where(features['price_vs_ma_long'] < 0.95, 0.3, 0)  # 5% below MA200
            technical_score += np.where(features['price_vs_ma_long'] < 0.90, 0.2, 0)  # Additional 10% below
        
        # RSI oversold
        if 'rsi' in features.columns:
            technical_score += np.where(features['rsi'] < self.model_params['rsi_oversold'], 0.3, 0)
            technical_score += np.where(features['rsi'] < 25, 0.2, 0)  # Extremely oversold
        
        # High volatility (buying opportunity in dips)
        if 'volatility' in features.columns:
            vol_percentile = features['volatility'].rolling(365).rank(pct=True)
            technical_score += np.where(vol_percentile > 0.8, 0.2, 0)  # High volatility
        
        score += technical_score * self.model_params['technical_weight']
        
        # On-chain signals (30% weight) 
        onchain_score = 0
        
        # MVRV below mean (value territory)
        if 'mvrv_zscore' in features.columns:
            onchain_score += np.where(features['mvrv_zscore'] < -0.5, 0.4, 0)  # Below historical mean
            onchain_score += np.where(features['mvrv_zscore'] < -1.0, 0.3, 0)  # Significantly undervalued
        
        # NVT in reasonable range
        if 'nvt_ma' in features.columns:
            nvt_percentile = features['nvt_ma'].rolling(365).rank(pct=True)
            onchain_score += np.where(nvt_percentile < 0.3, 0.3, 0)  # Low NVT = good value
        
        score += onchain_score * self.model_params['onchain_weight']
        
        # Sentiment signals (30% weight)
        sentiment_score = 0
        
        # Negative sentiment = contrarian buy opportunity
        if 'market_sentiment' in features.columns:
            sentiment_score += np.where(features['market_sentiment'] < -0.2, 0.4, 0)
            sentiment_score += np.where(features['market_sentiment'] < -0.4, 0.3, 0)
        
        # Fear & greed in fear territory
        if 'fear_greed_proxy' in features.columns:
            sentiment_score += np.where(features['fear_greed_proxy'] < -0.3, 0.3, 0)
        
        score += sentiment_score * self.model_params['sentiment_weight']
        
        # Normalize score to [0, 1] range
        score = np.clip(score, 0, 1)
        
        return score
    
    def calculate_daily_allocations(self, start_date: str, end_date: str) -> pd.DataFrame:
        """
        Calculate daily USD allocations for the given period
        
        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            
        Returns:
            pd.DataFrame: Daily allocations with metadata
        """
        if self.features is None:
            raise ValueError("Must load data and generate features first!")
        
        # Filter data for the specified period
        mask = (self.features.index >= start_date) & (self.features.index <= end_date)
        period_features = self.features[mask].copy()
        period_prices = self.btc_data[mask]['PriceUSD_coinmetrics'].copy()
        
        # Calculate allocation multiplier based on buy opportunity score
        opportunity_scores = period_features['buy_opportunity']
        
        # Allocation logic: Base allocation * (1 + opportunity_score)
        # This means:
        # - Minimum allocation: base_daily_allocation * 1.0 (when score = 0)
        # - Maximum allocation: base_daily_allocation * 2.0 (when score = 1)
        allocation_multipliers = 1.0 + opportunity_scores
        daily_allocations = self.base_daily_allocation * allocation_multipliers
        
        # Create results DataFrame
        results = pd.DataFrame({
            'date': period_features.index,
            'price_usd': period_prices,
            'opportunity_score': opportunity_scores,
            'allocation_multiplier': allocation_multipliers,
            'daily_usd_allocation': daily_allocations,
            'daily_btc_purchase': daily_allocations / period_prices,
            
            # Additional context
            'market_regime': period_features['market_regime'],
            'rsi': period_features.get('rsi', np.nan),
            'price_vs_ma200': period_features.get('price_vs_ma_long', np.nan),
            'market_sentiment': period_features['market_sentiment']
        })
        
        results.index = results['date']
        return results
    
    def get_model_summary(self) -> Dict:
        """Get a summary of the model configuration and performance"""
        if self.features is None:
            return {"error": "Model not initialized - call load_data() first"}
        
        summary = {
            'model_name': self.model_name,
            'base_daily_allocation': self.base_daily_allocation,
            'data_period': f"{self.btc_data.index.min()} to {self.btc_data.index.max()}",
            'total_days': len(self.btc_data),
            'features_count': len(self.features.columns),
            'model_parameters': self.model_params,
            
            # Signal statistics
            'opportunity_score_stats': {
                'mean': self.features['buy_opportunity'].mean(),
                'std': self.features['buy_opportunity'].std(),
                'min': self.features['buy_opportunity'].min(),
                'max': self.features['buy_opportunity'].max()
            },
            
            'regime_distribution': self.features['market_regime'].value_counts().to_dict()
        }
        
        return summary


# Example Advanced Model Implementation
class AdvancedPolymarketBTCModel(BitcoinAccumulationModel):
    """
    Advanced model that heavily integrates Polymarket signals
    Example of how to extend the base model
    """
    
    def __init__(self):
        super().__init__(
            model_name="AdvancedPolymarketIntegration",
            base_daily_allocation=100.0,
            lookback_window=45
        )
        
        # Override parameters for more Polymarket integration
        self.model_params.update({
            'sentiment_weight': 0.5,     # Increase sentiment weight
            'technical_weight': 0.3,     # Decrease technical weight
            'onchain_weight': 0.2,       # Decrease on-chain weight
            'polymarket_threshold': 0.3   # Custom Polymarket threshold
        })
    
    def _calculate_buy_opportunity_score(self, features: pd.DataFrame) -> pd.Series:
        """Override with more sophisticated Polymarket integration"""
        # Start with base score
        base_score = super()._calculate_buy_opportunity_score(features)
        
        # Add custom Polymarket enhancements
        polymarket_bonus = 0
        
        # Fed rate cut probability enhancement
        if 'fed_rate_cut_prob' in features.columns:
            # Higher rate cut probability = more bullish for Bitcoin
            polymarket_bonus += features['fed_rate_cut_prob'] * 0.2
        
        # BTC $100K probability (contrarian approach)
        if 'btc_100k_prob' in features.columns:
            # When everyone thinks BTC will hit $100K, be more conservative
            # When probability is low, be more aggressive
            polymarket_bonus += (1 - features['btc_100k_prob']) * 0.1
        
        # Combine scores
        enhanced_score = np.clip(base_score + polymarket_bonus, 0, 1)
        
        return enhanced_score


# Example usage and testing
if __name__ == "__main__":
    # Initialize and test basic model
    print("=== Testing Basic Bitcoin Accumulation Model ===")
    model = BitcoinAccumulationModel()
    model.load_data()
    
    # Get model summary
    summary = model.get_model_summary()
    print(f"\nModel: {summary['model_name']}")
    print(f"Data period: {summary['data_period']}")
    print(f"Average opportunity score: {summary['opportunity_score_stats']['mean']:.3f}")
    
    # Test allocation calculation
    print("\n=== Testing Allocation Calculation ===")
    allocations = model.calculate_daily_allocations('2024-01-01', '2024-02-01')
    print(f"Generated allocations for {len(allocations)} days")
    print(f"Average daily allocation: ${allocations['daily_usd_allocation'].mean():.2f}")
    print(f"Min allocation: ${allocations['daily_usd_allocation'].min():.2f}")
    print(f"Max allocation: ${allocations['daily_usd_allocation'].max():.2f}")
    
    # Test advanced model
    print("\n=== Testing Advanced Polymarket Model ===")
    advanced_model = AdvancedPolymarketBTCModel()
    advanced_model.load_data()
    
    advanced_summary = advanced_model.get_model_summary()
    print(f"Advanced model average opportunity score: {advanced_summary['opportunity_score_stats']['mean']:.3f}")
    
    print("\n=== Model Testing Complete ===")
    print("Next steps:")
    print("1. Customize the _calculate_buy_opportunity_score method")
    print("2. Add your own features in _generate_features")
    print("3. Implement your unique Polymarket integration logic")
    print("4. Run backtests to evaluate performance")