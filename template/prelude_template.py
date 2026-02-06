"""
Bitcoin Analytics Capstone - Prelude Template
Data loading and utilities for Bitcoin analysis and Polymarket integration
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import requests
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class DataLoader:
    """Core data loading functionality for Bitcoin and Polymarket data"""
    
    def __init__(self, data_dir: str = "data/"):
        self.data_dir = data_dir
        self.btc_data = None
        self.polymarket_data = None
        
    def load_bitcoin_data(self) -> pd.DataFrame:
        """
        Load Bitcoin price and on-chain data from CoinMetrics
        
        Returns:
            pd.DataFrame: Bitcoin data with datetime index
        """
        try:
            # Priority: Load from local CSV if available
            btc_file = os.path.join(self.data_dir, "coinmetrics_btc.csv")
            if os.path.exists(btc_file):
                df = pd.read_csv(btc_file, index_col=0, parse_dates=True)
            else:
                # Fallback: Generate sample data for development
                df = self._generate_sample_btc_data()
                
            # Standardize column naming
            if 'PriceUSD' in df.columns:
                df['PriceUSD_coinmetrics'] = df['PriceUSD']
                
            self.btc_data = df
            return df
            
        except Exception as e:
            print(f"Error loading Bitcoin data: {e}")
            return self._generate_sample_btc_data()
    
    def load_polymarket_data(self) -> Dict[str, pd.DataFrame]:
        """
        Load Polymarket prediction market data
        
        Returns:
            Dict[str, pd.DataFrame]: Dictionary of market category data
        """
        try:
            polymarket_files = {
                'politics': 'polymarket_politics.parquet',
                'finance': 'polymarket_finance.parquet',
                'crypto': 'polymarket_crypto.parquet'
            }
            
            data = {}
            for category, filename in polymarket_files.items():
                file_path = os.path.join(self.data_dir, filename)
                if os.path.exists(file_path):
                    data[category] = pd.read_parquet(file_path)
                else:
                    # Generate sample Polymarket data
                    data[category] = self._generate_sample_polymarket_data(category)
                    
            self.polymarket_data = data
            return data
            
        except Exception as e:
            print(f"Error loading Polymarket data: {e}")
            return {
                'politics': self._generate_sample_polymarket_data('politics'),
                'finance': self._generate_sample_polymarket_data('finance'),
                'crypto': self._generate_sample_polymarket_data('crypto')
            }
    
    def _generate_sample_btc_data(self) -> pd.DataFrame:
        """Generate sample Bitcoin data for development"""
        start_date = datetime(2018, 1, 1)
        end_date = datetime(2025, 12, 31)
        dates = pd.date_range(start_date, end_date, freq='D')
        
        # Simulate Bitcoin price with trend and volatility
        np.random.seed(42)
        initial_price = 10000
        returns = np.random.normal(0.001, 0.04, len(dates))  # ~0.1% daily return, 4% volatility
        price_series = [initial_price]
        
        for ret in returns[1:]:
            price_series.append(price_series[-1] * (1 + ret))
        
        data = {
            'PriceUSD_coinmetrics': price_series,
            'Volume': np.random.lognormal(15, 1, len(dates)),  # Volume simulation
            'MarketCap': [p * 19.5e6 for p in price_series],  # Approx 19.5M BTC
            'MVRV': np.random.normal(1.5, 0.5, len(dates)),  # Market Value to Realized Value
            'NVT': np.random.normal(50, 20, len(dates)),  # Network Value to Transactions
            'Active_Addresses': np.random.normal(900000, 100000, len(dates))
        }
        
        df = pd.DataFrame(data, index=dates)
        df.index.name = 'Date'
        
        # Add technical indicators
        df['SMA_50'] = df['PriceUSD_coinmetrics'].rolling(50).mean()
        df['SMA_200'] = df['PriceUSD_coinmetrics'].rolling(200).mean()
        df['RSI'] = self._calculate_rsi(df['PriceUSD_coinmetrics'])
        
        return df
    
    def _generate_sample_polymarket_data(self, category: str) -> pd.DataFrame:
        """Generate sample Polymarket data for development"""
        start_date = datetime(2018, 1, 1)
        end_date = datetime(2025, 12, 31)
        dates = pd.date_range(start_date, end_date, freq='D')
        
        np.random.seed(42)
        
        if category == 'politics':
            data = {
                'election_prob': np.random.uniform(0.3, 0.7, len(dates)),
                'policy_sentiment': np.random.normal(0, 0.2, len(dates)),
                'volume': np.random.lognormal(10, 1, len(dates))
            }
        elif category == 'finance':
            data = {
                'fed_rate_cut_prob': np.random.uniform(0.2, 0.8, len(dates)),
                'recession_prob': np.random.uniform(0.1, 0.5, len(dates)),
                'inflation_expectation': np.random.normal(0.03, 0.01, len(dates))
            }
        else:  # crypto
            data = {
                'btc_100k_prob': np.random.uniform(0.1, 0.9, len(dates)),
                'crypto_adoption': np.random.normal(0.5, 0.2, len(dates)),
                'defi_sentiment': np.random.normal(0, 0.3, len(dates))
            }
        
        return pd.DataFrame(data, index=dates)
    
    def _calculate_rsi(self, prices: pd.Series, window: int = 14) -> pd.Series:
        """Calculate RSI indicator"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))


class PolymarketUtils:
    """Utilities for processing and analyzing Polymarket data"""
    
    @staticmethod
    def calculate_market_sentiment(polymarket_data: Dict) -> pd.Series:
        """
        Calculate aggregate market sentiment from Polymarket data
        
        Args:
            polymarket_data: Dictionary of Polymarket dataframes
            
        Returns:
            pd.Series: Aggregate sentiment score
        """
        sentiment_components = []
        
        # Politics sentiment
        if 'politics' in polymarket_data:
            pol_data = polymarket_data['politics']
            if 'policy_sentiment' in pol_data.columns:
                sentiment_components.append(pol_data['policy_sentiment'] * 0.3)
        
        # Finance sentiment
        if 'finance' in polymarket_data:
            fin_data = polymarket_data['finance']
            if 'recession_prob' in fin_data.columns:
                # Invert recession probability (high recession prob = negative sentiment)
                sentiment_components.append((1 - fin_data['recession_prob']) * 0.4)
        
        # Crypto sentiment
        if 'crypto' in polymarket_data:
            crypto_data = polymarket_data['crypto']
            if 'crypto_adoption' in crypto_data.columns:
                sentiment_components.append(crypto_data['crypto_adoption'] * 0.3)
        
        if sentiment_components:
            return pd.concat(sentiment_components, axis=1).mean(axis=1)
        else:
            # Return neutral sentiment if no data available
            return pd.Series(0, index=pol_data.index if 'pol_data' in locals() else pd.date_range('2018-01-01', '2025-12-31'))

    @staticmethod
    def detect_market_regime(btc_data: pd.DataFrame, polymarket_data: Dict) -> pd.Series:
        """
        Detect market regimes based on price action and prediction markets
        
        Returns:
            pd.Series: Market regime classification (Bull/Bear/Neutral)
        """
        # Price momentum
        price_momentum = btc_data['PriceUSD_coinmetrics'].pct_change(30)  # 30-day return
        
        # Moving average position
        ma_signal = (btc_data['PriceUSD_coinmetrics'] > btc_data['SMA_200']).astype(int)
        
        # Sentiment from Polymarket
        sentiment = PolymarketUtils.calculate_market_sentiment(polymarket_data)
        
        # Combine signals
        regime_score = (
            (price_momentum > 0.1).astype(int) * 0.4 +  # Strong positive momentum
            ma_signal * 0.3 +  # Above long-term MA
            (sentiment > 0.1).astype(int) * 0.3  # Positive sentiment
        )
        
        # Classify regimes
        regimes = pd.Series('Neutral', index=btc_data.index)
        regimes[regime_score >= 0.6] = 'Bull'
        regimes[regime_score <= 0.3] = 'Bear'
        
        return regimes


def validate_data_quality(btc_data: pd.DataFrame, polymarket_data: Dict) -> Dict:
    """
    Validate data quality and completeness
    
    Returns:
        Dict: Quality metrics and recommendations
    """
    results = {
        'btc_data_quality': {},
        'polymarket_data_quality': {},
        'recommendations': []
    }
    
    # Bitcoin data validation
    if btc_data is not None:
        results['btc_data_quality'] = {
            'total_days': len(btc_data),
            'missing_values': btc_data.isnull().sum().to_dict(),
            'date_range': f"{btc_data.index.min()} to {btc_data.index.max()}",
            'price_range': f"${btc_data['PriceUSD_coinmetrics'].min():.2f} - ${btc_data['PriceUSD_coinmetrics'].max():.2f}"
        }
        
        # Check for data gaps
        expected_days = (btc_data.index.max() - btc_data.index.min()).days + 1
        actual_days = len(btc_data)
        if actual_days < expected_days * 0.95:  # Allow 5% tolerance
            results['recommendations'].append("Bitcoin data has significant gaps - consider data interpolation")
    
    # Polymarket data validation
    for category, data in polymarket_data.items():
        results['polymarket_data_quality'][category] = {
            'total_records': len(data),
            'columns': list(data.columns),
            'missing_values': data.isnull().sum().to_dict()
        }
    
    return results


# Example usage and testing
if __name__ == "__main__":
    # Initialize data loader
    loader = DataLoader()
    
    # Load data
    print("Loading Bitcoin data...")
    btc_data = loader.load_bitcoin_data()
    print(f"Loaded {len(btc_data)} days of Bitcoin data")
    
    print("\nLoading Polymarket data...")
    polymarket_data = loader.load_polymarket_data()
    for category, data in polymarket_data.items():
        print(f"Loaded {len(data)} records for {category}")
    
    # Calculate sentiment
    print("\nCalculating market sentiment...")
    sentiment = PolymarketUtils.calculate_market_sentiment(polymarket_data)
    print(f"Average sentiment: {sentiment.mean():.3f}")
    
    # Detect regimes
    print("\nDetecting market regimes...")
    regimes = PolymarketUtils.detect_market_regime(btc_data, polymarket_data)
    regime_counts = regimes.value_counts()
    print(f"Regime distribution: {regime_counts.to_dict()}")
    
    # Validate data quality
    print("\nValidating data quality...")
    quality = validate_data_quality(btc_data, polymarket_data)
    print(f"Data quality summary: {quality}")