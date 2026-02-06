"""
Bitcoin Analytics Capstone - Data Download Utility
Automated data acquisition for Bitcoin and Polymarket datasets
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import requests
from typing import Optional
import warnings
warnings.filterwarnings('ignore')


class DataDownloader:
    """Automated data downloading and preparation utility"""
    
    def __init__(self, data_dir: str = "data/"):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        
    def download_sample_data(self):
        """
        Download or generate sample data for the capstone project
        This creates the necessary data files for development and testing
        """
        print("Preparing Bitcoin Analytics sample data...")
        
        # Generate comprehensive Bitcoin sample data
        self._generate_bitcoin_data()
        
        # Generate Polymarket sample data
        self._generate_polymarket_data()
        
        print("Sample data generation complete!")
        print(f"Data saved to: {os.path.abspath(self.data_dir)}")
        
    def _generate_bitcoin_data(self):
        """Generate comprehensive Bitcoin sample data"""
        print("Generating Bitcoin price and on-chain data...")
        
        # Date range
        start_date = datetime(2018, 1, 1)
        end_date = datetime(2025, 12, 31)
        dates = pd.date_range(start_date, end_date, freq='D')
        
        np.random.seed(42)  # For reproducible results
        
        # Simulate realistic Bitcoin price evolution
        initial_price = 10000
        n_days = len(dates)
        
        # Create price with trend and cycles
        base_trend = np.linspace(0, 2.5, n_days)  # Overall upward trend
        seasonal_cycle = 0.3 * np.sin(2 * np.pi * np.arange(n_days) / 365.25)  # Annual cycle
        halvening_boosts = self._add_halvening_effects(dates)
        
        # Random walk with volatility clustering
        volatility = 0.04 * (1 + 0.5 * np.sin(2 * np.pi * np.arange(n_days) / 365.25))  # Variable volatility
        innovations = np.random.normal(0, volatility, n_days)
        
        # GARCH-like volatility clustering
        for i in range(1, len(innovations)):
            if abs(innovations[i-1]) > 0.05:  # High volatility day
                innovations[i] *= 1.5  # Increase next day volatility
        
        log_price = np.log(initial_price) + base_trend + seasonal_cycle + halvening_boosts
        for i in range(1, len(log_price)):
            log_price[i] += innovations[i]
        
        prices = np.exp(log_price)
        
        # Generate correlated on-chain metrics
        volume = self._generate_volume(prices, dates)
        market_cap = prices * 19.5e6  # Approximate circulating supply
        mvrv = self._generate_mvrv(prices, dates)
        nvt = self._generate_nvt(prices, volume)
        active_addresses = self._generate_active_addresses(prices, dates)
        
        # Technical indicators
        sma_50 = pd.Series(prices).rolling(50, min_periods=1).mean()
        sma_200 = pd.Series(prices).rolling(200, min_periods=1).mean()
        rsi = self._calculate_rsi(pd.Series(prices))
        
        # Create DataFrame
        btc_data = pd.DataFrame({
            'PriceUSD': prices,
            'PriceUSD_coinmetrics': prices,  # Source of truth column
            'Volume': volume,
            'MarketCap': market_cap,
            'MVRV': mvrv,
            'NVT': nvt,
            'Active_Addresses': active_addresses,
            'SMA_50': sma_50,
            'SMA_200': sma_200,
            'RSI': rsi
        }, index=dates)
        
        # Save data
        btc_data.to_csv(os.path.join(self.data_dir, 'coinmetrics_btc.csv'))
        print(f"Generated Bitcoin data: {len(btc_data)} days")
        print(f"Price range: ${btc_data['PriceUSD'].min():.0f} - ${btc_data['PriceUSD'].max():.0f}")
        
    def _add_halvening_effects(self, dates):
        """Add Bitcoin halvening effects to price"""
        halvening_dates = [
            datetime(2020, 5, 11),
            datetime(2024, 4, 19)
        ]
        
        effects = np.zeros(len(dates))
        
        for halvening_date in halvening_dates:
            if halvening_date >= dates[0] and halvening_date <= dates[-1]:
                halvening_idx = (dates <= halvening_date).sum()
                
                # Pre-halvening buildup (6 months before)
                pre_period = slice(max(0, halvening_idx - 180), halvening_idx)
                effects[pre_period] += np.linspace(0, 0.3, len(range(*pre_period.indices(len(effects)))))
                
                # Post-halvening surge (12 months after)
                post_period = slice(halvening_idx, min(len(dates), halvening_idx + 365))
                effects[post_period] += 0.5 * np.exp(-np.arange(len(range(*post_period.indices(len(effects))))) / 200)
        
        return effects
        
    def _generate_volume(self, prices, dates):
        """Generate realistic volume data"""
        base_volume = 1e10  # Base volume in USD
        
        # Volume increases with price and volatility
        price_factor = (prices / prices[0]) ** 0.3
        volatility = np.abs(np.diff(np.log(prices), prepend=np.log(prices[0])))
        vol_factor = 1 + 2 * volatility
        
        # Add random noise
        noise = np.random.lognormal(0, 0.5, len(dates))
        
        volume = base_volume * price_factor * vol_factor * noise
        return volume
        
    def _generate_mvrv(self, prices, dates):
        """Generate Market Value to Realized Value ratio"""
        # MVRV tends to be mean-reverting around 1.5
        base_mvrv = 1.5
        
        # Correlate with price momentum
        price_momentum = np.diff(np.log(prices), prepend=np.log(prices[0]))
        momentum_effect = np.cumsum(price_momentum * 0.5)
        
        # Mean reversion
        mvrv = base_mvrv + momentum_effect
        for i in range(1, len(mvrv)):
            mvrv[i] += -0.01 * (mvrv[i-1] - base_mvrv)  # Mean reversion
            
        # Add noise
        mvrv += np.random.normal(0, 0.2, len(mvrv))
        
        return np.maximum(mvrv, 0.5)  # Ensure positive
        
    def _generate_nvt(self, prices, volume):
        """Generate Network Value to Transactions ratio"""
        market_cap = prices * 19.5e6
        transaction_volume = volume * 0.1  # Assume 10% of trading volume is on-chain
        
        nvt = market_cap / transaction_volume
        
        # Add realistic bounds and noise
        nvt = np.clip(nvt, 10, 200)
        nvt += np.random.normal(0, 5, len(nvt))
        
        return np.maximum(nvt, 5)
        
    def _generate_active_addresses(self, prices, dates):
        """Generate active addresses data"""
        base_addresses = 500000
        
        # Growth trend with price
        growth_trend = (prices / prices[0]) ** 0.2
        
        # Seasonal variation
        seasonal = 1 + 0.1 * np.sin(2 * np.pi * np.arange(len(dates)) / 365.25)
        
        # Random walk
        random_walk = np.cumsum(np.random.normal(0, 0.01, len(dates)))
        
        addresses = base_addresses * growth_trend * seasonal * np.exp(random_walk)
        return np.maximum(addresses, 100000)  # Minimum threshold
        
    def _calculate_rsi(self, prices, window=14):
        """Calculate RSI indicator"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi.fillna(50)  # Neutral RSI for initial values
        
    def _generate_polymarket_data(self):
        """Generate realistic Polymarket prediction market data"""
        print("Generating Polymarket prediction market data...")
        
        start_date = datetime(2018, 1, 1)
        end_date = datetime(2025, 12, 31)
        dates = pd.date_range(start_date, end_date, freq='D')
        
        np.random.seed(42)
        
        # Politics category
        politics_data = self._generate_politics_markets(dates)
        politics_df = pd.DataFrame(politics_data, index=dates)
        politics_df.to_parquet(os.path.join(self.data_dir, 'polymarket_politics.parquet'))
        
        # Finance category
        finance_data = self._generate_finance_markets(dates)
        finance_df = pd.DataFrame(finance_data, index=dates)
        finance_df.to_parquet(os.path.join(self.data_dir, 'polymarket_finance.parquet'))
        
        # Crypto category
        crypto_data = self._generate_crypto_markets(dates)
        crypto_df = pd.DataFrame(crypto_data, index=dates)
        crypto_df.to_parquet(os.path.join(self.data_dir, 'polymarket_crypto.parquet'))
        
        print(f"Generated Polymarket data for {len(dates)} days")
        
    def _generate_politics_markets(self, dates):
        """Generate political prediction markets"""
        n_days = len(dates)
        
        # Election probability - varies with election cycles
        base_prob = 0.5
        election_years = [2020, 2024]
        election_effect = np.zeros(n_days)
        
        for year in election_years:
            election_date = datetime(year, 11, 1)
            if election_date >= dates[0] and election_date <= dates[-1]:
                # Increased volatility around election
                election_idx = (dates <= election_date).sum()
                for i in range(max(0, election_idx-365), min(n_days, election_idx+30)):
                    distance_to_election = abs(i - election_idx)
                    election_effect[i] = 0.3 * np.exp(-distance_to_election / 100)
        
        election_prob = base_prob + election_effect + np.random.normal(0, 0.1, n_days)
        election_prob = np.clip(election_prob, 0.1, 0.9)
        
        # Policy sentiment - correlated with market cycles
        policy_sentiment = np.cumsum(np.random.normal(0, 0.02, n_days))
        policy_sentiment = np.clip(policy_sentiment, -0.5, 0.5)
        
        # Trading volume
        volume = np.random.lognormal(12, 1, n_days)
        
        return {
            'election_prob': election_prob,
            'policy_sentiment': policy_sentiment,
            'volume': volume
        }
        
    def _generate_finance_markets(self, dates):
        """Generate financial prediction markets"""
        n_days = len(dates)
        
        # Fed rate cut probability - cyclical with economic conditions
        base_rate_cut_prob = 0.3
        
        # Economic cycles (simplified)
        economic_cycle = 0.2 * np.sin(2 * np.pi * np.arange(n_days) / (365.25 * 7))  # 7-year cycle
        rate_cut_prob = base_rate_cut_prob + economic_cycle + np.random.normal(0, 0.1, n_days)
        rate_cut_prob = np.clip(rate_cut_prob, 0.05, 0.85)
        
        # Recession probability - anti-correlated with market performance
        recession_base = 0.2
        recession_cycle = 0.15 * np.sin(2 * np.pi * np.arange(n_days) / (365.25 * 10))  # 10-year cycle
        recession_prob = recession_base + recession_cycle + np.random.normal(0, 0.05, n_days)
        recession_prob = np.clip(recession_prob, 0.05, 0.6)
        
        # Inflation expectation
        inflation_base = 0.025  # 2.5% base
        inflation_trend = 0.01 * np.sin(2 * np.pi * np.arange(n_days) / (365.25 * 5))
        inflation_expectation = inflation_base + inflation_trend + np.random.normal(0, 0.005, n_days)
        inflation_expectation = np.clip(inflation_expectation, 0.005, 0.08)
        
        return {
            'fed_rate_cut_prob': rate_cut_prob,
            'recession_prob': recession_prob,
            'inflation_expectation': inflation_expectation
        }
        
    def _generate_crypto_markets(self, dates):
        """Generate crypto prediction markets"""
        n_days = len(dates)
        
        # BTC $100k probability - trend following with price
        btc_100k_base = 0.3
        trend = np.linspace(0, 0.5, n_days)  # Increasing over time
        btc_100k_prob = btc_100k_base + trend + np.random.normal(0, 0.15, n_days)
        btc_100k_prob = np.clip(btc_100k_prob, 0.05, 0.95)
        
        # Crypto adoption sentiment
        adoption_base = 0.5
        adoption_trend = np.cumsum(np.random.normal(0.0001, 0.02, n_days))  # Slow positive trend
        crypto_adoption = adoption_base + adoption_trend
        crypto_adoption = np.clip(crypto_adoption, 0, 1)
        
        # DeFi sentiment - more volatile
        defi_sentiment = np.cumsum(np.random.normal(0, 0.03, n_days))
        defi_sentiment = np.clip(defi_sentiment, -0.5, 0.5)
        
        return {
            'btc_100k_prob': btc_100k_prob,
            'crypto_adoption': crypto_adoption,
            'defi_sentiment': defi_sentiment
        }


# Standalone data download script
def main():
    """Main function for standalone execution"""
    print("=== Bitcoin Analytics Capstone - Data Download ===")
    
    downloader = DataDownloader()
    downloader.download_sample_data()
    
    print("\n=== Data Download Complete ===")
    print("Files created:")
    print("- data/coinmetrics_btc.csv")
    print("- data/polymarket_politics.parquet")
    print("- data/polymarket_finance.parquet")
    print("- data/polymarket_crypto.parquet")
    print("\nYou can now run the analysis and model development scripts!")


if __name__ == "__main__":
    main()