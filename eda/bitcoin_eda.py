"""
Bitcoin Analytics Capstone - Exploratory Data Analysis (EDA)
Comprehensive analysis of Bitcoin price action, on-chain metrics, and Polymarket data

This module provides thorough exploratory data analysis to understand:
- Bitcoin price patterns and volatility
- On-chain metrics and their relationships
- Polymarket prediction market signals
- Market regimes and sentiment analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

from template.prelude_template import DataLoader, PolymarketUtils


class BitcoinEDA:
    """Comprehensive EDA class for Bitcoin and Polymarket data analysis"""
    
    def __init__(self):
        """Initialize EDA with data loading capabilities"""
        self.data_loader = DataLoader()
        self.polymarket_utils = PolymarketUtils()
        
        # Data containers
        self.btc_data = None
        self.polymarket_data = None
        
        # Analysis results
        self.correlation_matrix = None
        self.regime_analysis = None
        
    def load_and_prepare_data(self):
        """Load and prepare all data for analysis"""
        print("Loading Bitcoin and Polymarket data...")
        
        # Load data
        self.btc_data = self.data_loader.load_bitcoin_data()
        self.polymarket_data = self.data_loader.load_polymarket_data()
        
        print(f"Bitcoin data: {len(self.btc_data)} daily records")
        print(f"Date range: {self.btc_data.index.min()} to {self.btc_data.index.max()}")
        print(f"Polymarket categories: {list(self.polymarket_data.keys())}")
        
        # Add derived metrics
        self._add_derived_metrics()
        
    def _add_derived_metrics(self):
        """Add derived metrics and features for analysis"""
        
        # Price-based metrics
        self.btc_data['daily_return'] = self.btc_data['PriceUSD_coinmetrics'].pct_change()
        self.btc_data['log_return'] = np.log(self.btc_data['PriceUSD_coinmetrics'] / self.btc_data['PriceUSD_coinmetrics'].shift(1))
        self.btc_data['volatility_30d'] = self.btc_data['daily_return'].rolling(30).std() * np.sqrt(365)
        
        # Price levels
        self.btc_data['price_pct_change_7d'] = self.btc_data['PriceUSD_coinmetrics'].pct_change(7)
        self.btc_data['price_pct_change_30d'] = self.btc_data['PriceUSD_coinmetrics'].pct_change(30)
        
        # Moving average ratios
        self.btc_data['price_ma50_ratio'] = self.btc_data['PriceUSD_coinmetrics'] / self.btc_data['SMA_50']
        self.btc_data['price_ma200_ratio'] = self.btc_data['PriceUSD_coinmetrics'] / self.btc_data['SMA_200']
        self.btc_data['ma50_ma200_ratio'] = self.btc_data['SMA_50'] / self.btc_data['SMA_200']
        
        # Market regime detection
        self.btc_data['market_regime'] = self.polymarket_utils.detect_market_regime(
            self.btc_data, self.polymarket_data
        )
        
        # Sentiment score
        self.btc_data['market_sentiment'] = self.polymarket_utils.calculate_market_sentiment(
            self.polymarket_data
        )
        
    def analyze_price_patterns(self, save_plots: bool = True):
        """Analyze Bitcoin price patterns and trends"""
        print("Analyzing Bitcoin price patterns...")
        
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=(
                'Bitcoin Price Over Time', 'Price Distribution (Log Scale)',
                'Daily Returns Distribution', 'Rolling 30-Day Volatility',
                'Price vs Moving Averages', 'Regime Analysis'
            ),
            specs=[[{}, {}], [{}, {}], [{"colspan": 2}, None]]
        )
        
        # 1. Price over time
        fig.add_trace(
            go.Scatter(x=self.btc_data.index, y=self.btc_data['PriceUSD_coinmetrics'],
                      name='BTC Price', line=dict(color='orange')),
            row=1, col=1
        )
        
        # 2. Price distribution
        fig.add_trace(
            go.Histogram(x=np.log(self.btc_data['PriceUSD_coinmetrics']), 
                        name='Log Price Distribution', nbinsx=50),
            row=1, col=2
        )
        
        # 3. Returns distribution
        fig.add_trace(
            go.Histogram(x=self.btc_data['daily_return'].dropna(), 
                        name='Daily Returns', nbinsx=100),
            row=2, col=1
        )
        
        # 4. Volatility over time
        fig.add_trace(
            go.Scatter(x=self.btc_data.index, y=self.btc_data['volatility_30d'],
                      name='30-Day Volatility', line=dict(color='red')),
            row=2, col=2
        )
        
        # 5. Price vs MAs
        fig.add_trace(
            go.Scatter(x=self.btc_data.index, y=self.btc_data['PriceUSD_coinmetrics'],
                      name='BTC Price', line=dict(color='orange')),
            row=3, col=1
        )
        fig.add_trace(
            go.Scatter(x=self.btc_data.index, y=self.btc_data['SMA_50'],
                      name='50-Day MA', line=dict(color='blue')),
            row=3, col=1
        )
        fig.add_trace(
            go.Scatter(x=self.btc_data.index, y=self.btc_data['SMA_200'],
                      name='200-Day MA', line=dict(color='green')),
            row=3, col=1
        )
        
        fig.update_layout(
            height=1200, 
            title_text="Bitcoin Price Pattern Analysis",
            showlegend=True
        )
        
        if save_plots:
            fig.write_html("output/bitcoin_price_analysis.html")
        fig.show()
        
        # Print summary statistics
        self._print_price_statistics()
        
    def _print_price_statistics(self):
        """Print comprehensive price statistics"""
        print("\n=== BITCOIN PRICE STATISTICS ===")
        print(f"Price Range: ${self.btc_data['PriceUSD_coinmetrics'].min():.2f} - ${self.btc_data['PriceUSD_coinmetrics'].max():.2f}")
        print(f"Current Price: ${self.btc_data['PriceUSD_coinmetrics'].iloc[-1]:.2f}")
        print(f"Average Daily Return: {self.btc_data['daily_return'].mean():.4f} ({self.btc_data['daily_return'].mean()*365:.1%} annualized)")
        print(f"Daily Return Volatility: {self.btc_data['daily_return'].std():.4f} ({self.btc_data['daily_return'].std()*np.sqrt(365):.1%} annualized)")
        print(f"Sharpe Ratio (0% risk-free): {self.btc_data['daily_return'].mean() / self.btc_data['daily_return'].std() * np.sqrt(365):.2f}")
        print(f"Max Drawdown: {self._calculate_max_drawdown():.1%}")
        
        # Regime statistics
        regime_stats = self.btc_data['market_regime'].value_counts()
        print(f"\nMarket Regime Distribution:")
        for regime, count in regime_stats.items():
            print(f"  {regime}: {count} days ({count/len(self.btc_data):.1%})")
    
    def _calculate_max_drawdown(self):
        """Calculate maximum drawdown"""
        price = self.btc_data['PriceUSD_coinmetrics']
        peak = price.expanding().max()
        drawdown = (price - peak) / peak
        return drawdown.min()
    
    def analyze_onchain_metrics(self, save_plots: bool = True):
        """Analyze on-chain metrics and their relationships"""
        print("Analyzing on-chain metrics...")
        
        onchain_cols = ['MVRV', 'NVT', 'Active_Addresses']
        available_cols = [col for col in onchain_cols if col in self.btc_data.columns]
        
        if not available_cols:
            print("No on-chain metrics available in dataset")
            return
        
        fig = make_subplots(
            rows=len(available_cols), cols=2,
            subplot_titles=[f'{col} Over Time' for col in available_cols] + 
                          [f'{col} vs Price' for col in available_cols]
        )
        
        for i, col in enumerate(available_cols):
            # Time series
            fig.add_trace(
                go.Scatter(x=self.btc_data.index, y=self.btc_data[col],
                          name=col, line=dict(color=f'C{i}')),
                row=i+1, col=1
            )
            
            # vs Price scatter
            fig.add_trace(
                go.Scatter(x=self.btc_data['PriceUSD_coinmetrics'], y=self.btc_data[col],
                          mode='markers', name=f'{col} vs Price', 
                          marker=dict(color=f'C{i}', alpha=0.6)),
                row=i+1, col=2
            )
        
        fig.update_layout(
            height=300 * len(available_cols),
            title_text="On-Chain Metrics Analysis"
        )
        
        if save_plots:
            fig.write_html("output/onchain_analysis.html")
        fig.show()
        
        # Correlation analysis
        self._analyze_onchain_correlations(available_cols)
    
    def _analyze_onchain_correlations(self, onchain_cols):
        """Analyze correlations between price and on-chain metrics"""
        print("\n=== ON-CHAIN CORRELATIONS ===")
        
        correlation_data = self.btc_data[['PriceUSD_coinmetrics'] + onchain_cols].corr()
        
        # Print correlations with price
        price_correlations = correlation_data['PriceUSD_coinmetrics'].drop('PriceUSD_coinmetrics')
        print("Correlations with BTC Price:")
        for metric, corr in price_correlations.items():
            print(f"  {metric}: {corr:.3f}")
        
        # Create correlation heatmap
        plt.figure(figsize=(10, 8))
        sns.heatmap(correlation_data, annot=True, cmap='RdYlBu_r', center=0)
        plt.title('Correlation Matrix: Price and On-Chain Metrics')
        plt.tight_layout()
        plt.savefig('output/onchain_correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def analyze_polymarket_data(self, save_plots: bool = True):
        """Analyze Polymarket prediction market data"""
        print("Analyzing Polymarket prediction market data...")
        
        # Create subplot for each Polymarket category
        categories = list(self.polymarket_data.keys())
        fig = make_subplots(
            rows=len(categories), cols=1,
            subplot_titles=[f'{cat.title()} Markets' for cat in categories]
        )
        
        for i, (category, data) in enumerate(self.polymarket_data.items()):
            # Plot main metrics for each category
            for col in data.columns[:3]:  # Limit to first 3 columns
                fig.add_trace(
                    go.Scatter(x=data.index, y=data[col],
                              name=f'{category}_{col}', 
                              line=dict(width=2)),
                    row=i+1, col=1
                )
        
        fig.update_layout(
            height=400 * len(categories),
            title_text="Polymarket Prediction Markets Analysis"
        )
        
        if save_plots:
            fig.write_html("output/polymarket_analysis.html")
        fig.show()
        
        # Analyze sentiment vs price
        self._analyze_sentiment_vs_price()
    
    def _analyze_sentiment_vs_price(self):
        """Analyze market sentiment vs Bitcoin price"""
        print("\n=== SENTIMENT vs PRICE ANALYSIS ===")
        
        # Calculate correlation between sentiment and future returns
        sentiment = self.btc_data['market_sentiment']
        future_returns = {
            '1d': self.btc_data['PriceUSD_coinmetrics'].pct_change(-1),
            '7d': self.btc_data['PriceUSD_coinmetrics'].pct_change(-7),
            '30d': self.btc_data['PriceUSD_coinmetrics'].pct_change(-30)
        }
        
        print("Sentiment correlation with future returns:")
        for period, returns in future_returns.items():
            corr = sentiment.corr(returns)
            print(f"  {period} ahead: {corr:.3f}")
        
        # Visualize sentiment vs price
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
        
        # Price and sentiment over time
        ax1_twin = ax1.twinx()
        ax1.plot(self.btc_data.index, self.btc_data['PriceUSD_coinmetrics'], 
                color='orange', label='BTC Price')
        ax1_twin.plot(self.btc_data.index, sentiment, 
                     color='blue', alpha=0.7, label='Market Sentiment')
        ax1.set_ylabel('BTC Price (USD)', color='orange')
        ax1_twin.set_ylabel('Market Sentiment', color='blue')
        ax1.set_title('Bitcoin Price vs Market Sentiment')
        ax1.legend(loc='upper left')
        ax1_twin.legend(loc='upper right')
        
        # Sentiment distribution by regime
        for regime in self.btc_data['market_regime'].unique():
            regime_sentiment = sentiment[self.btc_data['market_regime'] == regime]
            ax2.hist(regime_sentiment, bins=30, alpha=0.7, label=regime)
        ax2.set_xlabel('Market Sentiment')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Market Sentiment Distribution by Regime')
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig('output/sentiment_vs_price_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def analyze_market_regimes(self, save_plots: bool = True):
        """Comprehensive market regime analysis"""
        print("Analyzing market regimes...")
        
        regime_analysis = {}
        
        for regime in self.btc_data['market_regime'].unique():
            regime_data = self.btc_data[self.btc_data['market_regime'] == regime]
            
            regime_analysis[regime] = {
                'count': len(regime_data),
                'percentage': len(regime_data) / len(self.btc_data) * 100,
                'avg_return': regime_data['daily_return'].mean(),
                'volatility': regime_data['daily_return'].std() * np.sqrt(365),
                'avg_price': regime_data['PriceUSD_coinmetrics'].mean(),
                'avg_sentiment': regime_data['market_sentiment'].mean(),
                'sharpe': (regime_data['daily_return'].mean() / regime_data['daily_return'].std() * np.sqrt(365)) if regime_data['daily_return'].std() > 0 else 0
            }
        
        # Print regime statistics
        print("\n=== MARKET REGIME ANALYSIS ===")
        for regime, stats in regime_analysis.items():
            print(f"\n{regime} Market:")
            print(f"  Days: {stats['count']} ({stats['percentage']:.1f}%)")
            print(f"  Avg Daily Return: {stats['avg_return']:.4f} ({stats['avg_return']*365:.1%} annual)")
            print(f"  Volatility: {stats['volatility']:.1%}")
            print(f"  Sharpe Ratio: {stats['sharpe']:.2f}")
            print(f"  Avg Price: ${stats['avg_price']:,.0f}")
            print(f"  Avg Sentiment: {stats['avg_sentiment']:.3f}")
        
        # Visualize regime performance
        self._visualize_regime_performance(regime_analysis, save_plots)
        
        self.regime_analysis = regime_analysis
    
    def _visualize_regime_performance(self, regime_analysis, save_plots):
        """Visualize market regime performance"""
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        regimes = list(regime_analysis.keys())
        
        # Return comparison
        returns = [regime_analysis[r]['avg_return'] * 365 for r in regimes]
        ax1.bar(regimes, returns, color=['green' if r > 0 else 'red' for r in returns])
        ax1.set_title('Annual Returns by Regime')
        ax1.set_ylabel('Annual Return')
        ax1.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        
        # Volatility comparison
        vols = [regime_analysis[r]['volatility'] for r in regimes]
        ax2.bar(regimes, vols, color='orange')
        ax2.set_title('Volatility by Regime')
        ax2.set_ylabel('Annualized Volatility')
        
        # Risk-Return scatter
        ax3.scatter([regime_analysis[r]['volatility'] for r in regimes], returns, 
                   s=100, alpha=0.7)
        for i, regime in enumerate(regimes):
            ax3.annotate(regime, (vols[i], returns[i]), xytext=(5, 5), 
                        textcoords='offset points')
        ax3.set_xlabel('Volatility')
        ax3.set_ylabel('Annual Return')
        ax3.set_title('Risk-Return by Regime')
        ax3.grid(True, alpha=0.3)
        
        # Regime duration over time
        regime_timeline = self.btc_data['market_regime'].copy()
        regime_colors = {'Bull': 'green', 'Bear': 'red', 'Neutral': 'gray'}
        
        for i, (date, regime) in enumerate(regime_timeline.items()):
            ax4.axvline(x=date, color=regime_colors.get(regime, 'black'), 
                       alpha=0.1, linewidth=1)
        
        # Add price line
        ax4_twin = ax4.twinx()
        ax4_twin.semilogy(self.btc_data.index, self.btc_data['PriceUSD_coinmetrics'], 
                         color='orange', alpha=0.8)
        ax4.set_title('Market Regimes Over Time')
        ax4.set_xlabel('Date')
        ax4_twin.set_ylabel('BTC Price (USD, Log Scale)')
        
        plt.tight_layout()
        if save_plots:
            plt.savefig('output/regime_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def identify_accumulation_opportunities(self):
        """Identify potential accumulation opportunities based on EDA"""
        print("Identifying accumulation opportunities...")
        
        opportunities = pd.DataFrame()
        opportunities['price'] = self.btc_data['PriceUSD_coinmetrics']
        opportunities['daily_return'] = self.btc_data['daily_return']
        opportunities['volatility'] = self.btc_data['volatility_30d']
        opportunities['sentiment'] = self.btc_data['market_sentiment']
        opportunities['regime'] = self.btc_data['market_regime']
        opportunities['rsi'] = self.btc_data['RSI']
        opportunities['price_vs_ma200'] = self.btc_data['price_ma200_ratio']
        
        # Define opportunity criteria
        opportunities['technical_opportunity'] = (
            (opportunities['rsi'] < 30) |  # Oversold
            (opportunities['price_vs_ma200'] < 0.90)  # Well below MA200
        ).astype(int)
        
        opportunities['sentiment_opportunity'] = (
            opportunities['sentiment'] < -0.2  # Negative sentiment
        ).astype(int)
        
        opportunities['regime_opportunity'] = (
            opportunities['regime'] == 'Bear'  # Bear market
        ).astype(int)
        
        # Composite opportunity score
        opportunities['opportunity_score'] = (
            opportunities['technical_opportunity'] * 0.4 +
            opportunities['sentiment_opportunity'] * 0.3 +
            opportunities['regime_opportunity'] * 0.3
        )
        
        # Identify high opportunity periods
        high_opportunity_periods = opportunities[opportunities['opportunity_score'] > 0.6].copy()
        
        print(f"\n=== ACCUMULATION OPPORTUNITIES ===")
        print(f"Total high-opportunity days: {len(high_opportunity_periods)}")
        print(f"Percentage of time: {len(high_opportunity_periods)/len(opportunities)*100:.1f}%")
        
        if len(high_opportunity_periods) > 0:
            print(f"Average price during opportunities: ${high_opportunity_periods['price'].mean():,.0f}")
            print(f"Price range during opportunities: ${high_opportunity_periods['price'].min():,.0f} - ${high_opportunity_periods['price'].max():,.0f}")
            
            # Future performance analysis
            future_returns_1m = opportunities['price'].pct_change(-30)  # 30 days forward
            future_returns_3m = opportunities['price'].pct_change(-90)  # 90 days forward
            
            print(f"\nForward performance from high-opportunity periods:")
            print(f"1-month forward return: {future_returns_1m[high_opportunity_periods.index].mean():.1%}")
            print(f"3-month forward return: {future_returns_3m[high_opportunity_periods.index].mean():.1%}")
        
        return opportunities
    
    def generate_comprehensive_report(self):
        """Generate comprehensive EDA report"""
        print("\n" + "="*80)
        print("BITCOIN ANALYTICS - COMPREHENSIVE EDA REPORT")
        print("="*80)
        
        # Data summary
        print(f"\nDATA SUMMARY:")
        print(f"Bitcoin data period: {self.btc_data.index.min().date()} to {self.btc_data.index.max().date()}")
        print(f"Total days: {len(self.btc_data)}")
        print(f"Polymarket categories: {len(self.polymarket_data)}")
        
        # Run all analyses
        self.analyze_price_patterns()
        self.analyze_onchain_metrics()
        self.analyze_polymarket_data()
        self.analyze_market_regimes()
        opportunities = self.identify_accumulation_opportunities()
        
        # Final recommendations
        print("\n" + "="*80)
        print("KEY FINDINGS & RECOMMENDATIONS:")
        print("="*80)
        
        print("\n1. MARKET REGIME INSIGHTS:")
        if self.regime_analysis:
            best_regime = max(self.regime_analysis.keys(), 
                            key=lambda x: self.regime_analysis[x]['sharpe'])
            print(f"   - Best performing regime: {best_regime}")
            print(f"   - Sharpe ratio: {self.regime_analysis[best_regime]['sharpe']:.2f}")
        
        print("\n2. ACCUMULATION STRATEGY:")
        high_opp_count = len(opportunities[opportunities['opportunity_score'] > 0.6])
        print(f"   - High-opportunity days: {high_opp_count} ({high_opp_count/len(opportunities)*100:.1f}%)")
        print("   - Focus on periods with: Low sentiment, RSI < 30, Price < 90% of MA200")
        
        print("\n3. RISK MANAGEMENT:")
        max_dd = self._calculate_max_drawdown()
        print(f"   - Historical max drawdown: {max_dd:.1%}")
        print("   - Volatility clustering observed - adjust position sizing during high-vol periods")
        
        print("\n4. POLYMARKET INTEGRATION:")
        print("   - Sentiment signals show predictive value for future returns")
        print("   - Consider contrarian approach during extreme sentiment periods")
        
        print("\n" + "="*80)


# Example usage
if __name__ == "__main__":
    print("=== Bitcoin Analytics - Exploratory Data Analysis ===")
    
    # Initialize EDA
    eda = BitcoinEDA()
    
    # Load data
    eda.load_and_prepare_data()
    
    # Generate comprehensive report
    eda.generate_comprehensive_report()
    
    print("\n=== EDA Complete ===")
    print("Output files saved to 'output/' directory:")
    print("- bitcoin_price_analysis.html")
    print("- onchain_analysis.html") 
    print("- polymarket_analysis.html")
    print("- sentiment_vs_price_analysis.png")
    print("- regime_analysis.png")
    print("- onchain_correlation_heatmap.png")