# Bitcoin Analytics Capstone Project

## 🎯 Mission: Optimizing Bitcoin Accumulation Strategies

This project develops data-driven, systematic Bitcoin accumulation strategies that improve upon traditional Dollar Cost Averaging (DCA) by integrating:

- **Polymarket prediction market signals** 
- **Bitcoin on-chain metrics**
- **Technical analysis indicators**
- **Economic sentiment data**

## 🏗️ Project Structure

```
bitcoin-analytics-capstone/
├── template/                    # Core framework
│   ├── prelude_template.py      # Data loading & utilities
│   ├── model_development_template.py  # Base model classes
│   └── backtest_template.py     # Backtesting engine
├── models/                      # Advanced model implementations
│   └── advanced_models.py       # Quantitative models
├── eda/                         # Exploratory data analysis
│   └── bitcoin_eda.py          # Comprehensive EDA
├── data/                        # Data storage
│   └── download_data.py         # Data generation utilities
├── output/                      # Visualizations & results
├── reports/                     # Performance reports
├── main_analysis.py            # Complete analysis pipeline
└── requirements.txt            # Dependencies
```

## 🚀 Quick Start

### 1. Setup Environment
```bash
# Install dependencies
pip install -r requirements.txt

# Create necessary directories
mkdir -p data output reports
```

### 2. Run Complete Analysis
```bash
python main_analysis.py
```

This executes the full pipeline:
- Data preparation and EDA
- Model development and testing
- Comprehensive backtesting  
- Performance analysis and reporting

### 3. Run Individual Components

**Data Preparation:**
```bash
python data/download_data.py
```

**Exploratory Data Analysis:**
```bash
python eda/bitcoin_eda.py
```

**Model Testing:**
```bash
python template/model_development_template.py
python models/advanced_models.py
```

**Backtesting:**
```bash
python template/backtest_template.py
```

## 📊 Models Implemented

### 1. **Basic Strategy** (`BitcoinAccumulationModel`)
- Moving average filters
- RSI-based signals
- Simple Polymarket integration

### 2. **Advanced Polymarket** (`AdvancedPolymarketBTCModel`)  
- Enhanced prediction market integration
- Political and economic event signals
- Contrarian sentiment analysis

### 3. **Quantitative Model** (`QuantitativeAccumulationModel`)
- Multi-factor signal generation
- Machine learning price prediction
- Risk-adjusted position sizing
- Advanced technical indicators

### 4. **Conservative Variant** (`ConservativeQuantModel`)
- Lower risk parameters
- Stable allocation patterns
- Suitable for institutional use

### 5. **Aggressive Variant** (`AggressiveQuantModel`)
- Higher risk/reward profile
- Opportunistic allocation
- Maximum alpha generation

## 📈 Key Performance Indicators

The framework evaluates strategies using:

1. **Win Rate**: Percentage of 1-year rolling windows that outperform DCA
2. **SPD (Sats Per Dollar)**: Efficiency metric for Bitcoin acquisition  
3. **Model Score**: Composite risk-adjusted performance metric

## 🔍 Data Sources

### Bitcoin Data (CoinMetrics)
- Daily OHLCV price data
- On-chain metrics: MVRV, NVT, Active Addresses
- Network statistics and derived indicators

### Polymarket Data
- **Politics**: Election probabilities, policy sentiment
- **Finance**: Fed rate expectations, recession probabilities  
- **Crypto**: Bitcoin price predictions, adoption metrics

## 🎛️ Customization

### Extend the Base Model
```python
from template.model_development_template import BitcoinAccumulationModel

class MyCustomModel(BitcoinAccumulationModel):
    def _calculate_buy_opportunity_score(self, features):
        # Implement your custom logic
        return custom_scores
```

### Add New Features
```python
def _generate_features(self):
    features_df = super()._generate_features()
    
    # Add your custom features
    features_df['my_indicator'] = calculate_my_indicator()
    
    return features_df
```

## 📋 Backtest Configuration

Default backtesting parameters:
- **Period**: 2018-01-01 to 2025-12-31
- **Method**: Rolling 1-year windows
- **Capital**: $100/day baseline allocation
- **Benchmark**: Standard DCA strategy

Modify in `BacktestEngine`:
```python
backtest_engine = BacktestEngine(
    start_date="2020-01-01",
    end_date="2024-12-31",
    initial_capital=36500,  # $100/day * 365
    rolling_window_days=365
)
```

## 📊 Output Files

### Visualizations (`output/`)
- `bitcoin_price_analysis.html` - Price patterns and trends
- `onchain_analysis.html` - On-chain metrics analysis
- `polymarket_analysis.html` - Prediction market signals
- `sentiment_vs_price_analysis.png` - Sentiment correlation
- `regime_analysis.png` - Market regime classification

### Reports (`reports/`)
- `{model_name}_performance_report.txt` - Individual model analysis
- `model_comparison.csv` - Comparative performance metrics
- `executive_summary.txt` - Key findings and recommendations

## 🏆 Expected Results

Top-performing strategies typically achieve:
- **Win Rate**: 55-75% (vs 50% for random)
- **SPD Improvement**: +50-200 sats per USD vs DCA
- **Model Score**: 0.6-0.8 (normalized composite metric)

## ⚠️ Risk Considerations

1. **Historical Performance**: Past results don't guarantee future performance
2. **Market Regimes**: Strategies may perform differently in various market conditions
3. **Transaction Costs**: Implementation should account for trading fees
4. **Regulatory Risk**: Cryptocurrency regulations may impact strategy viability

## 🔬 Research Extensions

Potential areas for further development:
- **Alternative Data**: Social sentiment, network activity, macro indicators
- **Machine Learning**: Deep learning, ensemble methods, reinforcement learning  
- **Risk Management**: Dynamic hedging, tail risk protection
- **Multi-Asset**: Portfolio optimization across cryptocurrencies

## 📚 Academic Context

This work builds on research in:
- Behavioral finance and market anomalies
- Prediction market efficiency
- Cryptocurrency market structure
- Quantitative portfolio management

Suitable for:
- **Academic Research**: Thesis projects, published papers
- **Industry Application**: Institutional Bitcoin strategies
- **Educational Use**: Quantitative finance coursework

## 🤝 Contributing

This is a capstone template designed for:
1. **Students**: Complete the model development sections
2. **Researchers**: Extend with novel features and techniques  
3. **Practitioners**: Adapt for production deployment

## 📄 License & Data

- **Code**: MIT License
- **Data**: Educational use only - check provider terms for production use
- **Models**: Academic and research purposes

## 📞 Support & Community

- **Trilemma Foundation**: [trilemma.foundation](https://trilemma.foundation)
- **Stacking Sats Platform**: [stackingsats.org](https://stackingsats.org)
- **GitHub Repository**: [bitcoin-analytics-capstone-template](https://github.com/TrilemmaFoundation/bitcoin-analytics-capstone-template)

---

**Ready to Stack Sats Intelligently?** 🚀

Run `python main_analysis.py` to begin your Bitcoin accumulation strategy optimization!