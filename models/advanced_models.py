"""
Bitcoin Analytics Capstone - Advanced Model Implementation
Production-ready Bitcoin accumulation strategy with sophisticated Polymarket integration

This model implements advanced quantitative techniques including:
- Multi-factor signal generation
- Dynamic position sizing
- Risk-adjusted allocation
- Machine learning-enhanced predictions
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
import warnings
warnings.filterwarnings('ignore')

from template.prelude_template import DataLoader, PolymarketUtils
from template.model_development_template import BitcoinAccumulationModel


class QuantitativeAccumulationModel(BitcoinAccumulationModel):
    """
    Advanced quantitative Bitcoin accumulation model
    
    Features:
    - Multi-factor signal generation
    - Machine learning price prediction
    - Dynamic volatility adjustment
    - Risk-adjusted position sizing
    - Advanced Polymarket integration
    """
    
    def __init__(self):
        super().__init__(
            model_name="QuantitativeAccumulation",
            base_daily_allocation=100.0,
            lookback_window=60
        )
        
        # Advanced model parameters
        self.model_params.update({
            # Signal weights
            'technical_weight': 0.25,
            'onchain_weight': 0.25,
            'sentiment_weight': 0.25,
            'ml_prediction_weight': 0.25,
            
            # Risk management
            'max_allocation_multiplier': 3.0,  # Maximum 3x base allocation
            'min_allocation_multiplier': 0.2,  # Minimum 20% of base allocation
            'volatility_target': 0.6,         # Target 60% annual volatility
            
            # Machine learning
            'ml_lookback_days': 90,
            'ml_prediction_horizon': 7,       # Predict 7-day forward returns
            'ml_retrain_frequency': 30,       # Retrain every 30 days
            
            # Signal thresholds
            'strong_buy_threshold': 0.7,
            'buy_threshold': 0.6,
            'neutral_threshold': 0.4,
            'sell_threshold': 0.3
        })
        
        # ML components
        self.ml_model = None
        self.scaler = StandardScaler()
        self.ml_features = None
        self.last_ml_train_date = None
        
    def _generate_features(self) -> pd.DataFrame:
        """Generate comprehensive feature set for the quantitative model"""
        features_df = super()._generate_features()
        
        # Additional quantitative features
        price = self.btc_data['PriceUSD_coinmetrics']
        
        # === ADVANCED TECHNICAL INDICATORS ===
        
        # Bollinger Bands
        bb_window = 20
        bb_std = 2
        bb_ma = price.rolling(bb_window).mean()
        bb_std_dev = price.rolling(bb_window).std()
        features_df['bb_upper'] = bb_ma + (bb_std * bb_std_dev)
        features_df['bb_lower'] = bb_ma - (bb_std * bb_std_dev)
        features_df['bb_position'] = (price - bb_lower) / (bb_upper - bb_lower)
        features_df['bb_squeeze'] = bb_std_dev / bb_ma  # Volatility squeeze indicator
        
        # MACD
        ema_12 = price.ewm(span=12).mean()
        ema_26 = price.ewm(span=26).mean()
        features_df['macd'] = ema_12 - ema_26
        features_df['macd_signal'] = features_df['macd'].ewm(span=9).mean()
        features_df['macd_histogram'] = features_df['macd'] - features_df['macd_signal']
        
        # Stochastic Oscillator
        low_14 = price.rolling(14).min()
        high_14 = price.rolling(14).max()
        features_df['stoch_k'] = 100 * (price - low_14) / (high_14 - low_14)
        features_df['stoch_d'] = features_df['stoch_k'].rolling(3).mean()
        
        # Williams %R
        features_df['williams_r'] = -100 * (high_14 - price) / (high_14 - low_14)
        
        # === MOMENTUM AND TREND FEATURES ===
        
        # Multiple timeframe momentum
        for period in [3, 7, 14, 21, 30, 60, 90]:
            features_df[f'momentum_{period}d'] = price.pct_change(period)
            features_df[f'volatility_{period}d'] = price.pct_change().rolling(period).std() * np.sqrt(365)
        
        # Trend strength
        features_df['trend_strength'] = (features_df['ma_short'] - features_df['ma_long']) / features_df['ma_long']
        
        # Price relative to quantiles
        for window in [30, 90, 365]:
            rolling_quantiles = price.rolling(window).quantile([0.1, 0.25, 0.75, 0.9])
            features_df[f'price_vs_q10_{window}d'] = price / rolling_quantiles.unstack().iloc[:, 0]
            features_df[f'price_vs_q25_{window}d'] = price / rolling_quantiles.unstack().iloc[:, 1]
            features_df[f'price_vs_q75_{window}d'] = price / rolling_quantiles.unstack().iloc[:, 2]
            features_df[f'price_vs_q90_{window}d'] = price / rolling_quantiles.unstack().iloc[:, 3]
        
        # === ON-CHAIN ADVANCED FEATURES ===
        
        if 'MVRV' in self.btc_data.columns:
            # MVRV bands and momentum
            mvrv = features_df['mvrv']
            features_df['mvrv_ma'] = mvrv.rolling(30).mean()
            features_df['mvrv_momentum'] = mvrv.pct_change(7)
            features_df['mvrv_acceleration'] = features_df['mvrv_momentum'].diff()
            
            # MVRV percentile ranks
            for window in [90, 365, 730]:
                features_df[f'mvrv_rank_{window}d'] = mvrv.rolling(window).rank(pct=True)
        
        if 'NVT' in self.btc_data.columns:
            # NVT analysis
            nvt = features_df['nvt']
            features_df['nvt_trend'] = nvt.rolling(14).mean() / nvt.rolling(60).mean()
            features_df['nvt_momentum'] = nvt.pct_change(14)
            
        # === POLYMARKET ADVANCED FEATURES ===
        
        # Sentiment momentum and acceleration
        sentiment = features_df['market_sentiment']
        features_df['sentiment_momentum'] = sentiment.diff(7)
        features_df['sentiment_acceleration'] = features_df['sentiment_momentum'].diff()
        features_df['sentiment_volatility'] = sentiment.rolling(30).std()
        
        # Regime transition probabilities
        regime_numeric = features_df['regime_bull'].astype(int)
        features_df['regime_momentum'] = regime_numeric.rolling(7).mean()  # % bull days in last week
        features_df['regime_stability'] = 1 - regime_numeric.rolling(30).std()  # Regime stability
        
        # === MARKET STRUCTURE FEATURES ===
        
        # Volatility regimes
        vol = features_df['volatility']
        vol_percentile = vol.rolling(365).rank(pct=True)
        features_df['vol_regime'] = pd.cut(vol_percentile, bins=[0, 0.33, 0.66, 1.0], 
                                          labels=['Low', 'Medium', 'High'])
        features_df['vol_regime_low'] = (features_df['vol_regime'] == 'Low').astype(int)
        features_df['vol_regime_high'] = (features_df['vol_regime'] == 'High').astype(int)
        
        # Market efficiency proxy (price vs fair value)
        features_df['efficiency_proxy'] = np.abs(features_df['price_vs_ma_long'] - 1)
        
        return features_df.fillna(method='ffill').fillna(0)
    
    def _train_ml_model(self, features_for_ml: pd.DataFrame, end_date: pd.Timestamp):
        """Train machine learning model for return prediction"""
        
        # Prepare ML features (exclude non-predictive columns)
        exclude_cols = ['market_regime', 'vol_regime', 'date']
        ml_feature_cols = [col for col in features_for_ml.columns 
                          if col not in exclude_cols and not col.startswith('regime_')]
        
        X = features_for_ml[ml_feature_cols].copy()
        
        # Target: Forward returns
        y = self.btc_data['PriceUSD_coinmetrics'].pct_change(-self.model_params['ml_prediction_horizon'])
        
        # Use only complete data
        mask = ~(X.isnull().any(axis=1) | y.isnull())
        X_clean = X[mask]
        y_clean = y[mask]
        
        # Time series split for training
        tscv = TimeSeriesSplit(n_splits=5)
        
        # Scale features
        X_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_clean),
            index=X_clean.index,
            columns=X_clean.columns
        )
        
        # Train Random Forest
        self.ml_model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=20,
            min_samples_leaf=10,
            random_state=42,
            n_jobs=-1
        )
        
        self.ml_model.fit(X_scaled, y_clean)
        self.ml_features = ml_feature_cols
        self.last_ml_train_date = end_date
        
        print(f"ML model trained with {len(X_clean)} samples")
        
    def _get_ml_prediction(self, current_features: pd.Series) -> float:
        """Get ML prediction for current market conditions"""
        if self.ml_model is None or self.ml_features is None:
            return 0.0  # Neutral prediction if model not trained
        
        try:
            # Prepare features
            X = current_features[self.ml_features].values.reshape(1, -1)
            X_scaled = self.scaler.transform(X)
            
            # Get prediction
            prediction = self.ml_model.predict(X_scaled)[0]
            
            # Convert to signal (normalize prediction)
            # Positive prediction = bullish = high buy opportunity
            ml_signal = np.tanh(prediction * 10)  # Scale and bound between -1 and 1
            
            return ml_signal
            
        except Exception as e:
            print(f"ML prediction error: {e}")
            return 0.0
    
    def _calculate_buy_opportunity_score(self, features: pd.DataFrame) -> pd.Series:
        """Advanced buy opportunity calculation with ML integration"""
        
        opportunity_scores = pd.Series(0.0, index=features.index)
        
        for i, (date, row) in enumerate(features.iterrows()):
            
            # === TECHNICAL SIGNALS ===
            technical_score = 0.0
            
            # RSI oversold levels
            if 'rsi' in row and not np.isnan(row['rsi']):
                if row['rsi'] < 20:
                    technical_score += 0.4  # Extremely oversold
                elif row['rsi'] < 30:
                    technical_score += 0.3  # Oversold
                elif row['rsi'] < 40:
                    technical_score += 0.1  # Mildly oversold
            
            # Bollinger Bands
            if 'bb_position' in row and not np.isnan(row['bb_position']):
                if row['bb_position'] < 0.2:  # Near lower band
                    technical_score += 0.3
                elif row['bb_position'] < 0.3:
                    technical_score += 0.2
            
            # MACD divergence
            if 'macd_histogram' in row and not np.isnan(row['macd_histogram']):
                if row['macd_histogram'] > 0:  # MACD turning positive
                    technical_score += 0.2
            
            # Williams %R
            if 'williams_r' in row and not np.isnan(row['williams_r']):
                if row['williams_r'] < -80:  # Oversold
                    technical_score += 0.2
            
            # Moving average position
            if 'price_vs_ma_long' in row and not np.isnan(row['price_vs_ma_long']):
                if row['price_vs_ma_long'] < 0.85:  # Significantly below MA200
                    technical_score += 0.4
                elif row['price_vs_ma_long'] < 0.95:  # Below MA200
                    technical_score += 0.2
            
            technical_score = min(technical_score, 1.0)
            
            # === ON-CHAIN SIGNALS ===
            onchain_score = 0.0
            
            # MVRV Z-Score
            if 'mvrv_zscore' in row and not np.isnan(row['mvrv_zscore']):
                if row['mvrv_zscore'] < -1.5:  # Deep value territory
                    onchain_score += 0.5
                elif row['mvrv_zscore'] < -0.5:  # Value territory
                    onchain_score += 0.3
            
            # MVRV percentile rank
            if 'mvrv_rank_365d' in row and not np.isnan(row['mvrv_rank_365d']):
                if row['mvrv_rank_365d'] < 0.2:  # Bottom 20% of year
                    onchain_score += 0.3
                elif row['mvrv_rank_365d'] < 0.4:  # Bottom 40% of year
                    onchain_score += 0.2
            
            # NVT analysis
            if 'nvt_trend' in row and not np.isnan(row['nvt_trend']):
                if row['nvt_trend'] < 0.8:  # NVT declining = good value
                    onchain_score += 0.2
            
            onchain_score = min(onchain_score, 1.0)
            
            # === SENTIMENT SIGNALS ===
            sentiment_score = 0.0
            
            # Market sentiment (contrarian approach)
            if 'market_sentiment' in row and not np.isnan(row['market_sentiment']):
                if row['market_sentiment'] < -0.4:  # Very negative sentiment
                    sentiment_score += 0.4
                elif row['market_sentiment'] < -0.2:  # Negative sentiment
                    sentiment_score += 0.3
                elif row['market_sentiment'] < 0:  # Slightly negative
                    sentiment_score += 0.1
            
            # Sentiment momentum (looking for bottoms)
            if 'sentiment_momentum' in row and not np.isnan(row['sentiment_momentum']):
                if row['sentiment_momentum'] > 0.1:  # Sentiment improving from low levels
                    sentiment_score += 0.2
            
            # Market regime
            if 'regime_bear' in row and row['regime_bear'] == 1:
                sentiment_score += 0.3  # Bear market = accumulation opportunity
            
            sentiment_score = min(sentiment_score, 1.0)
            
            # === MACHINE LEARNING SIGNAL ===
            ml_score = 0.0
            
            # Retrain ML model if needed
            if (self.ml_model is None or 
                self.last_ml_train_date is None or 
                (date - self.last_ml_train_date).days >= self.model_params['ml_retrain_frequency']):
                
                # Only train if we have sufficient data
                if i >= self.model_params['ml_lookback_days']:
                    lookback_features = features.iloc[max(0, i - self.model_params['ml_lookback_days']):i]
                    self._train_ml_model(lookback_features, date)
            
            # Get ML prediction
            if self.ml_model is not None:
                ml_prediction = self._get_ml_prediction(row)
                # Convert ML prediction to opportunity score
                # Positive prediction (expected price increase) = buy opportunity
                ml_score = max(0, ml_prediction)  # Only positive predictions contribute
                ml_score = min(ml_score, 1.0)
            
            # === COMBINE SIGNALS ===
            final_score = (
                technical_score * self.model_params['technical_weight'] +
                onchain_score * self.model_params['onchain_weight'] +
                sentiment_score * self.model_params['sentiment_weight'] +
                ml_score * self.model_params['ml_prediction_weight']
            )
            
            opportunity_scores.iloc[i] = final_score
        
        return opportunity_scores
    
    def _calculate_risk_adjusted_allocation(self, opportunity_scores: pd.Series, 
                                          features: pd.DataFrame) -> pd.Series:
        """Calculate risk-adjusted allocation multipliers"""
        
        base_multipliers = 1.0 + opportunity_scores  # Base: 1x to 2x allocation
        
        # Volatility adjustment
        current_vol = features['volatility']
        target_vol = self.model_params['volatility_target']
        vol_adjustment = np.sqrt(target_vol / current_vol.fillna(target_vol))
        vol_adjustment = np.clip(vol_adjustment, 0.5, 2.0)  # Limit volatility adjustment
        
        # Apply volatility adjustment
        risk_adjusted_multipliers = base_multipliers * vol_adjustment
        
        # Apply position limits
        final_multipliers = np.clip(
            risk_adjusted_multipliers,
            self.model_params['min_allocation_multiplier'],
            self.model_params['max_allocation_multiplier']
        )
        
        return final_multipliers
    
    def calculate_daily_allocations(self, start_date: str, end_date: str) -> pd.DataFrame:
        """Calculate sophisticated daily allocations with risk management"""
        
        if self.features is None:
            raise ValueError("Must load data and generate features first!")
        
        # Filter data for the specified period
        mask = (self.features.index >= start_date) & (self.features.index <= end_date)
        period_features = self.features[mask].copy()
        period_prices = self.btc_data[mask]['PriceUSD_coinmetrics'].copy()
        
        print(f"Calculating allocations for {len(period_features)} days...")
        
        # Calculate opportunity scores
        opportunity_scores = self._calculate_buy_opportunity_score(period_features)
        
        # Apply risk adjustment
        allocation_multipliers = self._calculate_risk_adjusted_allocation(
            opportunity_scores, period_features
        )
        
        # Calculate daily allocations
        daily_allocations = self.base_daily_allocation * allocation_multipliers
        daily_btc_purchases = daily_allocations / period_prices
        
        # Create comprehensive results DataFrame
        results = pd.DataFrame({
            'date': period_features.index,
            'price_usd': period_prices,
            
            # Core signals
            'opportunity_score': opportunity_scores,
            'allocation_multiplier': allocation_multipliers,
            'daily_usd_allocation': daily_allocations,
            'daily_btc_purchase': daily_btc_purchases,
            
            # Technical indicators
            'rsi': period_features.get('rsi', np.nan),
            'bb_position': period_features.get('bb_position', np.nan),
            'macd_histogram': period_features.get('macd_histogram', np.nan),
            'price_vs_ma200': period_features.get('price_vs_ma_long', np.nan),
            
            # On-chain metrics
            'mvrv_zscore': period_features.get('mvrv_zscore', np.nan),
            'mvrv_rank_365d': period_features.get('mvrv_rank_365d', np.nan),
            
            # Market context
            'market_regime': period_features['market_regime'],
            'market_sentiment': period_features['market_sentiment'],
            'volatility': period_features['volatility'],
            
            # Signal classifications
            'signal_strength': pd.cut(opportunity_scores, 
                                    bins=[0, 0.3, 0.6, 0.7, 1.0],
                                    labels=['Weak', 'Moderate', 'Strong', 'Very Strong'])
        })
        
        results.index = results['date']
        
        # Add running statistics
        results['cumulative_usd_invested'] = results['daily_usd_allocation'].cumsum()
        results['cumulative_btc_acquired'] = results['daily_btc_purchase'].cumsum()
        results['average_cost_basis'] = results['cumulative_usd_invested'] / results['cumulative_btc_acquired']
        
        print(f"Allocation summary:")
        print(f"  Average daily allocation: ${results['daily_usd_allocation'].mean():.2f}")
        print(f"  Min allocation: ${results['daily_usd_allocation'].min():.2f}")
        print(f"  Max allocation: ${results['daily_usd_allocation'].max():.2f}")
        print(f"  Signal distribution: {results['signal_strength'].value_counts().to_dict()}")
        
        return results


# Example specialized models
class ConservativeQuantModel(QuantitativeAccumulationModel):
    """Conservative version with lower risk parameters"""
    
    def __init__(self):
        super().__init__()
        self.model_name = "ConservativeQuant"
        self.model_params.update({
            'max_allocation_multiplier': 2.0,  # Lower max allocation
            'min_allocation_multiplier': 0.5,  # Higher min allocation
            'volatility_target': 0.4,          # Lower volatility target
            'strong_buy_threshold': 0.8,       # Higher threshold for strong buys
        })


class AggressiveQuantModel(QuantitativeAccumulationModel):
    """Aggressive version with higher risk parameters"""
    
    def __init__(self):
        super().__init__()
        self.model_name = "AggressiveQuant"
        self.model_params.update({
            'max_allocation_multiplier': 5.0,  # Higher max allocation
            'min_allocation_multiplier': 0.1,  # Lower min allocation
            'volatility_target': 0.8,          # Higher volatility target
            'strong_buy_threshold': 0.5,       # Lower threshold for strong buys
        })


# Example usage and testing
if __name__ == "__main__":
    print("=== Advanced Quantitative Bitcoin Accumulation Model ===")
    
    # Test the quantitative model
    print("\n--- Testing Quantitative Model ---")
    quant_model = QuantitativeAccumulationModel()
    quant_model.load_data()
    
    # Get model summary
    summary = quant_model.get_model_summary()
    print(f"Model: {summary['model_name']}")
    print(f"Features: {summary['features_count']}")
    print(f"Data period: {summary['data_period']}")
    
    # Test allocation calculation
    print("\n--- Testing Allocation Calculation ---")
    allocations = quant_model.calculate_daily_allocations('2024-01-01', '2024-02-01')
    
    print(f"Generated allocations for {len(allocations)} days")
    print("\nTop allocation days:")
    print(allocations.nlargest(5, 'daily_usd_allocation')[
        ['price_usd', 'daily_usd_allocation', 'opportunity_score', 'signal_strength']
    ])
    
    # Test conservative model
    print("\n--- Testing Conservative Model ---")
    conservative_model = ConservativeQuantModel()
    conservative_model.load_data()
    conservative_allocations = conservative_model.calculate_daily_allocations('2024-01-01', '2024-02-01')
    
    print(f"Conservative avg allocation: ${conservative_allocations['daily_usd_allocation'].mean():.2f}")
    print(f"Quantitative avg allocation: ${allocations['daily_usd_allocation'].mean():.2f}")
    
    # Test aggressive model
    print("\n--- Testing Aggressive Model ---")
    aggressive_model = AggressiveQuantModel()
    aggressive_model.load_data()
    aggressive_allocations = aggressive_model.calculate_daily_allocations('2024-01-01', '2024-02-01')
    
    print(f"Aggressive avg allocation: ${aggressive_allocations['daily_usd_allocation'].mean():.2f}")
    
    print("\n=== Model Testing Complete ===")
    print("Key features:")
    print("- Multi-factor signal generation (Technical, On-chain, Sentiment, ML)")
    print("- Machine learning price prediction integration")
    print("- Risk-adjusted position sizing")
    print("- Dynamic volatility adjustment")
    print("- Multiple model variants (Conservative, Aggressive)")
    print("\nReady for backtesting!")