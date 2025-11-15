"""
Data preprocessing and feature engineering for chart direction prediction
Includes technical indicators and data normalization
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Optional
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import warnings
warnings.filterwarnings('ignore')


class TechnicalIndicators:
    """Calculate technical indicators for chart data"""
    
    @staticmethod
    def sma(data: np.ndarray, window: int) -> np.ndarray:
        """Simple Moving Average"""
        return pd.Series(data).rolling(window=window).mean().values
    
    @staticmethod
    def ema(data: np.ndarray, window: int) -> np.ndarray:
        """Exponential Moving Average"""
        return pd.Series(data).ewm(span=window, adjust=False).mean().values
    
    @staticmethod
    def rsi(data: np.ndarray, window: int = 14) -> np.ndarray:
        """Relative Strength Index"""
        delta = pd.Series(data).diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi.fillna(50).values  # Fill NaN with neutral value
    
    @staticmethod
    def macd(data: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """MACD indicator"""
        ema_fast = pd.Series(data).ewm(span=fast, adjust=False).mean()
        ema_slow = pd.Series(data).ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line
        return macd_line.values, signal_line.values, histogram.values
    
    @staticmethod
    def bollinger_bands(data: np.ndarray, window: int = 20, num_std: float = 2) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Bollinger Bands"""
        sma = pd.Series(data).rolling(window=window).mean()
        std = pd.Series(data).rolling(window=window).std()
        upper = (sma + (std * num_std)).values
        lower = (sma - (std * num_std)).values
        middle = sma.values
        return upper, middle, lower
    
    @staticmethod
    def stochastic(high: np.ndarray, low: np.ndarray, close: np.ndarray, window: int = 14) -> np.ndarray:
        """Stochastic Oscillator"""
        lowest_low = pd.Series(low).rolling(window=window).min()
        highest_high = pd.Series(high).rolling(window=window).max()
        k = 100 * ((close - lowest_low) / (highest_high - lowest_low))
        return k.fillna(50).values
    
    @staticmethod
    def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, window: int = 14) -> np.ndarray:
        """Average True Range"""
        tr1 = high - low
        tr2 = abs(high - np.roll(close, 1))
        tr3 = abs(low - np.roll(close, 1))
        tr = pd.DataFrame({'tr1': tr1, 'tr2': tr2, 'tr3': tr3}).max(axis=1)
        atr = tr.rolling(window=window).mean()
        return atr.bfill().ffill().values
    
    @staticmethod
    def adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, window: int = 14) -> np.ndarray:
        """Average Directional Index"""
        # Simplified ADX calculation
        plus_dm = np.where((high - np.roll(high, 1)) > (np.roll(low, 1) - low),
                          np.maximum(high - np.roll(high, 1), 0), 0)
        minus_dm = np.where((np.roll(low, 1) - low) > (high - np.roll(high, 1)),
                           np.maximum(np.roll(low, 1) - low, 0), 0)
        
        atr_val = TechnicalIndicators.atr(high, low, close, window)
        
        plus_di = 100 * (pd.Series(plus_dm).rolling(window=window).mean() / atr_val)
        minus_di = 100 * (pd.Series(minus_dm).rolling(window=window).mean() / atr_val)
        
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        adx = pd.Series(dx).rolling(window=window).mean()
        return adx.fillna(0).values


class ChartDataProcessor:
    """Process and prepare chart data for machine learning"""
    
    def __init__(
        self,
        sequence_length: int = 60,  # Number of time steps to look back
        prediction_horizon: int = 1,  # Steps ahead to predict
        use_indicators: bool = True,
        normalize: bool = True,
        normalize_method: str = 'minmax'  # 'minmax' or 'standard'
    ):
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.use_indicators = use_indicators
        self.normalize = normalize
        self.normalize_method = normalize_method
        self.scaler = None
        self.feature_scalers = {}
    
    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators to dataframe"""
        if 'close' not in df.columns or len(df) < 30:
            return df
        
        close = df['close'].values
        high = df.get('high', close).values
        low = df.get('low', close).values
        
        # Moving averages
        df['sma_5'] = TechnicalIndicators.sma(close, 5)
        df['sma_10'] = TechnicalIndicators.sma(close, 10)
        df['sma_20'] = TechnicalIndicators.sma(close, 20)
        df['ema_12'] = TechnicalIndicators.ema(close, 12)
        df['ema_26'] = TechnicalIndicators.ema(close, 26)
        
        # RSI
        df['rsi'] = TechnicalIndicators.rsi(close, 14)
        
        # MACD
        macd_line, signal_line, histogram = TechnicalIndicators.macd(close)
        df['macd'] = macd_line
        df['macd_signal'] = signal_line
        df['macd_histogram'] = histogram
        
        # Bollinger Bands
        bb_upper, bb_middle, bb_lower = TechnicalIndicators.bollinger_bands(close, 20)
        df['bb_upper'] = bb_upper
        df['bb_middle'] = bb_middle
        df['bb_lower'] = bb_lower
        df['bb_width'] = (bb_upper - bb_lower) / bb_middle
        df['bb_position'] = (close - bb_lower) / (bb_upper - bb_lower)
        
        # Stochastic
        if 'high' in df.columns and 'low' in df.columns:
            df['stoch'] = TechnicalIndicators.stochastic(high, low, close, 14)
        
        # ATR
        if 'high' in df.columns and 'low' in df.columns:
            df['atr'] = TechnicalIndicators.atr(high, low, close, 14)
            df['atr_pct'] = df['atr'] / close
        
        # Price changes
        df['price_change'] = df['close'].pct_change()
        df['price_change_abs'] = abs(df['price_change'])
        
        # Volume indicators (if available)
        if 'volume' in df.columns:
            df['volume_sma'] = TechnicalIndicators.sma(df['volume'].values, 20)
            df['volume_ratio'] = df['volume'] / df['volume_sma']
        
        return df
    
    def create_direction_labels(
        self,
        prices: np.ndarray,
        threshold: float = 0.001  # 0.1% threshold for neutral
    ) -> np.ndarray:
        """
        Create direction labels: 0=Down, 1=Neutral, 2=Up
        Args:
            prices: Price array
            threshold: Minimum change percentage to be considered up/down
        Returns:
            Array of class labels
        """
        # Calculate future returns
        future_returns = np.diff(prices) / prices[:-1]
        
        labels = np.zeros(len(future_returns), dtype=int)
        labels[future_returns > threshold] = 2  # Up
        labels[future_returns < -threshold] = 0  # Down
        labels[(future_returns >= -threshold) & (future_returns <= threshold)] = 1  # Neutral
        
        return labels
    
    def prepare_data(
        self,
        data: pd.DataFrame,
        feature_columns: Optional[List[str]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare data for training
        Args:
            data: DataFrame with OHLCV data
            feature_columns: List of columns to use as features
        Returns:
            X (sequences), y (labels)
        """
        # Add technical indicators if requested
        if self.use_indicators:
            data = self.add_technical_indicators(data.copy())
        
        # Select feature columns
        if feature_columns is None:
            # Default features
            default_features = ['close', 'open', 'high', 'low']
            if 'volume' in data.columns:
                default_features.append('volume')
            
            # Add indicator features
            indicator_features = [
                'sma_5', 'sma_10', 'sma_20', 'ema_12', 'ema_26',
                'rsi', 'macd', 'macd_signal', 'macd_histogram',
                'bb_width', 'bb_position', 'stoch', 'atr_pct', 'price_change'
            ]
            
            available_features = [f for f in default_features + indicator_features if f in data.columns]
            feature_columns = available_features
        
        # Extract features
        feature_data = data[feature_columns].ffill().bfill().fillna(0)
        
        # Normalize features
        if self.normalize:
            if self.normalize_method == 'minmax':
                scaler = MinMaxScaler()
            else:
                scaler = StandardScaler()
            
            feature_data = pd.DataFrame(
                scaler.fit_transform(feature_data),
                columns=feature_columns,
                index=feature_data.index
            )
            self.scaler = scaler
        
        # Create sequences
        X, y = self._create_sequences(
            feature_data.values,
            data['close'].values if 'close' in data.columns else feature_data['close'].values
        )
        
        return X, y
    
    def _create_sequences(
        self,
        features: np.ndarray,
        prices: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences and labels"""
        X, y = [], []
        
        for i in range(self.sequence_length, len(features) - self.prediction_horizon + 1):
            # Get sequence
            X.append(features[i - self.sequence_length:i])
            
            # Get label (direction of future price)
            current_price = prices[i - 1]
            future_price = prices[i + self.prediction_horizon - 1]
            
            if future_price > current_price * 1.001:  # Up (>0.1%)
                label = 2
            elif future_price < current_price * 0.999:  # Down (<-0.1%)
                label = 0
            else:  # Neutral
                label = 1
            
            y.append(label)
        
        return np.array(X), np.array(y)
    
    def prepare_prediction_data(
        self,
        data: pd.DataFrame,
        feature_columns: Optional[List[str]] = None
    ) -> np.ndarray:
        """
        Prepare data for prediction (without labels)
        Returns the most recent sequence
        """
        # Add technical indicators if requested
        if self.use_indicators:
            data = self.add_technical_indicators(data.copy())
        
        # Select feature columns (should match training features)
        if feature_columns is None:
            default_features = ['close', 'open', 'high', 'low']
            if 'volume' in data.columns:
                default_features.append('volume')
            
            indicator_features = [
                'sma_5', 'sma_10', 'sma_20', 'ema_12', 'ema_26',
                'rsi', 'macd', 'macd_signal', 'macd_histogram',
                'bb_width', 'bb_position', 'stoch', 'atr_pct', 'price_change'
            ]
            
            available_features = [f for f in default_features + indicator_features if f in data.columns]
            feature_columns = available_features
        
        # Extract features
        feature_data = data[feature_columns].ffill().bfill().fillna(0)
        
        # Normalize (using pre-fitted scaler if available)
        if self.normalize and self.scaler is not None:
            feature_data = pd.DataFrame(
                self.scaler.transform(feature_data),
                columns=feature_columns,
                index=feature_data.index
            )
        elif self.normalize:
            # Fit new scaler if not available
            if self.normalize_method == 'minmax':
                scaler = MinMaxScaler()
            else:
                scaler = StandardScaler()
            feature_data = pd.DataFrame(
                scaler.fit_transform(feature_data),
                columns=feature_columns,
                index=feature_data.index
            )
        
        # Get last sequence
        if len(feature_data) >= self.sequence_length:
            sequence = feature_data.values[-self.sequence_length:]
            return np.array([sequence])  # Add batch dimension
        else:
            raise ValueError(f"Not enough data. Need at least {self.sequence_length} time steps.")

