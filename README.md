# Chart Direction Prediction AI

An AI-powered system for predicting chart direction based on probabilities using deep learning. This system uses LSTM neural networks with attention mechanisms to analyze time series chart data and output probability distributions over direction classes (Up, Down, Neutral).

## Features

- **Deep Learning Model**: LSTM-based neural network with attention mechanism
- **Technical Indicators**: Includes 15+ technical indicators (RSI, MACD, Bollinger Bands, Stochastic, ATR, ADX, etc.)
- **Probability Distributions**: Outputs probability distributions over direction classes
- **Flexible Data Input**: Works with OHLCV data from CSV files or generates sample data
- **Easy to Use**: Simple training and prediction interfaces

## Installation

1. Install required dependencies:

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Train the Model

Train the model with your chart data or use sample data:

```bash
# Train with sample data
python train.py

# Train with your own data
python train.py --data path/to/your/chart_data.csv --epochs 100
```

**Command-line options:**
- `--data`: Path to CSV file with chart data (columns: open, high, low, close, volume)
- `--sequence-length`: Number of time steps to look back (default: 60)
- `--batch-size`: Batch size for training (default: 32)
- `--epochs`: Number of training epochs (default: 50)
- `--learning-rate`: Learning rate (default: 0.001)
- `--train-split`: Train/validation split ratio (default: 0.8)
- `--save-path`: Path to save trained model (default: chart_predictor_model.pth)

### 2. Make Predictions

Use the trained model to predict chart direction:

```bash
# Predict with sample data
python predict.py

# Predict with your data
python predict.py --model chart_predictor_model.pth --data path/to/your/chart_data.csv

# Save results to file
python predict.py --model chart_predictor_model.pth --data path/to/your/chart_data.csv --output predictions.json
```

**Command-line options:**
- `--model`: Path to trained model file (default: chart_predictor_model.pth)
- `--data`: Path to CSV file with chart data
- `--output`: Path to save prediction results (JSON format)
- `--format`: Output format - 'simple', 'detailed', or 'json' (default: 'detailed')

## Data Format

Your CSV file should contain the following columns:
- `timestamp` (optional): Date/time index
- `open`: Opening price
- `high`: Highest price
- `low`: Lowest price
- `close`: Closing price (required)
- `volume`: Trading volume (optional but recommended)

Example:
```csv
timestamp,open,high,low,close,volume
2024-01-01 00:00:00,100.0,101.5,99.5,100.5,1000000
2024-01-01 01:00:00,100.5,102.0,100.0,101.0,1200000
...
```

## Model Architecture

The model uses:
- **LSTM layers**: 2 layers with 64 hidden units
- **Attention mechanism**: Multi-head attention for better feature extraction
- **Fully connected layers**: For final classification
- **Output**: 3 classes (Down, Neutral, Up) with probability distributions

## Technical Indicators

The system automatically calculates:
- Moving Averages (SMA 5, 10, 20; EMA 12, 26)
- Relative Strength Index (RSI)
- MACD (MACD line, signal line, histogram)
- Bollinger Bands (upper, middle, lower, width, position)
- Stochastic Oscillator
- Average True Range (ATR)
- Price changes and volume ratios

## Output Format

The prediction output includes:
- **Prediction**: Most likely direction (Down, Neutral, or Up)
- **Confidence**: Probability of the predicted class
- **Probabilities**: Full probability distribution over all classes
- **Recommendation**: Trading recommendation based on probabilities

Example output:
```
Predicted Direction: Up
Confidence: 68.45%

Probability Distribution:
  Down    : 0.1234 (12.34%)
  Neutral : 0.1921 (19.21%)
  Up      : 0.6845 (68.45%)

Recommendation: Strong bullish signal - Consider long position
```

## Using in Your Code

```python
from predict import ChartDirectionPredictorInterface
import pandas as pd

# Load predictor
predictor = ChartDirectionPredictorInterface('chart_predictor_model.pth')

# Load your data
data = pd.read_csv('your_chart_data.csv')

# Make prediction
result = predictor.predict(data)

print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"Probabilities: {result['probabilities']}")
```

## Model Performance

The model uses:
- Early stopping to prevent overfitting
- Learning rate scheduling
- Train/validation split for evaluation
- Cross-entropy loss for multi-class classification

Monitor training progress through validation loss and accuracy metrics.

## Notes

- The model requires at least `sequence_length` (default: 60) time steps of data for prediction
- Data is automatically normalized using Min-Max scaling
- Missing values are handled through forward/backward filling
- The model works best with consistent time intervals (hourly, daily, etc.)

## Future Enhancements

Potential improvements:
- Support for multiple timeframes
- Ensemble methods for improved accuracy
- Real-time prediction from live data feeds
- Backtesting framework
- Visualization tools for predictions

## License

MIT License

