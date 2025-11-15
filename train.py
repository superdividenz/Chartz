"""
Training script for chart direction prediction model
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, random_split
import os
import argparse
from model import ChartDirectionPredictor, ChartDataset, ChartPredictorTrainer
from data_processor import ChartDataProcessor


def generate_sample_data(num_samples: int = 1000) -> pd.DataFrame:
    """
    Generate sample chart data for testing
    In production, load real data from CSV, API, etc.
    """
    np.random.seed(42)
    
    # Generate synthetic price data
    returns = np.random.normal(0.0001, 0.02, num_samples)  # Daily returns
    prices = 100 * np.exp(np.cumsum(returns))  # Starting price 100
    
    # Generate OHLCV data
    high = prices * (1 + np.abs(np.random.normal(0, 0.01, num_samples)))
    low = prices * (1 - np.abs(np.random.normal(0, 0.01, num_samples)))
    open_prices = np.roll(prices, 1)
    open_prices[0] = prices[0]
    volume = np.random.randint(1000000, 10000000, num_samples)
    
    data = pd.DataFrame({
        'timestamp': pd.date_range('2023-01-01', periods=num_samples, freq='1H'),
        'open': open_prices,
        'high': high,
        'low': low,
        'close': prices,
        'volume': volume
    })
    
    return data


def load_data(file_path: str = None) -> pd.DataFrame:
    """Load chart data from file or generate sample data"""
    if file_path and os.path.exists(file_path):
        print(f"Loading data from {file_path}")
        data = pd.read_csv(file_path)
        
        # Ensure required columns exist
        required_columns = ['close']
        if not all(col in data.columns for col in required_columns):
            raise ValueError(f"Data must contain columns: {required_columns}")
        
        # If timestamp column exists, set as index
        if 'timestamp' in data.columns:
            data['timestamp'] = pd.to_datetime(data['timestamp'])
            data = data.set_index('timestamp')
        
        return data
    else:
        print("Generating sample data...")
        return generate_sample_data(2000)


def train_model(
    data: pd.DataFrame,
    sequence_length: int = 60,
    batch_size: int = 32,
    epochs: int = 50,
    learning_rate: float = 0.001,
    train_split: float = 0.8,
    model_save_path: str = 'chart_predictor_model.pth'
):
    """Train the chart direction prediction model"""
    
    print("=" * 60)
    print("Chart Direction Prediction Model Training")
    print("=" * 60)
    
    # Initialize data processor
    processor = ChartDataProcessor(
        sequence_length=sequence_length,
        prediction_horizon=1,
        use_indicators=True,
        normalize=True,
        normalize_method='minmax'
    )
    
    print("\nPreprocessing data...")
    X, y = processor.prepare_data(data)
    
    print(f"Data shape: X={X.shape}, y={y.shape}")
    print(f"Class distribution: {np.bincount(y)}")
    print(f"Features per timestep: {X.shape[2]}")
    
    # Create dataset
    dataset = ChartDataset(X, y)
    
    # Split into train and validation
    train_size = int(train_split * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    # Initialize model
    input_size = X.shape[2]
    model = ChartDirectionPredictor(
        input_size=input_size,
        hidden_size=64,
        num_layers=2,
        num_classes=3,
        dropout=0.2
    )
    
    print(f"\nModel architecture:")
    print(f"  Input size: {input_size}")
    print(f"  Hidden size: 64")
    print(f"  LSTM layers: 2")
    print(f"  Output classes: 3 (Down, Neutral, Up)")
    
    # Initialize trainer
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  Device: {device}")
    
    trainer = ChartPredictorTrainer(
        model=model,
        learning_rate=learning_rate,
        device=device
    )
    
    # Train model
    print("\nStarting training...")
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        early_stopping_patience=10
    )
    
    # Save model and processor
    print(f"\nSaving model to {model_save_path}...")
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': {
            'input_size': input_size,
            'hidden_size': 64,
            'num_layers': 2,
            'num_classes': 3,
            'dropout': 0.2
        },
        'processor_config': {
            'sequence_length': sequence_length,
            'use_indicators': True,
            'normalize': True,
            'normalize_method': 'minmax'
        },
        'scaler': processor.scaler,
        'history': history
    }, model_save_path)
    
    print("Training complete!")
    print(f"Best validation loss: {history['best_val_loss']:.4f}")
    
    return model, processor, history


def main():
    parser = argparse.ArgumentParser(description='Train chart direction prediction model')
    parser.add_argument('--data', type=str, default=None, help='Path to CSV file with chart data')
    parser.add_argument('--sequence-length', type=int, default=60, help='Sequence length for LSTM')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--learning-rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--train-split', type=float, default=0.8, help='Train/validation split ratio')
    parser.add_argument('--save-path', type=str, default='chart_predictor_model.pth', help='Model save path')
    
    args = parser.parse_args()
    
    # Load data
    data = load_data(args.data)
    
    # Train model
    train_model(
        data=data,
        sequence_length=args.sequence_length,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        train_split=args.train_split,
        model_save_path=args.save_path
    )


if __name__ == '__main__':
    main()

