"""
Prediction script for chart direction with probability distributions
"""

import numpy as np
import pandas as pd
import torch
import argparse
import os
from model import ChartDirectionPredictor
from data_processor import ChartDataProcessor
import json


class ChartDirectionPredictorInterface:
    """Interface for making predictions with probability distributions"""
    
    def __init__(self, model_path: str = 'chart_predictor_model.pth'):
        """Load trained model and processor"""
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Load model checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Initialize model
        config = checkpoint['model_config']
        self.model = ChartDirectionPredictor(
            input_size=config['input_size'],
            hidden_size=config['hidden_size'],
            num_layers=config['num_layers'],
            num_classes=config['num_classes'],
            dropout=config['dropout']
        )
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        # Initialize processor
        processor_config = checkpoint['processor_config']
        self.processor = ChartDataProcessor(
            sequence_length=processor_config['sequence_length'],
            prediction_horizon=1,
            use_indicators=processor_config['use_indicators'],
            normalize=processor_config['normalize'],
            normalize_method=processor_config.get('normalize_method', 'minmax')
        )
        
        # Set scaler if available
        if 'scaler' in checkpoint:
            self.processor.scaler = checkpoint['scaler']
        
        self.class_names = ['Down', 'Neutral', 'Up']
        print(f"Model loaded from {model_path}")
        print(f"Device: {self.device}")
    
    def predict(
        self,
        data: pd.DataFrame,
        return_details: bool = True
    ) -> dict:
        """
        Predict chart direction with probabilities
        Args:
            data: DataFrame with OHLCV data (at least sequence_length rows)
            return_details: Whether to return detailed probability information
        Returns:
            Dictionary with predictions and probabilities
        """
        # Prepare data
        try:
            sequence = self.processor.prepare_prediction_data(data)
        except ValueError as e:
            return {'error': str(e)}
        
        # Convert to tensor
        sequence_tensor = torch.FloatTensor(sequence).to(self.device)
        
        # Get predictions
        probabilities = self.model.predict_proba(sequence_tensor)
        predicted_class = int(np.argmax(probabilities[0]))
        
        # Format results
        proba_dict = {
            self.class_names[i]: float(prob)
            for i, prob in enumerate(probabilities[0])
        }
        
        result = {
            'prediction': self.class_names[predicted_class],
            'predicted_class': predicted_class,
            'confidence': float(probabilities[0][predicted_class]),
            'probabilities': proba_dict
        }
        
        if return_details:
            result['details'] = {
                'most_likely': self.class_names[predicted_class],
                'probability': float(probabilities[0][predicted_class]),
                'all_probabilities': proba_dict,
                'recommendation': self._get_recommendation(probabilities[0])
            }
        
        return result
    
    def _get_recommendation(self, probabilities: np.ndarray) -> str:
        """Get trading recommendation based on probabilities"""
        down_prob = probabilities[0]
        neutral_prob = probabilities[1]
        up_prob = probabilities[2]
        
        max_prob = max(down_prob, neutral_prob, up_prob)
        
        if max_prob < 0.4:
            return "Low confidence - Wait for clearer signal"
        elif up_prob > 0.6:
            return "Strong bullish signal - Consider long position"
        elif down_prob > 0.6:
            return "Strong bearish signal - Consider short position"
        elif up_prob > down_prob and up_prob > 0.5:
            return "Moderate bullish bias - Cautious long"
        elif down_prob > up_prob and down_prob > 0.5:
            return "Moderate bearish bias - Cautious short"
        else:
            return "Neutral - Market uncertainty"
    
    def predict_batch(
        self,
        data: pd.DataFrame,
        window_size: int = None
    ) -> list:
        """
        Predict for multiple time points
        Args:
            data: Full DataFrame with OHLCV data
            window_size: Size of rolling window (defaults to sequence_length)
        Returns:
            List of prediction results
        """
        if window_size is None:
            window_size = self.processor.sequence_length
        
        results = []
        
        for i in range(window_size, len(data) + 1):
            window_data = data.iloc[i - window_size:i]
            result = self.predict(window_data, return_details=True)
            result['timestamp'] = window_data.index[-1] if hasattr(window_data.index, 'to_datetime') else i
            results.append(result)
        
        return results


def generate_sample_data(num_samples: int = 100) -> pd.DataFrame:
    """Generate sample data for testing"""
    np.random.seed(42)
    
    returns = np.random.normal(0.0001, 0.02, num_samples)
    prices = 100 * np.exp(np.cumsum(returns))
    
    high = prices * (1 + np.abs(np.random.normal(0, 0.01, num_samples)))
    low = prices * (1 - np.abs(np.random.normal(0, 0.01, num_samples)))
    open_prices = np.roll(prices, 1)
    open_prices[0] = prices[0]
    volume = np.random.randint(1000000, 10000000, num_samples)
    
    data = pd.DataFrame({
        'timestamp': pd.date_range('2024-01-01', periods=num_samples, freq='1H'),
        'open': open_prices,
        'high': high,
        'low': low,
        'close': prices,
        'volume': volume
    })
    
    return data


def load_data(file_path: str) -> pd.DataFrame:
    """Load chart data from CSV file"""
    data = pd.read_csv(file_path)
    
    if 'timestamp' in data.columns:
        data['timestamp'] = pd.to_datetime(data['timestamp'])
        data = data.set_index('timestamp')
    
    return data


def main():
    parser = argparse.ArgumentParser(description='Predict chart direction with probabilities')
    parser.add_argument('--model', type=str, default='chart_predictor_model.pth', help='Path to trained model')
    parser.add_argument('--data', type=str, default=None, help='Path to CSV file with chart data')
    parser.add_argument('--output', type=str, default=None, help='Path to save prediction results (JSON)')
    parser.add_argument('--format', type=str, default='detailed', choices=['simple', 'detailed', 'json'], help='Output format')
    
    args = parser.parse_args()
    
    # Check if model exists
    if not os.path.exists(args.model):
        print(f"Error: Model file not found at {args.model}")
        print("Please train the model first using train.py")
        return
    
    # Load predictor
    try:
        predictor = ChartDirectionPredictorInterface(args.model)
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Load or generate data
    if args.data and os.path.exists(args.data):
        print(f"Loading data from {args.data}")
        data = load_data(args.data)
    else:
        print("Generating sample data...")
        data = generate_sample_data(100)
    
    # Make prediction
    print("\nMaking prediction...")
    result = predictor.predict(data)
    
    if 'error' in result:
        print(f"Error: {result['error']}")
        return
    
    # Display results
    print("\n" + "=" * 60)
    print("Chart Direction Prediction Results")
    print("=" * 60)
    
    if args.format == 'simple':
        print(f"\nPrediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.2%}")
    elif args.format == 'detailed':
        print(f"\nPredicted Direction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"\nProbability Distribution:")
        for direction, prob in result['probabilities'].items():
            bar = '█' * int(prob * 50)
            print(f"  {direction:8s}: {prob:.4f} ({prob:.2%}) {bar}")
        
        if 'details' in result:
            print(f"\nRecommendation: {result['details']['recommendation']}")
    else:  # JSON format
        print(json.dumps(result, indent=2))
    
    # Save results if requested
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == '__main__':
    main()

