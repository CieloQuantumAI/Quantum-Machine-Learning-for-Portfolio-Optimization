"""
Data Generator - Creates synthetic and stock datasets for quantum ML classification
"""
import numpy as np
import pandas as pd
from sklearn.datasets import make_moons, make_circles, make_blobs
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple, Optional
import warnings

from src.config import (
    RANDOM_SEED, N_SAMPLES, NOISE_LEVEL, 
    STOCK_TICKERS, TEST_SIZE
)


def generate_moons_dataset(
    n_samples: int = N_SAMPLES,
    noise: float = NOISE_LEVEL,
    random_state: int = RANDOM_SEED
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate two interleaving half circles (non-linearly separable).
    
    This is a classic dataset for demonstrating non-linear classification.
    Classical linear classifiers fail, but kernel methods succeed.
    
    Returns:
        X: Features scaled to [0, π] for quantum encoding
        y: Labels (0 or 1)
    """
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
    
    # Scale to [0, π] for quantum feature map (angles)
    scaler = MinMaxScaler(feature_range=(0, np.pi))
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y


def generate_circles_dataset(
    n_samples: int = N_SAMPLES,
    noise: float = NOISE_LEVEL,
    factor: float = 0.5,
    random_state: int = RANDOM_SEED
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate two concentric circles (non-linearly separable).
    
    Even more challenging than moons - requires understanding of
    radial patterns in feature space.
    
    Returns:
        X: Features scaled to [0, π]
        y: Labels (0 or 1)
    """
    X, y = make_circles(
        n_samples=n_samples, 
        noise=noise, 
        factor=factor,
        random_state=random_state
    )
    
    scaler = MinMaxScaler(feature_range=(0, np.pi))
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y


def generate_blobs_dataset(
    n_samples: int = N_SAMPLES,
    random_state: int = RANDOM_SEED
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate Gaussian blobs (linearly separable baseline).
    
    This is an easy dataset - both classical and quantum should
    achieve high accuracy. Used as a sanity check.
    
    Returns:
        X: Features scaled to [0, π]
        y: Labels (0 or 1)
    """
    X, y = make_blobs(
        n_samples=n_samples,
        centers=2,
        cluster_std=1.0,
        random_state=random_state
    )
    
    scaler = MinMaxScaler(feature_range=(0, np.pi))
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y


def generate_stock_dataset(
    tickers: list = STOCK_TICKERS,
    period: str = "1y",
    random_state: int = RANDOM_SEED
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Generate stock features dataset for portfolio classification.
    
    Features:
    - Volatility: Standard deviation of returns (risk)
    - Momentum: Recent price change (trend)
    
    Labels:
    - 1 (Buy): High momentum, acceptable volatility
    - 0 (Avoid): Low momentum or excessive volatility
    
    Returns:
        X: Features scaled to [0, π]
        y: Labels (0 or 1)
        df: DataFrame with stock info
    """
    try:
        import yfinance as yf
        
        stock_data = []
        
        for ticker in tickers:
            try:
                stock = yf.Ticker(ticker)
                hist = stock.history(period=period)
                
                if len(hist) < 50:
                    continue
                
                # Calculate features
                returns = hist['Close'].pct_change().dropna()
                volatility = returns.std() * np.sqrt(252)  # Annualized
                momentum = (hist['Close'].iloc[-1] / hist['Close'].iloc[-50] - 1)  # 50-day momentum
                
                stock_data.append({
                    'ticker': ticker,
                    'volatility': volatility,
                    'momentum': momentum
                })
                
            except Exception as e:
                warnings.warn(f"Could not fetch {ticker}: {e}")
                continue
        
        if len(stock_data) < 10:
            # Fallback to synthetic stock-like data
            return _generate_synthetic_stock_data(random_state)
        
        df = pd.DataFrame(stock_data)
        
        # Create labels: Buy if good momentum and reasonable volatility
        median_momentum = df['momentum'].median()
        median_volatility = df['volatility'].median()
        
        df['label'] = ((df['momentum'] > median_momentum) & 
                       (df['volatility'] < median_volatility * 1.5)).astype(int)
        
        # Extract features
        X = df[['volatility', 'momentum']].values
        y = df['label'].values
        
        # Scale to [0, π]
        scaler = MinMaxScaler(feature_range=(0, np.pi))
        X_scaled = scaler.fit_transform(X)
        
        return X_scaled, y, df
        
    except ImportError:
        warnings.warn("yfinance not installed, using synthetic stock data")
        return _generate_synthetic_stock_data(random_state)


def _generate_synthetic_stock_data(
    random_state: int = RANDOM_SEED
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Generate synthetic stock-like data when real data unavailable.
    """
    np.random.seed(random_state)
    
    n_stocks = 20
    
    # Generate realistic-looking stock features
    volatility = np.random.uniform(0.15, 0.6, n_stocks)  # 15-60% annual volatility
    momentum = np.random.uniform(-0.3, 0.5, n_stocks)  # -30% to +50% momentum
    
    # Add some correlation (high vol often means high momentum for growth stocks)
    momentum += 0.3 * (volatility - 0.3) + np.random.normal(0, 0.1, n_stocks)
    
    # Labels: Buy stocks with good risk-adjusted momentum
    sharpe_like = momentum / volatility
    labels = (sharpe_like > np.median(sharpe_like)).astype(int)
    
    df = pd.DataFrame({
        'ticker': [f'STOCK_{i}' for i in range(n_stocks)],
        'volatility': volatility,
        'momentum': momentum,
        'label': labels
    })
    
    X = df[['volatility', 'momentum']].values
    y = labels
    
    # Scale to [0, π]
    scaler = MinMaxScaler(feature_range=(0, np.pi))
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y, df


def get_dataset(name: str, n_samples: int = N_SAMPLES) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get a dataset by name.
    
    Args:
        name: One of 'moons', 'circles', 'blobs', 'stocks'
        n_samples: Number of samples (for synthetic datasets)
    
    Returns:
        X: Features
        y: Labels
    """
    if name == "moons":
        return generate_moons_dataset(n_samples=n_samples)
    elif name == "circles":
        return generate_circles_dataset(n_samples=n_samples)
    elif name == "blobs":
        return generate_blobs_dataset(n_samples=n_samples)
    elif name == "stocks":
        X, y, _ = generate_stock_dataset()
        return X, y
    else:
        raise ValueError(f"Unknown dataset: {name}. Choose from: moons, circles, blobs, stocks")


def train_test_split_quantum(
    X: np.ndarray, 
    y: np.ndarray, 
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into train and test sets.
    
    Returns:
        X_train, X_test, y_train, y_test
    """
    from sklearn.model_selection import train_test_split
    
    return train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state,
        stratify=y
    )


if __name__ == "__main__":
    # Test data generation
    print("Testing data generators...")
    
    for name in ["moons", "circles", "blobs"]:
        X, y = get_dataset(name, n_samples=50)
        print(f"{name}: X shape={X.shape}, y shape={y.shape}, "
              f"X range=[{X.min():.2f}, {X.max():.2f}]")
    
    print("\nTesting stock data...")
    X, y, df = generate_stock_dataset()
    print(f"stocks: X shape={X.shape}, y shape={y.shape}")
    print(df.head())
