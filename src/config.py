"""
Configuration settings for Quantum ML Portfolio Optimization
"""

# Random seed for reproducibility
RANDOM_SEED = 42

# Dataset settings
N_SAMPLES = 100  # Number of samples for toy dataset
TEST_SIZE = 0.2  # Train/test split ratio
NOISE_LEVEL = 0.1  # Noise in synthetic data

# Quantum settings
N_QUBITS = 2  # Number of qubits (matches 2D feature space)
REPS = 2  # Number of repetitions in feature map
SHOTS = 1024  # Number of quantum circuit shots

# Supported datasets
DATASETS = {
    "moons": "Two interleaving half circles (non-linear)",
    "circles": "Two concentric circles (non-linear)",
    "blobs": "Gaussian blobs (linearly separable - baseline)",
    "stocks": "Stock features classification"
}

# Stock tickers for portfolio demo
STOCK_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META",  # Tech
    "JPM", "BAC", "GS",  # Finance
    "JNJ", "PFE",  # Healthcare
    "XOM", "CVX",  # Energy
    "KO", "PEP",  # Consumer
    "TSLA", "NVDA"  # Growth
]

# Feature engineering for stocks
STOCK_FEATURES = [
    "returns_volatility",  # Risk measure
    "momentum"  # Price momentum
]
