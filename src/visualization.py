"""
Visualization Module - Plotting functions for Quantum ML results

Includes:
- Decision boundary plots
- Kernel matrix heatmaps
- Comparison bar charts
- Quantum circuit visualization
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Optional, Tuple, List
from sklearn.svm import SVC
import io
import base64

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def plot_dataset(
    X: np.ndarray,
    y: np.ndarray,
    title: str = "Dataset",
    figsize: Tuple[int, int] = (8, 6)
) -> plt.Figure:
    """
    Plot a 2D dataset with class labels.
    
    Args:
        X: Features (n_samples, 2)
        y: Labels
        title: Plot title
        figsize: Figure size
        
    Returns:
        matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    scatter = ax.scatter(
        X[:, 0], X[:, 1], 
        c=y, 
        cmap='coolwarm',
        edgecolors='black',
        linewidth=0.5,
        s=60,
        alpha=0.8
    )
    
    ax.set_xlabel('Feature 1 (scaled)', fontsize=12)
    ax.set_ylabel('Feature 2 (scaled)', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Class', fontsize=10)
    
    plt.tight_layout()
    return fig


def plot_decision_boundary(
    classifier,
    X: np.ndarray,
    y: np.ndarray,
    title: str = "Decision Boundary",
    resolution: int = 50,
    figsize: Tuple[int, int] = (8, 6)
) -> plt.Figure:
    """
    Plot the decision boundary of a classifier.
    
    Args:
        classifier: Trained classifier with predict() method
        X: Features
        y: Labels
        title: Plot title
        resolution: Grid resolution for boundary
        figsize: Figure size
        
    Returns:
        matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create mesh grid
    x_min, x_max = X[:, 0].min() - 0.2, X[:, 0].max() + 0.2
    y_min, y_max = X[:, 1].min() - 0.2, X[:, 1].max() + 0.2
    
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, resolution),
        np.linspace(y_min, y_max, resolution)
    )
    
    # Predict on mesh
    Z = classifier.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # Plot decision boundary
    ax.contourf(xx, yy, Z, alpha=0.4, cmap='coolwarm')
    ax.contour(xx, yy, Z, colors='black', linewidths=0.5, alpha=0.5)
    
    # Plot data points
    scatter = ax.scatter(
        X[:, 0], X[:, 1],
        c=y,
        cmap='coolwarm',
        edgecolors='black',
        linewidth=0.5,
        s=60
    )
    
    ax.set_xlabel('Feature 1', fontsize=12)
    ax.set_ylabel('Feature 2', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    
    plt.tight_layout()
    return fig


def plot_comparison_boundaries(
    results: Dict,
    X: np.ndarray,
    y: np.ndarray,
    resolution: int = 50,
    figsize: Tuple[int, int] = (16, 8)
) -> plt.Figure:
    """
    Plot decision boundaries for multiple classifiers side by side.
    
    Args:
        results: Dictionary from compare_quantum_classical()
        X: Features
        y: Labels
        resolution: Grid resolution
        figsize: Figure size
        
    Returns:
        matplotlib Figure
    """
    # Filter results with classifiers
    valid_results = {k: v for k, v in results.items() 
                     if 'classifier' in v and v.get('accuracy') is not None}
    
    n_classifiers = len(valid_results)
    if n_classifiers == 0:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, 'No valid classifiers to plot', 
                ha='center', va='center', fontsize=14)
        return fig
    
    # Create subplots
    cols = min(n_classifiers, 2)
    rows = (n_classifiers + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    
    if n_classifiers == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    # Create mesh grid
    x_min, x_max = X[:, 0].min() - 0.2, X[:, 0].max() + 0.2
    y_min, y_max = X[:, 1].min() - 0.2, X[:, 1].max() + 0.2
    
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, resolution),
        np.linspace(y_min, y_max, resolution)
    )
    
    for idx, (key, result) in enumerate(valid_results.items()):
        ax = axes[idx]
        classifier = result['classifier']
        
        # Predict on mesh
        Z = classifier.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)
        
        # Plot
        ax.contourf(xx, yy, Z, alpha=0.4, cmap='coolwarm')
        ax.contour(xx, yy, Z, colors='black', linewidths=0.5, alpha=0.5)
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', 
                   edgecolors='black', linewidth=0.5, s=40)
        
        accuracy = result['accuracy']
        ax.set_title(f"{result['name']}\nAccuracy: {accuracy:.2%}", 
                     fontsize=12, fontweight='bold')
        ax.set_xlabel('Feature 1')
        ax.set_ylabel('Feature 2')
    
    # Hide unused subplots
    for idx in range(len(valid_results), len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    return fig


def plot_accuracy_comparison(
    results: Dict,
    figsize: Tuple[int, int] = (10, 6)
) -> plt.Figure:
    """
    Bar chart comparing classifier accuracies.
    
    Args:
        results: Dictionary from compare_quantum_classical()
        figsize: Figure size
        
    Returns:
        matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    names = []
    accuracies = []
    colors = []
    
    color_map = {
        'quantum': '#9B59B6',  # Purple for quantum
        'classical': '#3498DB'  # Blue for classical
    }
    
    for key, result in results.items():
        if result.get('accuracy') is not None:
            names.append(result['name'])
            accuracies.append(result['accuracy'])
            colors.append(color_map['quantum'] if 'quantum' in key.lower() 
                         else color_map['classical'])
    
    bars = ax.bar(names, accuracies, color=colors, edgecolor='black', linewidth=1.2)
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc:.2%}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title('Classifier Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1.15)
    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
    
    # Rotate x labels if needed
    plt.xticks(rotation=15, ha='right')
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=color_map['quantum'], label='Quantum Kernel'),
        Patch(facecolor=color_map['classical'], label='Classical Kernel')
    ]
    ax.legend(handles=legend_elements, loc='upper right')
    
    plt.tight_layout()
    return fig


def plot_kernel_matrix(
    kernel_matrix: np.ndarray,
    title: str = "Quantum Kernel Matrix",
    figsize: Tuple[int, int] = (8, 7)
) -> plt.Figure:
    """
    Plot a kernel matrix as a heatmap.
    
    The kernel matrix K[i,j] shows the similarity between
    data points i and j in the feature space.
    
    Args:
        kernel_matrix: Square kernel matrix
        title: Plot title
        figsize: Figure size
        
    Returns:
        matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    sns.heatmap(
        kernel_matrix,
        cmap='viridis',
        square=True,
        cbar_kws={'label': 'Kernel Value K(x_i, x_j)'},
        ax=ax
    )
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Sample Index', fontsize=12)
    ax.set_ylabel('Sample Index', fontsize=12)
    
    plt.tight_layout()
    return fig


def plot_stock_classification(
    df,
    predictions: np.ndarray,
    figsize: Tuple[int, int] = (12, 8)
) -> plt.Figure:
    """
    Plot stock classification results.
    
    Args:
        df: DataFrame with stock data
        predictions: Predicted labels
        figsize: Figure size
        
    Returns:
        matplotlib Figure
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Left plot: Feature space
    ax1 = axes[0]
    colors = ['red' if p == 0 else 'green' for p in predictions]
    
    scatter = ax1.scatter(
        df['volatility'], 
        df['momentum'],
        c=colors,
        s=100,
        edgecolors='black',
        linewidth=1
    )
    
    # Add ticker labels
    for idx, row in df.iterrows():
        ax1.annotate(
            row['ticker'],
            (row['volatility'], row['momentum']),
            xytext=(5, 5),
            textcoords='offset points',
            fontsize=8
        )
    
    ax1.set_xlabel('Volatility (Risk)', fontsize=12)
    ax1.set_ylabel('Momentum (Return)', fontsize=12)
    ax1.set_title('Stock Classification by Quantum Kernel', fontsize=14, fontweight='bold')
    ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='green', label='Buy'),
        Patch(facecolor='red', label='Avoid')
    ]
    ax1.legend(handles=legend_elements, loc='upper left')
    
    # Right plot: Summary
    ax2 = axes[1]
    buy_count = sum(predictions == 1)
    avoid_count = sum(predictions == 0)
    
    bars = ax2.bar(['Buy', 'Avoid'], [buy_count, avoid_count], 
                   color=['green', 'red'], edgecolor='black')
    ax2.set_ylabel('Number of Stocks', fontsize=12)
    ax2.set_title('Portfolio Recommendation Summary', fontsize=14, fontweight='bold')
    
    for bar, count in zip(bars, [buy_count, avoid_count]):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                str(count), ha='center', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    return fig


def fig_to_base64(fig: plt.Figure) -> str:
    """Convert matplotlib figure to base64 string for web display."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)
    return base64.b64encode(buf.getvalue()).decode('utf-8')


if __name__ == "__main__":
    # Test visualizations
    from src.data_generator import generate_moons_dataset
    
    X, y = generate_moons_dataset(n_samples=100)
    
    fig = plot_dataset(X, y, title="Moons Dataset")
    plt.savefig('results/plots/test_dataset.png', dpi=150)
    plt.close()
    
    print("Test plot saved to results/plots/test_dataset.png")
