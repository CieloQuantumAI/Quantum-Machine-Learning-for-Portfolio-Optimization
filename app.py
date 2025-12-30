"""
Quantum Machine Learning for Portfolio Optimization - Streamlit App

Interactive demo showing quantum kernel classification vs classical methods.
"""
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import time

from src.data_generator import (
    get_dataset, 
    train_test_split_quantum,
    generate_stock_dataset
)
from src.quantum_kernel import (
    QuantumKernelClassifier,
    compare_quantum_classical
)
from src.visualization import (
    plot_dataset,
    plot_comparison_boundaries,
    plot_accuracy_comparison,
    plot_kernel_matrix,
    plot_stock_classification
)
from src.config import DATASETS, N_QUBITS, REPS

# Page configuration
st.set_page_config(
    page_title="Quantum ML Portfolio Optimizer",
    page_icon="⚛️",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .quantum-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        margin-bottom: 20px;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
    }
    .quantum-badge {
        background-color: #9B59B6;
        color: white;
        padding: 5px 10px;
        border-radius: 15px;
        font-size: 12px;
    }
    .classical-badge {
        background-color: #3498DB;
        color: white;
        padding: 5px 10px;
        border-radius: 15px;
        font-size: 12px;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown("""
<div class="quantum-header">
    <h1>⚛️ Quantum Machine Learning for Portfolio Optimization</h1>
    <p>Explore the power of Quantum Kernels for classifying non-linearly separable data</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("🎛️ Configuration")
    
    # Dataset selection
    dataset_name = st.selectbox(
        "Select Dataset",
        options=list(DATASETS.keys()),
        format_func=lambda x: f"{x.title()}: {DATASETS[x]}"
    )
    
    # Number of samples
    n_samples = st.slider(
        "Number of Samples",
        min_value=30,
        max_value=150,
        value=80,
        step=10,
        help="More samples = better accuracy but slower quantum simulation"
    )
    
    st.divider()
    
    st.header("⚙️ Quantum Settings")
    
    n_qubits = st.slider(
        "Number of Qubits",
        min_value=2,
        max_value=4,
        value=2,
        help="Matches feature dimensions. More qubits = larger Hilbert space"
    )
    
    reps = st.slider(
        "Feature Map Repetitions",
        min_value=1,
        max_value=3,
        value=2,
        help="More reps = more expressive feature map but slower"
    )
    
    st.divider()
    
    st.header("📚 Theory")
    
    with st.expander("What is a Quantum Kernel?"):
        st.markdown("""
        A **quantum kernel** measures similarity between data points 
        in quantum Hilbert space:
        
        $$K(x_i, x_j) = |\\langle\\phi(x_i)|\\phi(x_j)\\rangle|^2$$
        
        Where $|\\phi(x)\\rangle$ is the quantum state prepared by 
        encoding classical data $x$ into a quantum circuit.
        
        **Advantage:** The quantum Hilbert space has $2^n$ dimensions,
        potentially capturing complex patterns that classical kernels miss.
        """)
    
    with st.expander("What is ZZFeatureMap?"):
        st.markdown("""
        The **ZZFeatureMap** encodes classical data as:
        
        1. **Hadamard gates** create superposition
        2. **Rotation gates** encode data as angles
        3. **ZZ gates** create entanglement between qubits
        
        The entanglement is key - it creates correlations that help
        capture non-linear patterns in the data.
        """)

# Main content
col1, col2 = st.columns([1, 1])

with col1:
    st.header("📊 Dataset")
    
    # Generate data
    if dataset_name == "stocks":
        X, y, stock_df = generate_stock_dataset()
        st.dataframe(stock_df[['ticker', 'volatility', 'momentum', 'label']], height=200)
    else:
        X, y = get_dataset(dataset_name, n_samples=n_samples)
        stock_df = None
    
    # Plot dataset
    fig_data = plot_dataset(X, y, title=f"{dataset_name.title()} Dataset")
    st.pyplot(fig_data)
    plt.close()
    
    st.caption(f"Samples: {len(X)} | Features: {X.shape[1]} | Classes: {len(np.unique(y))}")

with col2:
    st.header("🔬 Quantum Circuit Preview")
    
    # Show the quantum circuit structure (without creating full classifier)
    from qiskit.circuit.library import ZZFeatureMap
    
    preview_feature_map = ZZFeatureMap(
        feature_dimension=n_qubits,
        reps=reps,
        entanglement='full'
    )
    circuit_text = preview_feature_map.draw(output='text').__str__()
    
    st.code(circuit_text, language=None)
    
    st.markdown("""
    **Circuit Explanation:**
    - `H` = Hadamard gate (creates superposition)
    - `P(x)` = Phase gate (encodes data)
    - `cx` = CNOT gate (creates entanglement)
    """)

st.divider()

# Run Classification
st.header("🚀 Run Classification")

if st.button("Train & Compare Classifiers", type="primary", use_container_width=True):
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split_quantum(X, y)
    
    st.info(f"Training set: {len(X_train)} samples | Test set: {len(X_test)} samples")
    
    # Progress
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Train classifiers
    status_text.text("Training Quantum SVC (this may take a moment)...")
    progress_bar.progress(10)
    
    with st.spinner("Running quantum simulation..."):
        results = compare_quantum_classical(
            X_train, y_train, X_test, y_test,
            n_qubits=n_qubits
        )
    
    progress_bar.progress(100)
    status_text.text("Training complete!")
    time.sleep(0.5)
    status_text.empty()
    progress_bar.empty()
    
    # Display results
    st.success("✅ Classification Complete!")
    
    # Metrics row
    st.subheader("📈 Accuracy Comparison")
    
    metric_cols = st.columns(len(results))
    for col, (key, result) in zip(metric_cols, results.items()):
        with col:
            acc = result.get('accuracy')
            if acc is not None:
                badge_class = "quantum-badge" if "quantum" in key else "classical-badge"
                st.markdown(f"""
                <div class="metric-card">
                    <span class="{badge_class}">{'Quantum' if 'quantum' in key else 'Classical'}</span>
                    <h2>{acc:.1%}</h2>
                    <p>{result['name'].split('(')[1].replace(')', '') if '(' in result['name'] else result['name']}</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.warning(f"{result['name']}: Error")
    
    # Plots
    st.subheader("📊 Visualizations")
    
    tab1, tab2, tab3 = st.tabs(["Decision Boundaries", "Accuracy Chart", "Kernel Matrix"])
    
    with tab1:
        fig_boundaries = plot_comparison_boundaries(results, X_test, y_test)
        st.pyplot(fig_boundaries)
        plt.close()
    
    with tab2:
        fig_accuracy = plot_accuracy_comparison(results)
        st.pyplot(fig_accuracy)
        plt.close()
    
    with tab3:
        # Compute and show kernel matrix
        try:
            if 'quantum_zz' in results and results['quantum_zz'].get('classifier'):
                kernel_matrix = results['quantum_zz']['classifier'].compute_kernel_matrix(X_train[:20])
                fig_kernel = plot_kernel_matrix(kernel_matrix, "Quantum Kernel Matrix (First 20 Samples)")
                st.pyplot(fig_kernel)
                plt.close()
                
                st.markdown("""
                **Interpreting the Kernel Matrix:**
                - Diagonal elements are always 1 (self-similarity)
                - Off-diagonal values show similarity between data points
                - Higher values (yellow) = more similar in quantum feature space
                """)
        except Exception as e:
            st.warning(f"Could not compute kernel matrix: {e}")
    
    # Stock-specific visualization
    if dataset_name == "stocks" and stock_df is not None:
        st.subheader("📈 Portfolio Recommendations")
        
        # Get quantum predictions for all stocks
        if 'quantum_zz' in results and results['quantum_zz'].get('classifier'):
            qk_classifier = results['quantum_zz']['classifier']
            all_predictions = qk_classifier.predict(X)
            
            fig_stocks = plot_stock_classification(stock_df, all_predictions)
            st.pyplot(fig_stocks)
            plt.close()
            
            # Show recommendations table
            stock_df['Recommendation'] = ['🟢 Buy' if p == 1 else '🔴 Avoid' for p in all_predictions]
            st.dataframe(
                stock_df[['ticker', 'volatility', 'momentum', 'Recommendation']].sort_values('Recommendation'),
                hide_index=True
            )

# Footer
st.divider()
st.markdown("""
<div style='text-align: center; color: gray; padding: 20px;'>
    <strong>Tech Stack:</strong> Qiskit • scikit-learn • Streamlit • Docker<br>
    Built by <a href='https://linkedin.com/in/cielo-bryant'>Cielo Bryant</a> | 
    <a href='https://github.com/CieloQuantumAI'>GitHub</a><br><br>
    <em>Demonstrating quantum advantage in machine learning classification</em>
</div>
""", unsafe_allow_html=True)
