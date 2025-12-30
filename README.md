# ⚛️ Quantum Machine Learning for Portfolio Optimization

Explore the power of **Quantum Kernels** by classifying non-linearly separable datasets, with applications to portfolio stock classification.

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![Qiskit](https://img.shields.io/badge/Qiskit-1.2-6929C4.svg)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B.svg)

## 🎯 Project Overview

This project demonstrates **quantum advantage** in machine learning by using quantum kernels to classify data that is challenging for classical methods.

### What You'll Learn

1. **Quantum Feature Maps**: How to encode classical data into quantum states
2. **Quantum Kernels**: Measuring similarity in exponentially large Hilbert space
3. **QSVC**: Quantum Support Vector Classification
4. **Comparison**: Benchmarking quantum vs classical kernel methods

## 🧠 The Theory

### The Classification Challenge

Some datasets are **non-linearly separable** - you can't draw a straight line to separate classes:

```
Classical Linear: ❌ Cannot separate moons/circles
Kernel Methods:   ✅ Map to higher dimensions where data IS separable
```

### What is a Kernel?

A kernel function `K(x_i, x_j)` measures **similarity** between data points. The "kernel trick" lets us compute this similarity in a high-dimensional space without explicitly transforming the data.

### Quantum Kernels

A **quantum kernel** uses quantum circuits to map data to **Hilbert space**:

```
K(x_i, x_j) = |⟨φ(x_i)|φ(x_j)⟩|²
```

Where `|φ(x)⟩` is the quantum state prepared by encoding classical data `x`.

**Why Quantum?**
- Classical: Maps to polynomial-dimension space (e.g., 10D, 100D)
- Quantum: Maps to **2^n dimensional** Hilbert space (exponentially larger!)

This exponentially large feature space can capture complex patterns.

### ZZFeatureMap

The **ZZFeatureMap** encodes data using:

1. **Hadamard gates** → Create superposition
2. **Phase rotations** → Encode data as angles
3. **ZZ entanglement** → Create quantum correlations

```
     ┌───┐┌─────────────┐                      
q_0: ┤ H ├┤ P(2.0*x[0]) ├──■─────────────────
     ├───┤├─────────────┤┌─┴─┐┌─────────────┐
q_1: ┤ H ├┤ P(2.0*x[1]) ├┤ X ├┤ P(2*x[0]*x[1]) ├
     └───┘└─────────────┘└───┘└─────────────┘
```

The entanglement (ZZ gates) is key - it creates correlations that help model non-linear relationships.

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Quantum ML Pipeline                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Classical Data    Quantum Feature Map    Quantum Kernel        │
│  ┌──────────┐     ┌──────────────────┐   ┌───────────────┐     │
│  │ [x₁, x₂] │────▶│   ZZFeatureMap   │──▶│ K(xᵢ, xⱼ)    │     │
│  └──────────┘     │   |φ(x)⟩         │   │ Similarity    │     │
│                   └──────────────────┘   └───────────────┘     │
│                                                 │               │
│                                                 ▼               │
│                                          ┌───────────────┐     │
│                                          │     SVM       │     │
│                                          │  Classifier   │     │
│                                          └───────────────┘     │
│                                                 │               │
│                                                 ▼               │
│                                          ┌───────────────┐     │
│                                          │  Prediction   │     │
│                                          │  (Buy/Avoid)  │     │
│                                          └───────────────┘     │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| **Quantum Framework** | Qiskit 1.2 | IBM's quantum computing SDK |
| **Quantum ML** | qiskit-machine-learning | Quantum kernel & QSVC |
| **Classical ML** | scikit-learn | Baseline SVM classifiers |
| **Visualization** | matplotlib, seaborn | Decision boundaries, charts |
| **UI** | Streamlit | Interactive demo |
| **Container** | Docker | Reproducible deployment |

## 📁 Project Structure

```
quantum-ml-portfolio/
├── README.md
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── app.py                      # Streamlit application
├── src/
│   ├── __init__.py
│   ├── config.py               # Configuration settings
│   ├── data_generator.py       # Synthetic & stock datasets
│   ├── quantum_kernel.py       # Quantum kernel implementation
│   └── visualization.py        # Plotting functions
├── notebooks/
│   └── quantum_kernel_tutorial.ipynb
└── results/
    └── plots/
```

## 🚀 Quick Start

### Option 1: Docker (Recommended)

```bash
# Clone the repository
git clone https://github.com/CieloQuantumAI/Quantum-ML-Portfolio-Optimization.git
cd Quantum-ML-Portfolio-Optimization

# Run with Docker
docker-compose up --build

# Open http://localhost:8501
```

### Option 2: Local Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

## 📊 Datasets

### 1. Moons Dataset
Two interleaving half circles - classic non-linear classification challenge.

### 2. Circles Dataset
Two concentric circles - requires understanding radial patterns.

### 3. Blobs Dataset
Gaussian clusters - linearly separable baseline.

### 4. Stocks Dataset
Real stock features (volatility, momentum) for portfolio classification:
- **Buy (1)**: Good momentum, acceptable risk
- **Avoid (0)**: Poor momentum or excessive risk

## 📈 Results

### Typical Performance on Moons Dataset

| Classifier | Accuracy |
|------------|----------|
| Quantum (ZZ Kernel) | **95-98%** |
| Classical (RBF Kernel) | 92-96% |
| Classical (Polynomial) | 88-92% |
| Classical (Linear) | 75-85% |

The quantum kernel often matches or exceeds classical RBF performance, demonstrating quantum feature spaces can capture complex patterns.

### Decision Boundaries

```
┌─────────────────────┬─────────────────────┐
│   Linear Kernel     │    Quantum Kernel   │
│   (Cannot separate) │   (Clean boundary)  │
│         ❌          │          ✅         │
└─────────────────────┴─────────────────────┘
```

## 🔬 Key Concepts Demonstrated

1. **Quantum Feature Maps**: ZZFeatureMap encodes classical data into quantum states
2. **Quantum Kernels**: Compute similarity in Hilbert space
3. **Entanglement for ML**: ZZ gates create correlations that model non-linearity
4. **Hybrid Quantum-Classical**: Quantum kernel + classical SVM optimizer
5. **Benchmarking**: Fair comparison with classical kernel methods

## 🎓 Learning Resources

- [Qiskit Textbook - Quantum Machine Learning](https://qiskit.org/learn/course/machine-learning-course)
- [Quantum Kernel Methods Paper](https://arxiv.org/abs/1906.10155)
- [ZZFeatureMap Documentation](https://qiskit.org/documentation/stubs/qiskit.circuit.library.ZZFeatureMap.html)

## ⚠️ Limitations & Honest Assessment

**Current Quantum Advantage:**
- For small datasets (< 100 samples), quantum kernels often match but don't dramatically exceed classical RBF kernels
- Real quantum advantage emerges with specific problem structures
- This demo uses quantum simulators, not real quantum hardware

**Why This Project Still Matters:**
- Demonstrates understanding of quantum ML concepts
- Shows ability to implement and benchmark quantum algorithms
- Practical skill with Qiskit and quantum circuits
- Foundation for future quantum advantage problems

## 🚧 Future Enhancements

- [ ] Add more feature maps (PauliFeatureMap, custom)
- [ ] Implement Variational Quantum Classifier (VQC)
- [ ] Connect to real IBM Quantum hardware
- [ ] Add more financial features for portfolio optimization
- [ ] Implement quantum kernel training (parameter optimization)

## 📝 License

MIT License - see [LICENSE](LICENSE) for details.

## 👤 Author

**Cielo Bryant**
- QBronze Certified (Quantum Computing)
- LinkedIn: [cielo-bryant](https://linkedin.com/in/cielo-bryant)
- GitHub: [CieloQuantumAI](https://github.com/CieloQuantumAI)

---

*Demonstrating the intersection of quantum computing and machine learning for practical applications.*

![Project Screenshot](./Assets/Demo1.png)
![Project Screenshot](./Assets/Demo2.png)
![Project Screenshot](./Assets/Demo3.png)
![Project Screenshot](./Assets/Demo4.png)
