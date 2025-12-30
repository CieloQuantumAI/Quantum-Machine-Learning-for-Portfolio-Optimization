"""
Quantum Kernel Implementation using Qiskit

This module implements Quantum Kernel methods for classification:
1. ZZFeatureMap - Encodes classical data into quantum states
2. Quantum Kernel - Computes kernel matrix using quantum circuits
3. QSVC - Quantum Support Vector Classifier

Compatible with Qiskit 1.x and qiskit-machine-learning 0.7+
"""
import numpy as np
from typing import Tuple, Optional, Dict, List
import warnings

# Qiskit imports
from qiskit import QuantumCircuit
from qiskit.circuit.library import ZZFeatureMap, ZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.algorithms import QSVC

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

from src.config import N_QUBITS, REPS, RANDOM_SEED


class QuantumKernelClassifier:
    """
    Quantum Kernel-based classifier using Qiskit.
    
    This class implements:
    1. Quantum feature map (ZZFeatureMap)
    2. Quantum kernel computation
    3. SVM classification using quantum kernel
    
    Attributes:
        n_qubits: Number of qubits (should match feature dimension)
        reps: Number of repetitions in the feature map
        feature_map: The quantum circuit for encoding data
        kernel: The quantum kernel object
        classifier: The QSVC classifier
    """
    
    def __init__(
        self,
        n_qubits: int = N_QUBITS,
        reps: int = REPS,
        feature_map_type: str = "zz"
    ):
        """
        Initialize the Quantum Kernel Classifier.
        
        Args:
            n_qubits: Number of qubits (matches feature dimensions)
            reps: Number of repetitions in feature map circuit
            feature_map_type: Type of feature map ('zz' or 'z')
        """
        self.n_qubits = n_qubits
        self.reps = reps
        self.feature_map_type = feature_map_type
        
        # Create feature map
        self.feature_map = self._create_feature_map()
        
        # Create quantum kernel (compatible with Qiskit 1.x)
        self.kernel = FidelityQuantumKernel(feature_map=self.feature_map)
        
        # Create classifier (will be trained later)
        self.classifier = None
        
        # Store training data for kernel matrix computation
        self._X_train = None
        
    def _create_feature_map(self) -> QuantumCircuit:
        """
        Create the quantum feature map circuit.
        
        ZZFeatureMap:
        - Applies Hadamard gates to create superposition
        - Encodes data as rotation angles
        - Creates entanglement between qubits using ZZ gates
        - This entanglement is key for capturing non-linear patterns
        
        Returns:
            QuantumCircuit: The feature map circuit
        """
        if self.feature_map_type == "zz":
            # ZZFeatureMap creates entanglement - better for non-linear data
            feature_map = ZZFeatureMap(
                feature_dimension=self.n_qubits,
                reps=self.reps,
                entanglement='full'
            )
        else:
            # ZFeatureMap - no entanglement, simpler
            feature_map = ZFeatureMap(
                feature_dimension=self.n_qubits,
                reps=self.reps
            )
        
        return feature_map
    
    def get_circuit_diagram(self) -> str:
        """Get a text representation of the feature map circuit."""
        return self.feature_map.draw(output='text').__str__()
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> 'QuantumKernelClassifier':
        """
        Train the quantum kernel classifier.
        
        Args:
            X_train: Training features (n_samples, n_features)
            y_train: Training labels
            
        Returns:
            self: Fitted classifier
        """
        self._X_train = X_train
        
        # Create and train QSVC
        self.classifier = QSVC(quantum_kernel=self.kernel)
        self.classifier.fit(X_train, y_train)
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict labels for new data.
        
        Args:
            X: Features to predict (n_samples, n_features)
            
        Returns:
            Predicted labels
        """
        if self.classifier is None:
            raise ValueError("Classifier not fitted. Call fit() first.")
        
        return self.classifier.predict(X)
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Calculate accuracy score.
        
        Args:
            X: Test features
            y: True labels
            
        Returns:
            Accuracy score
        """
        predictions = self.predict(X)
        return accuracy_score(y, predictions)
    
    def compute_kernel_matrix(
        self, 
        X1: np.ndarray, 
        X2: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Compute the quantum kernel matrix.
        
        The kernel matrix K[i,j] = |⟨φ(x_i)|φ(x_j)⟩|²
        measures quantum state overlap.
        
        Args:
            X1: First set of data points
            X2: Second set (if None, computes K(X1, X1))
            
        Returns:
            Kernel matrix
        """
        if X2 is None:
            return self.kernel.evaluate(X1)
        else:
            return self.kernel.evaluate(X1, X2)
    
    def get_classification_report(
        self, 
        X_test: np.ndarray, 
        y_test: np.ndarray
    ) -> Dict:
        """
        Get detailed classification metrics.
        
        Returns:
            Dictionary with accuracy and classification report
        """
        y_pred = self.predict(X_test)
        
        return {
            'accuracy': accuracy_score(y_test, y_pred),
            'report': classification_report(y_test, y_pred, output_dict=True),
            'predictions': y_pred
        }


def compare_quantum_classical(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_qubits: int = N_QUBITS
) -> Dict:
    """
    Compare quantum kernel vs classical kernels.
    
    Trains and evaluates:
    1. Quantum SVC with ZZFeatureMap
    2. Classical SVC with RBF kernel
    3. Classical SVC with Linear kernel
    4. Classical SVC with Polynomial kernel
    
    Args:
        X_train, y_train: Training data
        X_test, y_test: Test data
        n_qubits: Number of qubits for quantum kernel
        
    Returns:
        Dictionary with results for each method
    """
    results = {}
    
    # 1. Quantum Kernel (ZZFeatureMap)
    print("Training Quantum SVC...")
    try:
        qk_classifier = QuantumKernelClassifier(n_qubits=n_qubits, reps=2)
        qk_classifier.fit(X_train, y_train)
        qk_accuracy = qk_classifier.score(X_test, y_test)
        qk_predictions = qk_classifier.predict(X_test)
        
        results['quantum_zz'] = {
            'name': 'Quantum (ZZ Kernel)',
            'accuracy': qk_accuracy,
            'predictions': qk_predictions,
            'classifier': qk_classifier
        }
        print(f"  Quantum ZZ Accuracy: {qk_accuracy:.4f}")
    except Exception as e:
        warnings.warn(f"Quantum kernel failed: {e}")
        results['quantum_zz'] = {'name': 'Quantum (ZZ Kernel)', 'accuracy': None, 'error': str(e)}
    
    # 2. Classical RBF Kernel
    print("Training Classical SVC (RBF)...")
    rbf_classifier = SVC(kernel='rbf', random_state=RANDOM_SEED)
    rbf_classifier.fit(X_train, y_train)
    rbf_accuracy = rbf_classifier.score(X_test, y_test)
    
    results['classical_rbf'] = {
        'name': 'Classical (RBF Kernel)',
        'accuracy': rbf_accuracy,
        'predictions': rbf_classifier.predict(X_test),
        'classifier': rbf_classifier
    }
    print(f"  Classical RBF Accuracy: {rbf_accuracy:.4f}")
    
    # 3. Classical Linear Kernel
    print("Training Classical SVC (Linear)...")
    linear_classifier = SVC(kernel='linear', random_state=RANDOM_SEED)
    linear_classifier.fit(X_train, y_train)
    linear_accuracy = linear_classifier.score(X_test, y_test)
    
    results['classical_linear'] = {
        'name': 'Classical (Linear Kernel)',
        'accuracy': linear_accuracy,
        'predictions': linear_classifier.predict(X_test),
        'classifier': linear_classifier
    }
    print(f"  Classical Linear Accuracy: {linear_accuracy:.4f}")
    
    # 4. Classical Polynomial Kernel
    print("Training Classical SVC (Polynomial)...")
    poly_classifier = SVC(kernel='poly', degree=3, random_state=RANDOM_SEED)
    poly_classifier.fit(X_train, y_train)
    poly_accuracy = poly_classifier.score(X_test, y_test)
    
    results['classical_poly'] = {
        'name': 'Classical (Polynomial Kernel)',
        'accuracy': poly_accuracy,
        'predictions': poly_classifier.predict(X_test),
        'classifier': poly_classifier
    }
    print(f"  Classical Polynomial Accuracy: {poly_accuracy:.4f}")
    
    return results


if __name__ == "__main__":
    # Quick test
    from src.data_generator import generate_moons_dataset, train_test_split_quantum
    
    print("Testing Quantum Kernel Classifier...")
    
    # Generate data
    X, y = generate_moons_dataset(n_samples=50)
    X_train, X_test, y_train, y_test = train_test_split_quantum(X, y)
    
    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    # Create and train quantum classifier
    qkc = QuantumKernelClassifier(n_qubits=2, reps=2)
    
    print("\nQuantum Circuit:")
    print(qkc.get_circuit_diagram())
    
    print("\nTraining...")
    qkc.fit(X_train, y_train)
    
    print("\nResults:")
    accuracy = qkc.score(X_test, y_test)
    print(f"Quantum Kernel Accuracy: {accuracy:.4f}")
