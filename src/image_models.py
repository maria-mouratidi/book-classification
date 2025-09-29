"""
Image Models Module

This module contains classes and functions for training and evaluating
image data classification models.
"""

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np
import warnings

warnings.filterwarnings('ignore')


class ImageClassifier:
    """Class for image classification using various algorithms."""
    
    def __init__(self, model_type='svc', **kwargs):
        """
        Initialize the image classifier.
        
        Args:
            model_type (str): Type of model to use
            **kwargs: Additional model parameters
        """
        self.model_type = model_type
        self.model = None
        self.kwargs = kwargs
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the model based on type."""
        if self.model_type == 'svc':
            C = self.kwargs.get('C', 100)
            gamma = self.kwargs.get('gamma', 0.01)
            kernel = self.kwargs.get('kernel', 'rbf')
            self.model = SVC(C=C, gamma=gamma, kernel=kernel)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def train(self, X_train, y_train):
        """
        Train the image classifier.
        
        Args:
            X_train: Training features (PCA-transformed)
            y_train: Training labels
        """
        # Handle y_train format
        y_train_flat = y_train.ravel() if hasattr(y_train, 'ravel') else y_train
        self.model.fit(X_train, y_train_flat)
    
    def predict(self, X):
        """Make predictions on new data."""
        if self.model is None:
            raise ValueError("Model has not been initialized.")
        return self.model.predict(X)
    
    def evaluate(self, X_train, X_test, y_train, y_test):
        """
        Evaluate the model on both training and test data.
        
        Args:
            X_train: Training features
            X_test: Test features
            y_train: Training labels
            y_test: Test labels
            
        Returns:
            dict: Dictionary containing evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet.")
        
        # Make predictions
        y_train_pred = self.predict(X_train)
        y_test_pred = self.predict(X_test)
        
        # Handle label formats
        y_train_flat = y_train.ravel() if hasattr(y_train, 'ravel') else y_train
        y_test_flat = y_test.ravel() if hasattr(y_test, 'ravel') else y_test
        
        # Calculate metrics
        train_accuracy = accuracy_score(y_train_flat, y_train_pred)
        test_accuracy = accuracy_score(y_test_flat, y_test_pred)
        f1 = f1_score(y_test_flat, y_test_pred, average='weighted')
        cm = confusion_matrix(y_test_flat, y_test_pred)
        
        return {
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'f1_score': f1,
            'confusion_matrix': cm
        }
    
    def get_results_summary(self, X_train, X_test, y_train, y_test):
        """
        Get a formatted summary of results.
        
        Args:
            X_train: Training features
            X_test: Test features
            y_train: Training labels
            y_test: Test labels
            
        Returns:
            dict: Summary of results for DataFrame creation
        """
        results = self.evaluate(X_train, X_test, y_train, y_test)
        
        # Format hyperparameters as string
        param_str = ', '.join([f"{k}: {v}" for k, v in self.kwargs.items()])
        if not param_str:
            param_str = "default"
        
        algorithm_name = 'Support Vector Machine'
        
        return {
            'Algorithm': algorithm_name,
            'Data': 'cover.npz',
            'Hyperparameters': param_str,
            'Test Accuracy': round(results['test_accuracy'], 3),
            'Weighted f1': round(results['f1_score'], 3)
        }


def display_sample_images(X_train, y_train, figsize=(5, 2)):
    """
    Display sample images from each class.
    
    Args:
        X_train: Training image data (flattened)
        y_train: Training labels
        figsize: Figure size for the plot
    """
    # Get unique labels
    unique_labels = np.unique(y_train)
    n_classes = len(unique_labels)
    
    # Create subplots
    fig, axes = plt.subplots(1, n_classes, figsize=figsize,
                           subplot_kw={'xticks': (), 'yticks': ()})
    
    if n_classes == 1:
        axes = [axes]
    
    # Find one sample from each class
    sample_images = []
    sample_indices = []
    
    for label in unique_labels:
        # Find first occurrence of this label
        indices = np.where(y_train == label)[0]
        if len(indices) > 0:
            sample_indices.append(indices[0])
            # Reshape image (assuming 50x50x3)
            img = np.reshape(X_train[indices[0]], (50, 50, 3))
            sample_images.append(img)
    
    # Plot images
    for ax, img, label in zip(axes, sample_images, unique_labels):
        ax.imshow(img)
        ax.set_title(f'Label = {label}')
    
    plt.tight_layout()
    plt.show()


def train_image_model(X_train_pca, X_test_pca, y_train, y_test):
    """
    Train image classification model and return results.
    
    Args:
        X_train_pca: Training PCA features
        X_test_pca: Test PCA features
        y_train: Training labels
        y_test: Test labels
        
    Returns:
        dict: Dictionary containing trained model and results
    """
    print("Training Support Vector Machine for image classification...")
    
    # Initialize and train classifier
    classifier = ImageClassifier(model_type='svc', C=100, gamma=0.01)
    classifier.train(X_train_pca, y_train)
    
    # Evaluate and print results
    evaluation = classifier.evaluate(X_train_pca, X_test_pca, y_train, y_test)
    print(f"Train accuracy: {evaluation['train_accuracy']:.3f}")
    print(f"Test accuracy: {evaluation['test_accuracy']:.3f}")
    print(f"Weighted F1-score: {evaluation['f1_score']:.3f}")
    
    return {
        'classifier': classifier,
        'evaluation': evaluation
    }


def display_image_results(classifier, X_train, X_test, y_train, y_test):
    """
    Display detailed results for an image classifier.
    
    Args:
        classifier: Trained ImageClassifier instance
        X_train: Training features
        X_test: Test features
        y_train: Training labels
        y_test: Test labels
    """
    results = classifier.evaluate(X_train, X_test, y_train, y_test)
    
    print(f"\n=== Image Classification Results ===")
    print(f"Training accuracy: {results['train_accuracy']:.3f}")
    print(f"Test accuracy: {results['test_accuracy']:.3f}")
    print(f"Weighted F1-score: {results['f1_score']:.3f}")
    print(f"Confusion Matrix:\n{results['confusion_matrix']}")