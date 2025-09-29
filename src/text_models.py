"""
Text Models Module

This module contains classes and functions for training and evaluating
text data classification models.
"""

from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import warnings

warnings.filterwarnings('ignore')


class TextClassifier:
    """Class for text classification using various algorithms."""
    
    def __init__(self, model_type='multinomial_nb', **kwargs):
        """
        Initialize the text classifier.
        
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
        if self.model_type == 'multinomial_nb':
            alpha = self.kwargs.get('alpha', 0.3)
            self.model = MultinomialNB(alpha=alpha)
        
        elif self.model_type == 'svc':
            C = self.kwargs.get('C', 1.0)
            kernel = self.kwargs.get('kernel', 'rbf')
            self.model = SVC(C=C, kernel=kernel)
        
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def train(self, X_train, y_train):
        """
        Train the text classifier.
        
        Args:
            X_train: Training features (TF-IDF matrix)
            y_train: Training labels
        """
        # Handle y_train format
        y_train_flat = y_train.values.ravel() if hasattr(y_train, 'values') else y_train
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
        y_train_flat = y_train.values.ravel() if hasattr(y_train, 'values') else y_train
        y_test_flat = y_test.values.ravel() if hasattr(y_test, 'values') else y_test
        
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
        
        algorithm_name = self.model_type.replace('_', ' ').title()
        if self.model_type == 'multinomial_nb':
            algorithm_name = 'Multinomial Naive Bayes'
        elif self.model_type == 'svc':
            algorithm_name = 'Support Vector Classifier'
        
        return {
            'Algorithm': algorithm_name,
            'Data': 'cover.csv',
            'Hyperparameters': param_str,
            'Test Accuracy': round(results['test_accuracy'], 3),
            'Weighted f1': round(results['f1_score'], 3)
        }


def train_text_models(X_train_tfidf, X_test_tfidf, y_train, y_test):
    """
    Train text classification models and return results.
    
    Args:
        X_train_tfidf: Training TF-IDF features
        X_test_tfidf: Test TF-IDF features
        y_train: Training labels
        y_test: Test labels
        
    Returns:
        dict: Dictionary of trained models and their results
    """
    models_config = [
        ('multinomial_nb', {'alpha': 0.3}),
        ('svc', {'C': 1.0, 'kernel': 'rbf'})
    ]
    
    results = {}
    
    for model_type, params in models_config:
        print(f"\nTraining {model_type.replace('_', ' ').title()}...")
        
        classifier = TextClassifier(model_type=model_type, **params)
        classifier.train(X_train_tfidf, y_train)
        
        # Evaluate and print results
        evaluation = classifier.evaluate(X_train_tfidf, X_test_tfidf, y_train, y_test)
        print(f"Train accuracy: {evaluation['train_accuracy']:.3f}")
        print(f"Test accuracy: {evaluation['test_accuracy']:.3f}")
        print(f"Weighted F1-score: {evaluation['f1_score']:.3f}")
        
        results[model_type] = {
            'classifier': classifier,
            'evaluation': evaluation
        }
    
    return results


def display_text_results(classifier, X_train, X_test, y_train, y_test):
    """
    Display detailed results for a text classifier.
    
    Args:
        classifier: Trained TextClassifier instance
        X_train: Training features
        X_test: Test features
        y_train: Training labels
        y_test: Test labels
    """
    results = classifier.evaluate(X_train, X_test, y_train, y_test)
    
    print(f"\n=== {classifier.model_type.replace('_', ' ').title()} Results ===")
    print(f"Training accuracy: {results['train_accuracy']:.3f}")
    print(f"Test accuracy: {results['test_accuracy']:.3f}")
    print(f"Weighted F1-score: {results['f1_score']:.3f}")
    print(f"Confusion Matrix:\n{results['confusion_matrix']}")