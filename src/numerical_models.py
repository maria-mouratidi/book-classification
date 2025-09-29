"""
Numerical Models Module

This module contains classes and functions for training and evaluating
numerical data classification models.
"""

from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import warnings

warnings.filterwarnings('ignore')


class NumericalClassifier:
    """Base class for numerical classification models."""
    
    def __init__(self, model_type='logistic', cv_folds=5):
        """
        Initialize the classifier.
        
        Args:
            model_type (str): Type of model to use
            cv_folds (int): Number of cross-validation folds
        """
        self.model_type = model_type
        self.cv_folds = cv_folds
        self.model = None
        self.best_params = None
        self.best_score = None
    
    def get_model_and_params(self):
        """Get the model and parameter grid based on model type."""
        if self.model_type == 'logistic':
            model = LogisticRegression()
            param_grid = {'C': [0.01, 0.1, 1, 10, 100]}
        
        elif self.model_type == 'decision_tree':
            model = DecisionTreeClassifier()
            param_grid = {
                'max_depth': [2, 4, 6, 8, 10, 12],
                'criterion': ['gini', 'entropy']
            }
        
        elif self.model_type == 'knn':
            model = KNeighborsClassifier()
            param_grid = {'n_neighbors': [1, 3, 4, 9]}
        
        elif self.model_type == 'random_forest':
            model = RandomForestClassifier()
            param_grid = {'n_estimators': [50, 100, 200]}
        
        elif self.model_type == 'gradient_boosting':
            model = GradientBoostingClassifier()
            param_grid = {'n_estimators': [50, 100, 200]}
        
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        return model, param_grid
    
    def train(self, X_train, y_train):
        """
        Train the model with grid search.
        
        Args:
            X_train: Training features
            y_train: Training labels
        """
        model, param_grid = self.get_model_and_params()
        
        # Grid search with cross-validation
        grid_search = GridSearchCV(
            model, 
            param_grid=param_grid, 
            cv=self.cv_folds,
            scoring='accuracy'
        )
        
        # Handle y_train format
        y_train_flat = y_train.values.ravel() if hasattr(y_train, 'values') else y_train
        
        grid_search.fit(X_train, y_train_flat)
        
        self.model = grid_search
        self.best_params = grid_search.best_params_
        self.best_score = grid_search.best_score_
    
    def predict(self, X):
        """Make predictions on new data."""
        if self.model is None:
            raise ValueError("Model has not been trained yet.")
        return self.model.predict(X)
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate the model on test data.
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            dict: Dictionary containing evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet.")
        
        # Make predictions
        y_pred = self.predict(X_test)
        
        # Handle y_test format
        y_test_flat = y_test.values.ravel() if hasattr(y_test, 'values') else y_test
        
        # Calculate metrics
        accuracy = accuracy_score(y_test_flat, y_pred)
        f1 = f1_score(y_test_flat, y_pred, average='weighted')
        cm = confusion_matrix(y_test_flat, y_pred)
        
        return {
            'accuracy': accuracy,
            'f1_score': f1,
            'confusion_matrix': cm,
            'best_params': self.best_params,
            'best_cv_score': self.best_score
        }
    
    def get_results_summary(self, X_test, y_test):
        """
        Get a formatted summary of results.
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            dict: Summary of results for DataFrame creation
        """
        results = self.evaluate(X_test, y_test)
        
        # Format hyperparameters as string
        param_str = ', '.join([f"{k}: {v}" for k, v in self.best_params.items()])
        
        return {
            'Algorithm': self.model_type.replace('_', ' ').title(),
            'Data': 'cover_numerical.csv',
            'Hyperparameters': param_str,
            'Test Accuracy': round(results['accuracy'], 3),
            'Weighted f1': round(results['f1_score'], 3)
        }


def train_all_numerical_models(X_train, X_test, y_train, y_test):
    """
    Train all numerical models and return results.
    
    Args:
        X_train: Training features
        X_test: Test features
        y_train: Training labels
        y_test: Test labels
        
    Returns:
        dict: Dictionary of trained models and their results
    """
    models = ['logistic', 'decision_tree', 'knn', 'random_forest', 'gradient_boosting']
    results = {}
    
    for model_type in models:
        print(f"\nTraining {model_type.replace('_', ' ').title()}...")
        
        classifier = NumericalClassifier(model_type=model_type)
        classifier.train(X_train, y_train)
        
        # Evaluate and print results
        evaluation = classifier.evaluate(X_test, y_test)
        print(f"Best parameters: {evaluation['best_params']}")
        print(f"Best CV score: {evaluation['best_cv_score']:.3f}")
        print(f"Test accuracy: {evaluation['accuracy']:.3f}")
        print(f"Weighted F1-score: {evaluation['f1_score']:.3f}")
        
        results[model_type] = {
            'classifier': classifier,
            'evaluation': evaluation
        }
    
    return results