"""
Ensemble Models Module

This module contains classes and functions for training and evaluating
ensemble classification models (Voting and Stacking).
"""

from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import warnings

warnings.filterwarnings('ignore')


class EnsembleClassifier:
    """Class for ensemble classification methods."""
    
    def __init__(self, ensemble_type='voting', estimators=None, final_estimator=None, voting='hard'):
        """
        Initialize the ensemble classifier.
        
        Args:
            ensemble_type (str): Type of ensemble ('voting' or 'stacking')
            estimators (list): List of (name, estimator) tuples
            final_estimator: Final estimator for stacking (ignored for voting)
            voting (str): Voting method for VotingClassifier ('hard' or 'soft')
        """
        self.ensemble_type = ensemble_type
        self.estimators = estimators or []
        self.final_estimator = final_estimator
        self.voting = voting
        self.model = None
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the ensemble model based on type."""
        if self.ensemble_type == 'voting':
            self.model = VotingClassifier(
                estimators=self.estimators,
                voting=self.voting
            )
        elif self.ensemble_type == 'stacking':
            final_est = self.final_estimator or LogisticRegression()
            self.model = StackingClassifier(
                estimators=self.estimators,
                final_estimator=final_est
            )
        else:
            raise ValueError(f"Unknown ensemble type: {self.ensemble_type}")
    
    def train(self, X_train, y_train):
        """
        Train the ensemble classifier.
        
        Args:
            X_train: Training features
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
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate the ensemble model on test data.
        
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
            'confusion_matrix': cm
        }
    
    def get_results_summary(self, X_test, y_test, data_type):
        """
        Get a formatted summary of results.
        
        Args:
            X_test: Test features
            y_test: Test labels
            data_type (str): Type of data ('numerical', 'text', 'image')
            
        Returns:
            dict: Summary of results for DataFrame creation
        """
        results = self.evaluate(X_test, y_test)
        
        # Get estimator names
        estimator_names = [name for name, _ in self.estimators]
        estimators_str = ', '.join(estimator_names)
        
        # Determine data filename
        data_files = {
            'numerical': 'cover_numerical.csv',
            'text': 'cover.csv',
            'image': 'cover.npz'
        }
        
        return {
            'Algorithm': self.ensemble_type.title(),
            'Data': data_files.get(data_type, 'unknown'),
            'Hyperparameters': f'classifiers: {estimators_str}',
            'Test Accuracy': round(results['accuracy'], 3),
            'Weighted f1': round(results['f1_score'], 3)
        }


def create_numerical_ensemble_models(X_train, X_test, y_train, y_test):
    """
    Create and train ensemble models for numerical data.
    
    Args:
        X_train: Training features
        X_test: Test features
        y_train: Training labels
        y_test: Test labels
        
    Returns:
        dict: Dictionary of trained ensemble models and their results
    """
    # Define base estimators for numerical data
    estimators = [
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('rf', RandomForestClassifier(n_estimators=100))
    ]
    
    results = {}
    
    # Voting Classifier
    print("\nTraining Voting Classifier (Numerical)...")
    voting_clf = EnsembleClassifier(
        ensemble_type='voting',
        estimators=estimators,
        voting='hard'
    )
    voting_clf.train(X_train, y_train)
    voting_results = voting_clf.evaluate(X_test, y_test)
    
    print(f"Voting Test score: {voting_results['accuracy']:.3f}")
    print(f"Weighted f1 score: {voting_results['f1_score']:.3f}")
    
    results['voting'] = {
        'classifier': voting_clf,
        'evaluation': voting_results
    }
    
    # Stacking Classifier
    print("\nTraining Stacking Classifier (Numerical)...")
    stacking_clf = EnsembleClassifier(
        ensemble_type='stacking',
        estimators=estimators,
        final_estimator=LogisticRegression()
    )
    stacking_clf.train(X_train, y_train)
    stacking_results = stacking_clf.evaluate(X_test, y_test)
    
    print(f"Stacking Test score: {stacking_results['accuracy']:.3f}")
    print(f"Weighted f1 score: {stacking_results['f1_score']:.3f}")
    
    results['stacking'] = {
        'classifier': stacking_clf,
        'evaluation': stacking_results
    }
    
    return results


def create_text_ensemble_models(X_train_tfidf, X_test_tfidf, y_train, y_test):
    """
    Create and train ensemble models for text data.
    
    Args:
        X_train_tfidf: Training TF-IDF features
        X_test_tfidf: Test TF-IDF features
        y_train: Training labels
        y_test: Test labels
        
    Returns:
        dict: Dictionary of trained ensemble models and their results
    """
    # Define base estimators for text data
    estimators = [
        ('mnb', MultinomialNB()),
        ('svc', SVC())
    ]
    
    results = {}
    
    # Voting Classifier
    print("\nTraining Voting Classifier (Text)...")
    voting_clf = EnsembleClassifier(
        ensemble_type='voting',
        estimators=estimators,
        voting='hard'
    )
    voting_clf.train(X_train_tfidf, y_train)
    voting_results = voting_clf.evaluate(X_test_tfidf, y_test)
    
    print(f"Voting Test score: {voting_results['accuracy']:.3f}")
    print(f"Weighted f1 score: {voting_results['f1_score']:.3f}")
    
    results['voting'] = {
        'classifier': voting_clf,
        'evaluation': voting_results
    }
    
    # Stacking Classifier
    print("\nTraining Stacking Classifier (Text)...")
    stacking_clf = EnsembleClassifier(
        ensemble_type='stacking',
        estimators=estimators,
        final_estimator=LogisticRegression()
    )
    stacking_clf.train(X_train_tfidf, y_train)
    stacking_results = stacking_clf.evaluate(X_test_tfidf, y_test)
    
    print(f"Stacking Test score: {stacking_results['accuracy']:.3f}")
    print(f"Weighted f1 score: {stacking_results['f1_score']:.3f}")
    
    results['stacking'] = {
        'classifier': stacking_clf,
        'evaluation': stacking_results
    }
    
    return results