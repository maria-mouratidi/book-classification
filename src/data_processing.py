"""
Data Processing Module

This module contains functions for loading and preprocessing data
for the book classification project.

Dataset source: Kaggle - lukaanicin/book-covers-dataset
https://www.kaggle.com/datasets/lukaanicin/book-covers-dataset
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.decomposition import PCA
import os
import warnings

warnings.filterwarnings('ignore')


class DataLoader:
    """
    Class for loading different types of book classification data.
    
    Handles data from the Kaggle dataset: lukaanicin/book-covers-dataset
    """
    
    def __init__(self, data_path='data/raw/'):
        """
        Initialize the DataLoader.
        
        Args:
            data_path (str): Path to the data directory
        """
        self.data_path = data_path
        self._validate_data_files()
    
    def _validate_data_files(self):
        """Validate that required data files exist."""
        required_files = [
            'cover_train_numerical.csv',
            'cover_test_numerical.csv',
            'cover_train.csv',
            'cover_test.csv',
            'cover_train.npz',
            'cover_test.npz'
        ]
        
        missing_files = []
        for file in required_files:
            if not os.path.exists(os.path.join(self.data_path, file)):
                missing_files.append(file)
        
        if missing_files:
            print(f"Warning: Missing data files: {missing_files}")
            print("Please run 'python scripts/download_data.py' to download the dataset")
            print("Or manually download from: https://www.kaggle.com/datasets/lukaanicin/book-covers-dataset")
    
    def load_numerical_data(self):
        """
        Load and prepare numerical data.
        
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        try:
            # Load training data
            train = pd.read_csv(f'{self.data_path}cover_train_numerical.csv')
            X_train = train.iloc[:, 0:11]
            y_train = train.iloc[:, 11:12]
            
            # Load test data
            test = pd.read_csv(f'{self.data_path}cover_test_numerical.csv')
            X_test = test.iloc[:, 0:11]
            y_test = test.iloc[:, 11:12]
            
            print(f"Loaded numerical data: {len(X_train)} training, {len(X_test)} test samples")
            print(f"Features: {X_train.shape[1]}, Classes: {len(y_train.iloc[:, 0].unique())}")
            
            return X_train, X_test, y_train, y_test
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Numerical data files not found: {e}")
    
    def load_text_data(self):
        """
        Load and prepare text data.
        
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        try:
            # Load training data
            train = pd.read_csv(f'{self.data_path}cover_train.csv')
            train['info'] = train[['title', 'description']].agg(': '.join, axis=1)
            X_train = train.pop('info')
            y_train = train.iloc[:, 13:14]
            
            # Load test data
            test = pd.read_csv(f'{self.data_path}cover_test.csv')
            test['info'] = test[['title', 'description']].agg(': '.join, axis=1)
            X_test = test.pop('info')
            y_test = test.iloc[:, 13:14]
            
            print(f"Loaded text data: {len(X_train)} training, {len(X_test)} test samples")
            print(f"Classes: {len(y_train.iloc[:, 0].unique())}")
            
            return X_train, X_test, y_train, y_test
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Text data files not found: {e}")
    
    def load_image_data(self):
        """
        Load and prepare image data.
        
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        try:
            # Load training data
            train = np.load(f"{self.data_path}cover_train.npz")
            X_train = train['X']
            y_train = train['y']
            
            # Load test data
            test = np.load(f"{self.data_path}cover_test.npz")
            X_test = test['X']
            y_test = test['y']
            
            print(f"Loaded image data: {len(X_train)} training, {len(X_test)} test samples")
            print(f"Image shape: {X_train.shape[1:] if len(X_train.shape) > 1 else 'flattened'}")
            print(f"Classes: {len(np.unique(y_train))}")
            
            return X_train, X_test, y_train, y_test
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Image data files not found: {e}")


class TextPreprocessor:
    """Class for preprocessing text data."""
    
    def __init__(self, min_df=0.001, ngram_range=(1, 2), stop_words='english'):
        """
        Initialize the TextPreprocessor.
        
        Args:
            min_df (float): Minimum document frequency for CountVectorizer
            ngram_range (tuple): N-gram range for CountVectorizer
            stop_words (str): Stop words to remove
        """
        self.count_vectorizer = CountVectorizer(
            min_df=min_df, 
            ngram_range=ngram_range, 
            stop_words=stop_words
        )
        self.tfidf_transformer = TfidfTransformer()
    
    def fit_transform(self, X_train, X_test):
        """
        Fit on training data and transform both training and test data.
        
        Args:
            X_train: Training text data
            X_test: Test text data
            
        Returns:
            tuple: (X_train_tfidf, X_test_tfidf)
        """
        # Bag of Words representation
        X_train_count = self.count_vectorizer.fit_transform(X_train)
        X_test_count = self.count_vectorizer.transform(X_test)
        
        # TF-IDF transformation
        X_train_tfidf = self.tfidf_transformer.fit_transform(X_train_count)
        X_test_tfidf = self.tfidf_transformer.transform(X_test_count)
        
        return X_train_tfidf, X_test_tfidf


class ImagePreprocessor:
    """Class for preprocessing image data using PCA."""
    
    def __init__(self, variance_threshold=0.95):
        """
        Initialize the ImagePreprocessor.
        
        Args:
            variance_threshold (float): Cumulative variance threshold for PCA
        """
        self.variance_threshold = variance_threshold
        self.pca = None
        self.n_components = None
    
    def fit_transform(self, X_train, X_test):
        """
        Fit PCA on training data and transform both training and test data.
        
        Args:
            X_train: Training image data
            X_test: Test image data
            
        Returns:
            tuple: (X_train_pca, X_test_pca)
        """
        # Determine optimal number of components
        pca_plot = PCA(n_components=len(X_train))
        pca_plot.fit(X_train)
        
        x = [i for i in range(len(X_train))]
        self.n_components = int(np.interp(
            self.variance_threshold, 
            np.cumsum(pca_plot.explained_variance_ratio_), 
            x
        ))
        
        print(f'Using {self.n_components} components to explain {self.variance_threshold*100}% variance')
        
        # Apply PCA with optimal components
        self.pca = PCA(n_components=self.n_components)
        X_train_pca = self.pca.fit_transform(X_train)
        X_test_pca = self.pca.transform(X_test)
        
        return X_train_pca, X_test_pca
    
    def get_explained_variance_ratio(self):
        """Get the explained variance ratio of the fitted PCA."""
        if self.pca is not None:
            return self.pca.explained_variance_ratio_
        return None


def create_summary_dataframe(results_list):
    """
    Create a summary DataFrame from a list of results.
    
    Args:
        results_list (list): List of dictionaries containing results
        
    Returns:
        pd.DataFrame: Summary DataFrame
    """
    return pd.DataFrame(results_list)


def save_summary(summary_df, filepath='data/processed/Assignment_summary.csv'):
    """
    Save summary DataFrame to CSV.
    
    Args:
        summary_df (pd.DataFrame): Summary DataFrame
        filepath (str): Output file path
    """
    summary_df.to_csv(filepath, index=False)
    print(f"Summary saved to {filepath}")