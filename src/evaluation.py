"""
Evaluation Module

This module contains functions for evaluating and comparing
machine learning models across different data types.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')


def evaluate_model(model, X_train, X_test, y_train, y_test, model_name="Model"):
    """
    Comprehensive evaluation of a trained model.
    
    Args:
        model: Trained model
        X_train: Training features
        X_test: Test features
        y_train: Training labels
        y_test: Test labels
        model_name (str): Name of the model for display
        
    Returns:
        dict: Dictionary containing all evaluation metrics
    """
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Handle label formats
    y_train_flat = y_train.values.ravel() if hasattr(y_train, 'values') else y_train
    y_test_flat = y_test.values.ravel() if hasattr(y_test, 'values') else y_test
    
    # Calculate metrics
    train_accuracy = accuracy_score(y_train_flat, y_train_pred)
    test_accuracy = accuracy_score(y_test_flat, y_test_pred)
    train_f1 = f1_score(y_train_flat, y_train_pred, average='weighted')
    test_f1 = f1_score(y_test_flat, y_test_pred, average='weighted')
    cm = confusion_matrix(y_test_flat, y_test_pred)
    
    # Classification report
    class_report = classification_report(y_test_flat, y_test_pred, output_dict=True)
    
    results = {
        'model_name': model_name,
        'train_accuracy': train_accuracy,
        'test_accuracy': test_accuracy,
        'train_f1': train_f1,
        'test_f1': test_f1,
        'confusion_matrix': cm,
        'classification_report': class_report,
        'predictions': y_test_pred
    }
    
    return results


def print_evaluation_results(results):
    """
    Print formatted evaluation results.
    
    Args:
        results (dict): Results dictionary from evaluate_model
    """
    print(f"\n=== {results['model_name']} Evaluation Results ===")
    print(f"Training Accuracy: {results['train_accuracy']:.4f}")
    print(f"Test Accuracy: {results['test_accuracy']:.4f}")
    print(f"Training F1-Score: {results['train_f1']:.4f}")
    print(f"Test F1-Score: {results['test_f1']:.4f}")
    print(f"\nConfusion Matrix:")
    print(results['confusion_matrix'])


def plot_confusion_matrix(confusion_matrix, class_names=None, title="Confusion Matrix", 
                         figsize=(8, 6), normalize=False):
    """
    Plot confusion matrix using seaborn heatmap.
    
    Args:
        confusion_matrix (array): Confusion matrix
        class_names (list): List of class names
        title (str): Plot title
        figsize (tuple): Figure size
        normalize (bool): Whether to normalize the matrix
    """
    if normalize:
        cm = confusion_matrix.astype('float') / confusion_matrix.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
    else:
        cm = confusion_matrix
        fmt = 'd'
    
    plt.figure(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.show()


def compare_models(results_list, metric='test_accuracy'):
    """
    Compare multiple models based on a specific metric.
    
    Args:
        results_list (list): List of results dictionaries
        metric (str): Metric to compare ('test_accuracy', 'test_f1', etc.)
        
    Returns:
        pd.DataFrame: Comparison dataframe sorted by metric
    """
    comparison_data = []
    
    for results in results_list:
        comparison_data.append({
            'Model': results['model_name'],
            'Train Accuracy': results['train_accuracy'],
            'Test Accuracy': results['test_accuracy'],
            'Train F1': results['train_f1'],
            'Test F1': results['test_f1']
        })
    
    df = pd.DataFrame(comparison_data)
    
    # Sort by the specified metric
    if metric in ['Test Accuracy', 'test_accuracy']:
        df = df.sort_values('Test Accuracy', ascending=False)
    elif metric in ['Test F1', 'test_f1']:
        df = df.sort_values('Test F1', ascending=False)
    
    return df


def plot_model_comparison(comparison_df, metrics=['Test Accuracy', 'Test F1'], 
                         figsize=(12, 6)):
    """
    Plot comparison of models across multiple metrics.
    
    Args:
        comparison_df (pd.DataFrame): Comparison dataframe
        metrics (list): List of metrics to plot
        figsize (tuple): Figure size
    """
    fig, axes = plt.subplots(1, len(metrics), figsize=figsize)
    
    if len(metrics) == 1:
        axes = [axes]
    
    for i, metric in enumerate(metrics):
        ax = axes[i]
        
        # Create bar plot
        bars = ax.bar(comparison_df['Model'], comparison_df[metric])
        ax.set_title(f'Model Comparison: {metric}')
        ax.set_ylabel(metric)
        ax.set_xlabel('Model')
        
        # Rotate x-axis labels for better readability
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()


def create_performance_summary(all_results, data_types):
    """
    Create a comprehensive performance summary across all data types and models.
    
    Args:
        all_results (dict): Dictionary containing results for all data types
        data_types (list): List of data type names
        
    Returns:
        pd.DataFrame: Summary dataframe
    """
    summary_data = []
    
    for data_type in data_types:
        if data_type in all_results:
            for model_name, model_results in all_results[data_type].items():
                if 'evaluation' in model_results:
                    eval_results = model_results['evaluation']
                    summary_data.append({
                        'Data Type': data_type.title(),
                        'Model': model_name.replace('_', ' ').title(),
                        'Test Accuracy': eval_results.get('test_accuracy', eval_results.get('accuracy', 0)),
                        'Test F1': eval_results.get('f1_score', 0),
                        'Train Accuracy': eval_results.get('train_accuracy', 0)
                    })
    
    return pd.DataFrame(summary_data)


def save_evaluation_results(results, filepath):
    """
    Save evaluation results to a JSON file.
    
    Args:
        results (dict): Results dictionary
        filepath (str): Output file path
    """
    import json
    import numpy as np
    
    # Convert numpy arrays to lists for JSON serialization
    serializable_results = {}
    for key, value in results.items():
        if isinstance(value, np.ndarray):
            serializable_results[key] = value.tolist()
        elif isinstance(value, np.integer):
            serializable_results[key] = int(value)
        elif isinstance(value, np.floating):
            serializable_results[key] = float(value)
        else:
            serializable_results[key] = value
    
    with open(filepath, 'w') as f:
        json.dump(serializable_results, f, indent=2)
    
    print(f"Results saved to {filepath}")


def calculate_cross_data_ensemble_score(numerical_pred, text_pred, image_pred, y_test, weights=None):
    """
    Calculate ensemble score across different data types.
    
    Args:
        numerical_pred: Predictions from numerical model
        text_pred: Predictions from text model
        image_pred: Predictions from image model
        y_test: True labels
        weights (list): Weights for each model type
        
    Returns:
        dict: Ensemble evaluation results
    """
    if weights is None:
        weights = [1/3, 1/3, 1/3]  # Equal weights
    
    # Simple voting ensemble
    predictions = np.column_stack([numerical_pred, text_pred, image_pred])
    
    # Weighted voting (can be extended to soft voting)
    ensemble_pred = []
    for i in range(len(predictions)):
        weighted_votes = {}
        for j, (pred, weight) in enumerate(zip(predictions[i], weights)):
            if pred in weighted_votes:
                weighted_votes[pred] += weight
            else:
                weighted_votes[pred] = weight
        
        # Choose prediction with highest weighted vote
        ensemble_pred.append(max(weighted_votes, key=weighted_votes.get))
    
    ensemble_pred = np.array(ensemble_pred)
    
    # Handle y_test format
    y_test_flat = y_test.values.ravel() if hasattr(y_test, 'values') else y_test
    
    # Calculate metrics
    accuracy = accuracy_score(y_test_flat, ensemble_pred)
    f1 = f1_score(y_test_flat, ensemble_pred, average='weighted')
    cm = confusion_matrix(y_test_flat, ensemble_pred)
    
    return {
        'accuracy': accuracy,
        'f1_score': f1,
        'confusion_matrix': cm,
        'predictions': ensemble_pred,
        'weights': weights
    }