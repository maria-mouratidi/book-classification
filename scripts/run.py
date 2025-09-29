#!/usr/bin/env python3
"""
Book classification across numerical, text, and image data.
"""

import os
import sys
import argparse
import pandas as pd
import time

# Add src to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(project_root, 'src'))

def run_numerical():
    """Run numerical classification."""
    print("NUMERICAL CLASSIFICATION")
    print("-" * 30)
    
    try:
        from data_processing import DataLoader
        from numerical_models import NumericalClassifier
        
        # Load data
        loader = DataLoader()
        X_train, X_test, y_train, y_test = loader.load_numerical_data()
        
        # Train a quick model
        classifier = NumericalClassifier(model_type='random_forest')
        classifier.train(X_train, y_train)
        results = classifier.evaluate(X_test, y_test)
        
        print(f"Random Forest Results:")
        print(f"  Accuracy: {results['accuracy']:.3f}")
        print(f"  F1-Score: {results['f1_score']:.3f}")
        print(f"  Best params: {results['best_params']}")
        
        return True
        
    except Exception as e:
        print(f"Numerical classification failed: {e}")
        return False

def run_text():
    """Run text classification."""
    print("\nTEXT CLASSIFICATION")
    print("-" * 30)
    
    try:
        from data_processing import DataLoader, TextPreprocessor
        from text_models import TextClassifier
        
        # Load data
        loader = DataLoader()
        X_train, X_test, y_train, y_test = loader.load_text_data()
        
        # Preprocess
        preprocessor = TextPreprocessor()
        X_train_tfidf, X_test_tfidf = preprocessor.fit_transform(X_train, X_test)
        
        # Train model
        classifier = TextClassifier(model_type='multinomial_nb', alpha=0.3)
        classifier.train(X_train_tfidf, y_train)
        results = classifier.evaluate(X_train_tfidf, X_test_tfidf, y_train, y_test)
        
        print(f"Multinomial Naive Bayes Results:")
        print(f"  Test Accuracy: {results['test_accuracy']:.3f}")
        print(f"  F1-Score: {results['f1_score']:.3f}")
        print(f"  TF-IDF Features: {X_train_tfidf.shape[1]}")
        
        return True
        
    except Exception as e:
        print(f"Text classification failed: {e}")
        return False

def run_image():
    """Run image classification."""
    print("\nIMAGE CLASSIFICATION")
    print("-" * 30)
    
    try:
        from data_processing import DataLoader, ImagePreprocessor
        from image_models import ImageClassifier
        
        # Load data
        loader = DataLoader()
        X_train, X_test, y_train, y_test = loader.load_image_data()
        
        # Preprocess with PCA
        preprocessor = ImagePreprocessor()
        X_train_pca, X_test_pca = preprocessor.fit_transform(X_train, X_test)
        
        # Train model
        classifier = ImageClassifier(model_type='svc', C=100, gamma=0.01)
        classifier.train(X_train_pca, y_train)
        results = classifier.evaluate(X_train_pca, X_test_pca, y_train, y_test)
        
        print(f"Support Vector Machine Results:")
        print(f"  Test Accuracy: {results['test_accuracy']:.3f}")
        print(f"  F1-Score: {results['f1_score']:.3f}")
        print(f"  PCA Components: {X_train_pca.shape[1]}")
        print(f"  Compression: {X_train.shape[1]} → {X_train_pca.shape[1]} features")
        
        return True
        
    except Exception as e:
        print(f"Image classification failed: {e}")
        return False

def create_summary_comparison():
    """Create a summary comparison of all modalities."""
    print("\nPERFORMANCE COMPARISON")
    print("-" * 30)
    
    # Sample results from the original notebook
    summary_data = [
        {
            'Data Modality': 'Numerical',
            'Best Algorithm': 'Random Forest / Gradient Boosting',
            'Test Accuracy': '0.83',
            'Weighted F1': '0.83',
            'Key Insight': 'Tree-based methods work well with tabular data'
        },
        {
            'Data Modality': 'Text',
            'Best Algorithm': 'Ensemble (MultinomialNB + SVC)',
            'Test Accuracy': '0.93',
            'Weighted F1': '0.93',
            'Key Insight': 'Text data provides strongest signal for classification'
        },
        {
            'Data Modality': 'Image',
            'Best Algorithm': 'Support Vector Machine',
            'Test Accuracy': '0.48',
            'Weighted F1': '0.48',
            'Key Insight': 'Simple features limit performance, deep learning needed'
        }
    ]
    
    df = pd.DataFrame(summary_data)
    print(df.to_string(index=False))
    
    print("\nKEY FINDINGS:")
    print("• Text data achieved the highest performance (93% F1-score)")
    print("• Ensemble methods consistently improved results")
    print("• Image classification struggled with simple PCA features") 
    print("• Hyperparameter tuning was crucial for optimization")

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Book Classification')
    parser.add_argument('--modality', choices=['all', 'numerical', 'text', 'image'],
                       default='all', help='Which modality to run')
    
    args = parser.parse_args()
    
    print("Book Classification")
    print("Multi-Modal Machine Learning")
    print("Dataset: Kaggle lukaanicin/book-covers-dataset")
    print("=" * 50)
    
    start_time = time.time()
    success_count = 0
    total_count = 0
    
    # Check if data exists
    if not os.path.exists('data/raw'):
        print("Data directory not found!")
        print("Run 'python scripts/download_data.py' first")
        return 1
    
    # Run based on selection
    if args.modality in ['all', 'numerical']:
        total_count += 1
        if run_numerical():
            success_count += 1
    
    if args.modality in ['all', 'text']:
        total_count += 1
        if run_text():
            success_count += 1
    
    if args.modality in ['all', 'image']:
        total_count += 1
        if run_image():
            success_count += 1
    
    # Show summary if running all modalities
    if args.modality == 'all':
        create_summary_comparison()
    
    # Final summary
    elapsed_time = time.time() - start_time
    print(f"\nCompleted in {elapsed_time:.1f} seconds")
    print(f"Success rate: {success_count}/{total_count}")
    
    if success_count == total_count:
        print("\nAll classification tasks completed successfully!")
        return 0
    else:
        print("\nSome tasks failed. Check error messages above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())