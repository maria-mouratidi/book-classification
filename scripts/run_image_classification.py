#!/usr/bin/env python3
"""
Run image classification on book covers dataset.
"""

import os
import sys
import pandas as pd
import numpy as np

# Add src to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(project_root, 'src'))

from data_processing import DataLoader, ImagePreprocessor
from image_models import train_image_model, display_sample_images
import warnings

warnings.filterwarnings('ignore')

def main():
    """Main function for image classification."""
    print("Image Classification")
    print("=" * 25)
    
    try:
        # Load data
        print("Loading image data...")
        loader = DataLoader()
        X_train, X_test, y_train, y_test = loader.load_image_data()
        
        # Display sample images
        print("\nDisplaying sample images from each class...")
        try:
            display_sample_images(X_train, y_train)
        except Exception as e:
            print(f"Could not display images: {e}")
        
        # Preprocess image data with PCA
        print("\nApplying PCA dimensionality reduction...")
        preprocessor = ImagePreprocessor(variance_threshold=0.95)
        X_train_pca, X_test_pca = preprocessor.fit_transform(X_train, X_test)
        
        print(f"Original features: {X_train.shape[1]}")
        print(f"PCA features: {X_train_pca.shape[1]}")
        print(f"Explained variance: {preprocessor.variance_threshold*100}%")
        
        # Train model
        print("\nTraining image classifier...")
        results = train_image_model(X_train_pca, X_test_pca, y_train, y_test)
        
        # Create summary
        print("\nResults Summary:")
        print("-" * 40)
        
        classifier = results['classifier']
        evaluation = results['evaluation']
        
        summary_data = [{
            'Model': 'Support Vector Machine',
            'Data Type': 'Image (PCA)',
            'Test Accuracy': f"{evaluation['test_accuracy']:.3f}",
            'Weighted F1': f"{evaluation['f1_score']:.3f}",
            'PCA Components': X_train_pca.shape[1],
            'Original Features': X_train.shape[1]
        }]
        
        summary_df = pd.DataFrame(summary_data)
        print(summary_df.to_string(index=False))
        
        # Save results
        os.makedirs('results', exist_ok=True)
        summary_df.to_csv('results/image_classification_results.csv', index=False)
        print(f"\nResults saved to: results/image_classification_results.csv")
        
        # Print detailed results
        print(f"\nDetailed Results:")
        print(f"   Training Accuracy: {evaluation['train_accuracy']:.3f}")
        print(f"   Test Accuracy: {evaluation['test_accuracy']:.3f}")
        print(f"   Weighted F1-Score: {evaluation['f1_score']:.3f}")
        print(f"   PCA Components Used: {X_train_pca.shape[1]}")
        print(f"   Dimensionality Reduction: {X_train.shape[1]} → {X_train_pca.shape[1]} features")
        print(f"   Compression Ratio: {X_train_pca.shape[1]/X_train.shape[1]:.3f}")
        
        # Confusion matrix
        print(f"\nConfusion Matrix:")
        print(evaluation['confusion_matrix'])

    except Exception as e:
        print(f"Unexpected error: {e}")
        return 1
    
    print("\nImage classification completed successfully!")
    return 0

if __name__ == "__main__":
    sys.exit(main())