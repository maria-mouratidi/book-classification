#!/usr/bin/env python3
"""
Run text classification on book covers dataset.
"""

import os
import sys
import pandas as pd

# Add src to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(project_root, 'src'))

from data_processing import DataLoader, TextPreprocessor
from text_models import train_text_models
from ensemble_models import create_text_ensemble_models
import warnings

warnings.filterwarnings('ignore')

def main():
    """Main function for text classification."""
    print("Text Classification")
    print("=" * 25)
    
    try:
        # Load data
        print("Loading text data...")
        loader = DataLoader()
        X_train, X_test, y_train, y_test = loader.load_text_data()
        
        # Preprocess text data
        print("Preprocessing text data with TF-IDF...")
        preprocessor = TextPreprocessor(min_df=0.001, ngram_range=(1, 2), stop_words='english')
        X_train_tfidf, X_test_tfidf = preprocessor.fit_transform(X_train, X_test)
        
        print(f"TF-IDF features: {X_train_tfidf.shape[1]}")
        
        # Train individual models
        print("\nTraining individual classifiers...")
        individual_results = train_text_models(X_train_tfidf, X_test_tfidf, y_train, y_test)
        
        # Train ensemble models
        print("\nTraining ensemble classifiers...")
        ensemble_results = create_text_ensemble_models(X_train_tfidf, X_test_tfidf, y_train, y_test)
        
        # Combine results
        all_results = {**individual_results, **ensemble_results}
        
        # Create summary
        print("\nResults Summary:")
        print("-" * 40)
        
        summary_data = []
        for model_name, results in all_results.items():
            classifier = results['classifier']
            evaluation = results['evaluation']
            
            test_accuracy = evaluation.get('test_accuracy', evaluation.get('accuracy', 0))
            f1_score = evaluation.get('f1_score', 0)
            
            summary_data.append({
                'Model': model_name.replace('_', ' ').title(),
                'Test Accuracy': f"{test_accuracy:.3f}",
                'Weighted F1': f"{f1_score:.3f}"
            })
        
        summary_df = pd.DataFrame(summary_data)
        summary_df = summary_df.sort_values('Test Accuracy', ascending=False)
        print(summary_df.to_string(index=False))
        
        # Save results
        os.makedirs('results', exist_ok=True)
        summary_df.to_csv('results/text_classification_results.csv', index=False)
        print(f"\nResults saved to: results/text_classification_results.csv")
        
        # Find best model
        best_model_idx = summary_df['Test Accuracy'].astype(float).idxmax()
        best_model = summary_df.iloc[best_model_idx]
        print(f"\nBest Model: {best_model['Model']}")
        print(f"   Accuracy: {best_model['Test Accuracy']}")
        print(f"   F1-Score: {best_model['Weighted F1']}")
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please run 'python scripts/download_data.py' first to download the dataset.")
        return 1
    except Exception as e:
        print(f"Unexpected error: {e}")
        return 1
    
    print("\nText classification completed successfully!")
    return 0

if __name__ == "__main__":
    sys.exit(main())