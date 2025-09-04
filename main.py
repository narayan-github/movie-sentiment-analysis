#!/usr/bin/env python3

import sys
import os
import argparse
import warnings
warnings.filterwarnings('ignore')

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import MovieReviewDataLoader
from preprocessor import TextPreprocessor
from feature_extractor import FeatureExtractor
from sentiment_classifier import SentimentClassifier
from evaluator import ModelEvaluator

def train_and_evaluate_model(use_full_dataset=False, optimize_hyperparams=True, save_models=True):
    """Complete training and evaluation pipeline"""
    print("🎬 Movie Sentiment Analysis Pipeline")
    print("="*50)
    
    # Step 1: Load Data
    print("\n📊 Loading data...")
    data_loader = MovieReviewDataLoader()
    df = data_loader.load_data(use_sample=not use_full_dataset)
    print(f"Loaded {len(df)} reviews")
    print(f"Positive reviews: {sum(df['sentiment'] == 1)}")
    print(f"Negative reviews: {sum(df['sentiment'] == 0)}")
    
    # Step 2: Preprocess Data
    print("\n🔧 Preprocessing text data...")
    preprocessor = TextPreprocessor()
    df_processed = preprocessor.preprocess_dataframe(df)
    
    # Split data
    X_train, X_test, y_train, y_test = preprocessor.split_data(
        df_processed['processed_text'].values,
        df_processed['sentiment'].values,
        test_size=0.3
    )
    print(f"Training set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    # Step 3: Feature Extraction
    print("\n🔍 Extracting features...")
    feature_extractor = FeatureExtractor()
    
    print("  - TF-IDF features")
    print("  - VADER sentiment scores")
    print("  - SentiWordNet lexicon features")
    print("  - Linguistic features")
    
    X_train_features = feature_extractor.extract_all_features(X_train)
    X_test_features = feature_extractor.extract_all_features(X_test, fit=False)
    
    print(f"Feature matrix shape: {X_train_features.shape}")
    
    # Step 4: Train Models
    print("\n🤖 Training models...")
    classifier = SentimentClassifier()
    
    cv_scores = classifier.train_models(
        X_train_features, 
        y_train, 
        optimize=optimize_hyperparams
    )
    
    print("\nCross-validation scores:")
    for model_name, score in cv_scores.items():
        print(f"  {model_name}: {score:.4f}")
    
    # Step 5: Evaluate Models
    print("\n📈 Evaluating models...")
    evaluator = ModelEvaluator()
    
    # Evaluate each model
    for model_name in list(classifier.models.keys()):
        if model_name.endswith('_scaler'):  # Skip scalers
            continue
            
        if model_name in classifier.models:
            model = classifier.models[model_name]
            
            # Handle Naive Bayes scaling
            if model_name == 'naive_bayes' and 'naive_bayes_scaler' in classifier.models:
                X_test_scaled = classifier.models['naive_bayes_scaler'].transform(X_test_features)
                y_pred = model.predict(X_test_scaled)
                try:
                    y_pred_proba = model.predict_proba(X_test_scaled)
                except:
                    y_pred_proba = None
            else:
                y_pred = model.predict(X_test_features)
                try:
                    y_pred_proba = model.predict_proba(X_test_features)
                except:
                    y_pred_proba = None
            
            metrics = evaluator.evaluate_model(
                y_test, y_pred, y_pred_proba, model_name
            )
            
            print(f"\n{model_name.upper()} Results:")
            print(f"  Accuracy: {metrics['accuracy']:.4f}")
            print(f"  F1-Score: {metrics['f1_score']:.4f}")
            if 'auc_roc' in metrics:
                print(f"  AUC-ROC:  {metrics['auc_roc']:.4f}")
    
    # Step 6: Best Model Analysis
    best_model_name = evaluator.get_best_model('accuracy')
    print(f"\n🏆 Best Model: {best_model_name}")
    
    # Print detailed report for best model
    evaluator.print_evaluation_report(best_model_name)
    
    # Step 7: Visualizations
    print("\n📊 Generating visualizations...")
    
    # Confusion matrix for best model
    evaluator.plot_confusion_matrix(best_model_name, save_plot=True)
    
    # ROC curves for all models
    evaluator.plot_roc_curve(save_plot=True)
    
    # Precision-Recall curves
    evaluator.plot_precision_recall_curve(save_plot=True)
    
    # Step 8: Save Results
    print("\n💾 Saving results...")
    
    if save_models:
        classifier.save_models()
    
    evaluator.save_results_to_csv()
    
    # Model comparison
    comparison_df = evaluator.compare_models('accuracy')
    print("\nModel Accuracy Comparison:")
    print(comparison_df)
    
    # Check if we achieved target accuracy
    best_accuracy = evaluator.evaluation_results[best_model_name]['metrics']['accuracy']
    target_accuracy = 0.85
    
    print(f"\n🎯 Target Accuracy: {target_accuracy:.1%}")
    print(f"🎯 Achieved Accuracy: {best_accuracy:.1%}")
    
    if best_accuracy >= target_accuracy:
        print("✅ SUCCESS: Target accuracy achieved!")
    else:
        print("⚠️  Target accuracy not reached. Consider:")
        print("   - Using the full IMDb dataset")
        print("   - Enabling hyperparameter optimization")
        print("   - Adding more features")
        print("   - Using ensemble methods")
    
    return classifier, evaluator

def predict_sentiment(text, model_path=None):
    """Predict sentiment for a single text"""
    # Load pre-trained components or train new ones
    preprocessor = TextPreprocessor()
    feature_extractor = FeatureExtractor()
    classifier = SentimentClassifier()
    
    # For demo, we'll use a simple approach
    # In production, you'd load saved models
    processed_text = preprocessor.preprocess_text(text)
    features = feature_extractor.extract_all_features([processed_text])
    
    # This is a placeholder - in real use, you'd load the trained model
    print(f"Processed text: {processed_text}")
    print("Note: This is a demo function. Train the model first using --train")
    
    return None

def main():
    parser = argparse.ArgumentParser(description='Movie Review Sentiment Analysis')
    parser.add_argument('--train', action='store_true', 
                       help='Train and evaluate models')
    parser.add_argument('--predict', type=str, 
                       help='Predict sentiment for given text')
    parser.add_argument('--full-dataset', action='store_true',
                       help='Use full IMDb dataset instead of sample')
    parser.add_argument('--no-optimize', action='store_true',
                       help='Skip hyperparameter optimization')
    parser.add_argument('--no-save', action='store_true',
                       help='Skip saving models')
    parser.add_argument('--test', action='store_true',
                       help='Run unit tests')
    
    args = parser.parse_args()
    
    if args.test:
        print("🧪 Running unit tests...")
        os.system('python -m pytest tests/ -v')
        return
    
    if args.train:
        classifier, evaluator = train_and_evaluate_model(
            use_full_dataset=args.full_dataset,
            optimize_hyperparams=not args.no_optimize,
            save_models=not args.no_save
        )
        
    elif args.predict:
        result = predict_sentiment(args.predict)
        
    else:
        print("Movie Review Sentiment Analysis")
        print("\nUsage:")
        print("  python main.py --train                 # Train models with sample data")
        print("  python main.py --train --full-dataset  # Train with full IMDb dataset")
        print("  python main.py --predict 'Great movie!' # Predict sentiment")
        print("  python main.py --test                   # Run tests")
        print("\nOptions:")
        print("  --full-dataset    Use full IMDb dataset (requires download)")
        print("  --no-optimize     Skip hyperparameter optimization (faster)")
        print("  --no-save         Don't save trained models")
        
        # Demo with sample prediction
        print("\n" + "="*50)
        print("DEMO: Sample sentiment predictions")
        print("="*50)
        
        sample_reviews = [
            "This movie was absolutely fantastic! Great acting and story.",
            "Terrible film, complete waste of time and money.",
            "Good movie with some great moments, worth watching.",
            "Boring and predictable, didn't enjoy it at all."
        ]
        
        for review in sample_reviews:
            print(f"\nReview: {review}")
            predict_sentiment(review)

if __name__ == "__main__":
    main()