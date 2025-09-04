#!/usr/bin/env python3
"""
Simple demonstration of the Movie Sentiment Analysis Pipeline
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import MovieReviewDataLoader
from preprocessor import TextPreprocessor
from feature_extractor import FeatureExtractor
from sentiment_classifier import SentimentClassifier

def demo_sentiment_analysis():
    print("🎬 Movie Sentiment Analysis - Quick Demo")
    print("="*50)
    
    # Initialize components
    data_loader = MovieReviewDataLoader()
    preprocessor = TextPreprocessor()
    feature_extractor = FeatureExtractor()
    classifier = SentimentClassifier()
    
    # Load sample data
    print("\n📊 Loading sample data...")
    df = data_loader.load_data(use_sample=True)
    print(f"Loaded {len(df)} sample reviews")
    
    # Preprocess
    print("\n🔧 Preprocessing...")
    df_processed = preprocessor.preprocess_dataframe(df)
    
    # Split data
    X_train, X_test, y_train, y_test = preprocessor.split_data(
        df_processed['processed_text'].values,
        df_processed['sentiment'].values,
        test_size=0.3
    )
    
    # Extract features
    print("\n🔍 Extracting features...")
    X_train_features = feature_extractor.extract_all_features(X_train)
    X_test_features = feature_extractor.extract_all_features(X_test, fit=False)
    
    # Train models
    print("\n🤖 Training models...")
    try:
        cv_scores = classifier.train_models(X_train_features, y_train, optimize=False)
        
        # Make predictions
        print("\n📊 Making predictions on test set...")
        y_pred = classifier.predict(X_test_features)
        
        # Calculate accuracy
        from sklearn.metrics import accuracy_score
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n✅ Demo Results:")
        print(f"   Test Accuracy: {accuracy:.1%}")
        print(f"   Best Model: {max(cv_scores, key=cv_scores.get)}")
        
        # Demo with custom reviews
        print(f"\n🎭 Testing with custom reviews:")
        demo_reviews = [
            "This movie was absolutely incredible! Amazing acting and story.",
            "Terrible film, complete waste of my time and money.",
            "Pretty good movie, worth watching with friends."
        ]
        
        for review in demo_reviews:
            processed = preprocessor.preprocess_text(review)
            features = feature_extractor.extract_all_features([processed], fit=False)
            prediction = classifier.predict(features)[0]
            sentiment = "Positive 😊" if prediction == 1 else "Negative 😞"
            
            print(f"   Review: {review[:50]}...")
            print(f"   Sentiment: {sentiment}")
            print()
        
        # Check if we achieved target accuracy
        target_accuracy = 0.85
        if accuracy >= target_accuracy:
            print(f"🎯 SUCCESS: Achieved target accuracy of {target_accuracy:.1%}!")
        else:
            print(f"📈 Current accuracy: {accuracy:.1%}, Target: {target_accuracy:.1%}")
            print("   💡 To improve accuracy:")
            print("   - Use full IMDb dataset (--full-dataset)")
            print("   - Enable hyperparameter optimization")
            print("   - Add more sophisticated features")
        
    except Exception as e:
        print(f"❌ Error during training: {e}")
        print("   The demo encountered an issue, but the basic pipeline structure is complete.")
    
    print(f"\n🚀 Demo completed! Check out the full pipeline with:")
    print(f"   python3 main.py --train")

if __name__ == "__main__":
    demo_sentiment_analysis()