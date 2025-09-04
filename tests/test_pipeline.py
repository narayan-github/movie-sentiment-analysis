import unittest
import sys
import os
import numpy as np
import pandas as pd

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_loader import MovieReviewDataLoader
from preprocessor import TextPreprocessor
from feature_extractor import FeatureExtractor
from sentiment_classifier import SentimentClassifier
from evaluator import ModelEvaluator

class TestSentimentAnalysisPipeline(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures"""
        self.data_loader = MovieReviewDataLoader()
        self.preprocessor = TextPreprocessor()
        self.feature_extractor = FeatureExtractor()
        self.classifier = SentimentClassifier()
        self.evaluator = ModelEvaluator()
        
        # Sample test data
        self.test_reviews = [
            "This movie was absolutely amazing! I loved it.",
            "Terrible film, waste of time and money.",
            "Good movie with great acting and story.",
            "Boring and predictable, didn't enjoy it.",
            "Excellent cinematography and direction."
        ]
        self.test_labels = [1, 0, 1, 0, 1]
    
    def test_data_loader(self):
        """Test data loading functionality"""
        # Test sample dataset creation
        df = self.data_loader.create_sample_dataset()
        self.assertIsInstance(df, pd.DataFrame)
        self.assertIn('review', df.columns)
        self.assertIn('sentiment', df.columns)
        self.assertGreater(len(df), 0)
        
        # Test data loading
        df = self.data_loader.load_data(use_sample=True)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(set(df['sentiment'].unique()), {0, 1})
    
    def test_text_preprocessing(self):
        """Test text preprocessing functionality"""
        sample_text = "This Movie Was AMAZING!!! I loved it so much. <br>Great acting!"
        
        # Test individual preprocessing steps
        cleaned = self.preprocessor.clean_text(sample_text)
        self.assertNotIn('<br>', cleaned)
        self.assertNotIn('!!!', cleaned)
        
        tokens = self.preprocessor.tokenize_text(cleaned)
        self.assertIsInstance(tokens, list)
        self.assertGreater(len(tokens), 0)
        
        # Test full preprocessing pipeline
        processed = self.preprocessor.preprocess_text(sample_text)
        self.assertIsInstance(processed, str)
        self.assertNotEqual(processed, sample_text)
    
    def test_feature_extraction(self):
        """Test feature extraction functionality"""
        # Test TF-IDF features
        tfidf_features = self.feature_extractor.extract_tfidf_features(self.test_reviews)
        self.assertIsInstance(tfidf_features, np.ndarray)
        self.assertEqual(tfidf_features.shape[0], len(self.test_reviews))
        
        # Test VADER sentiment features
        vader_features = self.feature_extractor.extract_vader_sentiment_features(self.test_reviews)
        self.assertIsInstance(vader_features, np.ndarray)
        self.assertEqual(vader_features.shape[0], len(self.test_reviews))
        self.assertEqual(vader_features.shape[1], 4)  # compound, pos, neu, neg
        
        # Test linguistic features
        linguistic_features = self.feature_extractor.extract_linguistic_features(self.test_reviews)
        self.assertIsInstance(linguistic_features, np.ndarray)
        self.assertEqual(linguistic_features.shape[0], len(self.test_reviews))
        
        # Test combined features
        all_features = self.feature_extractor.extract_all_features(self.test_reviews)
        self.assertIsInstance(all_features, np.ndarray)
        self.assertEqual(all_features.shape[0], len(self.test_reviews))
    
    def test_sentiment_classification(self):
        """Test sentiment classification functionality"""
        # Extract features for testing
        features = self.feature_extractor.extract_all_features(self.test_reviews)
        
        # Test model creation
        models = self.classifier.create_models()
        self.assertIsInstance(models, dict)
        self.assertIn('naive_bayes', models)
        self.assertIn('logistic_regression', models)
        
        # Test training (with a small dataset, skip hyperparameter optimization)
        cv_scores = self.classifier.train_models(features, np.array(self.test_labels), optimize=False)
        self.assertIsInstance(cv_scores, dict)
        
        # Test predictions
        predictions = self.classifier.predict(features)
        self.assertEqual(len(predictions), len(self.test_labels))
        self.assertTrue(all(pred in [0, 1] for pred in predictions))
        
        # Test prediction probabilities
        probabilities = self.classifier.predict_proba(features)
        self.assertEqual(probabilities.shape[0], len(self.test_labels))
        self.assertEqual(probabilities.shape[1], 2)  # Binary classification
    
    def test_model_evaluation(self):
        """Test model evaluation functionality"""
        # Create dummy predictions for testing
        y_true = np.array([1, 0, 1, 0, 1])
        y_pred = np.array([1, 0, 1, 1, 1])
        y_pred_proba = np.array([[0.2, 0.8], [0.9, 0.1], [0.3, 0.7], [0.4, 0.6], [0.1, 0.9]])
        
        # Test evaluation
        metrics = self.evaluator.evaluate_model(y_true, y_pred, y_pred_proba, "test_model")
        
        self.assertIn('accuracy', metrics)
        self.assertIn('precision', metrics)
        self.assertIn('recall', metrics)
        self.assertIn('f1_score', metrics)
        self.assertIn('auc_roc', metrics)
        
        # Test that metrics are reasonable values
        self.assertGreaterEqual(metrics['accuracy'], 0)
        self.assertLessEqual(metrics['accuracy'], 1)
    
    def test_end_to_end_pipeline(self):
        """Test the complete pipeline from data to evaluation"""
        # Load data
        df = self.data_loader.load_data(use_sample=True)
        
        # Preprocess data
        df_processed = self.preprocessor.preprocess_dataframe(df)
        
        # Split data
        X_train, X_test, y_train, y_test = self.preprocessor.split_data(
            df_processed['processed_text'].values,
            df_processed['sentiment'].values,
            test_size=0.3
        )
        
        # Extract features
        X_train_features = self.feature_extractor.extract_all_features(X_train)
        X_test_features = self.feature_extractor.extract_all_features(X_test, fit=False)
        
        # Train models
        cv_scores = self.classifier.train_models(X_train_features, y_train, optimize=False)
        
        # Make predictions
        y_pred = self.classifier.predict(X_test_features)
        y_pred_proba = self.classifier.predict_proba(X_test_features)
        
        # Evaluate
        metrics = self.evaluator.evaluate_model(y_test, y_pred, y_pred_proba, "pipeline_test")
        
        # Assert pipeline completed successfully
        self.assertIsInstance(metrics, dict)
        self.assertIn('accuracy', metrics)
        print(f"End-to-end pipeline test accuracy: {metrics['accuracy']:.4f}")

if __name__ == '__main__':
    unittest.main()