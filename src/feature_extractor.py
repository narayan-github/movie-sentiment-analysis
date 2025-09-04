import numpy as np
import pandas as pd
from typing import List, Tuple, Dict
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import TruncatedSVD
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.corpus import sentiwordnet as swn
from nltk import pos_tag, word_tokenize
import nltk

class FeatureExtractor:
    def __init__(self):
        self._download_nltk_data()
        self.tfidf_vectorizer = None
        self.count_vectorizer = None
        self.sia = SentimentIntensityAnalyzer()
        self.svd = TruncatedSVD(n_components=100, random_state=42)
        
    def _download_nltk_data(self):
        """Download required NLTK data"""
        try:
            nltk.download('sentiwordnet', quiet=True)
            nltk.download('averaged_perceptron_tagger', quiet=True)
            nltk.download('vader_lexicon', quiet=True)
            nltk.download('punkt', quiet=True)
        except Exception as e:
            print(f"Warning: Could not download NLTK data: {e}")
    
    def extract_tfidf_features(self, texts: List[str], max_features: int = 5000, 
                              ngram_range: Tuple[int, int] = (1, 2)) -> np.ndarray:
        """Extract TF-IDF features from texts"""
        if self.tfidf_vectorizer is None:
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=max_features,
                ngram_range=ngram_range,
                min_df=2,
                max_df=0.95,
                stop_words='english'
            )
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)
        else:
            tfidf_matrix = self.tfidf_vectorizer.transform(texts)
        
        return tfidf_matrix.toarray()
    
    def extract_count_features(self, texts: List[str], max_features: int = 5000) -> np.ndarray:
        """Extract count-based features from texts"""
        if self.count_vectorizer is None:
            self.count_vectorizer = CountVectorizer(
                max_features=max_features,
                min_df=2,
                max_df=0.95,
                stop_words='english',
                ngram_range=(1, 2)
            )
            count_matrix = self.count_vectorizer.fit_transform(texts)
        else:
            count_matrix = self.count_vectorizer.transform(texts)
        
        return count_matrix.toarray()
    
    def extract_vader_sentiment_features(self, texts: List[str]) -> np.ndarray:
        """Extract VADER sentiment features"""
        features = []
        
        for text in texts:
            scores = self.sia.polarity_scores(text)
            features.append([
                scores['compound'],
                scores['pos'],
                scores['neu'],
                scores['neg']
            ])
        
        return np.array(features)
    
    def extract_sentiwordnet_features(self, texts: List[str]) -> np.ndarray:
        """Extract SentiWordNet-based features"""
        features = []
        
        for text in texts:
            tokens = word_tokenize(text.lower())
            pos_tags = pos_tag(tokens)
            
            pos_scores = []
            neg_scores = []
            obj_scores = []
            
            for word, pos in pos_tags:
                # Convert POS tag to WordNet POS
                wn_pos = self._get_wordnet_pos(pos)
                if wn_pos:
                    synsets = list(swn.senti_synsets(word, wn_pos))
                    if synsets:
                        # Take average of all synsets
                        pos_score = sum(s.pos_score() for s in synsets) / len(synsets)
                        neg_score = sum(s.neg_score() for s in synsets) / len(synsets)
                        obj_score = sum(s.obj_score() for s in synsets) / len(synsets)
                        
                        pos_scores.append(pos_score)
                        neg_scores.append(neg_score)
                        obj_scores.append(obj_score)
            
            # Calculate aggregated scores
            avg_pos = np.mean(pos_scores) if pos_scores else 0
            avg_neg = np.mean(neg_scores) if neg_scores else 0
            avg_obj = np.mean(obj_scores) if obj_scores else 0
            
            features.append([avg_pos, avg_neg, avg_obj])
        
        return np.array(features)
    
    def _get_wordnet_pos(self, treebank_tag: str) -> str:
        """Convert Treebank POS tag to WordNet POS tag"""
        if treebank_tag.startswith('J'):
            return 'a'  # adjective
        elif treebank_tag.startswith('V'):
            return 'v'  # verb
        elif treebank_tag.startswith('N'):
            return 'n'  # noun
        elif treebank_tag.startswith('R'):
            return 'r'  # adverb
        else:
            return None
    
    def extract_linguistic_features(self, texts: List[str]) -> np.ndarray:
        """Extract linguistic features like length, punctuation, etc."""
        features = []
        
        for text in texts:
            # Basic text statistics
            char_count = len(text)
            word_count = len(text.split())
            avg_word_length = np.mean([len(word) for word in text.split()]) if text.split() else 0
            
            # Punctuation counts
            exclamation_count = text.count('!')
            question_count = text.count('?')
            comma_count = text.count(',')
            period_count = text.count('.')
            
            # Capital letters
            capital_count = sum(1 for c in text if c.isupper())
            capital_ratio = capital_count / len(text) if text else 0
            
            features.append([
                char_count,
                word_count,
                avg_word_length,
                exclamation_count,
                question_count,
                comma_count,
                period_count,
                capital_ratio
            ])
        
        return np.array(features)
    
    def apply_dimensionality_reduction(self, features: np.ndarray, fit: bool = True) -> np.ndarray:
        """Apply SVD for dimensionality reduction"""
        if fit:
            return self.svd.fit_transform(features)
        else:
            return self.svd.transform(features)
    
    def extract_all_features(self, texts: List[str], fit: bool = True) -> np.ndarray:
        """Extract and combine all features"""
        # TF-IDF features
        tfidf_features = self.extract_tfidf_features(texts)
        
        # VADER sentiment features
        vader_features = self.extract_vader_sentiment_features(texts)
        
        # SentiWordNet features
        swn_features = self.extract_sentiwordnet_features(texts)
        
        # Linguistic features
        linguistic_features = self.extract_linguistic_features(texts)
        
        # Combine all features
        all_features = np.hstack([
            tfidf_features,
            vader_features,
            swn_features,
            linguistic_features
        ])
        
        return all_features
    
    def get_feature_names(self) -> List[str]:
        """Get names of all features"""
        feature_names = []
        
        # TF-IDF feature names
        if self.tfidf_vectorizer:
            feature_names.extend([f"tfidf_{name}" for name in self.tfidf_vectorizer.get_feature_names_out()])
        
        # VADER features
        feature_names.extend(['vader_compound', 'vader_pos', 'vader_neu', 'vader_neg'])
        
        # SentiWordNet features
        feature_names.extend(['swn_pos', 'swn_neg', 'swn_obj'])
        
        # Linguistic features
        feature_names.extend([
            'char_count', 'word_count', 'avg_word_length',
            'exclamation_count', 'question_count', 'comma_count',
            'period_count', 'capital_ratio'
        ])
        
        return feature_names