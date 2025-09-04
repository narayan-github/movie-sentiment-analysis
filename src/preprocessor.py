import re
import string
import nltk
import pandas as pd
from typing import List, Tuple
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split

class TextPreprocessor:
    def __init__(self):
        self._download_nltk_data()
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        self.stemmer = PorterStemmer()
        
    def _download_nltk_data(self):
        """Download required NLTK data"""
        try:
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)
            nltk.download('wordnet', quiet=True)
            nltk.download('vader_lexicon', quiet=True)
            nltk.download('omw-1.4', quiet=True)
            nltk.download('averaged_perceptron_tagger', quiet=True)
        except Exception as e:
            print(f"Warning: Could not download NLTK data: {e}")
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        # Convert to lowercase
        text = text.lower()
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove URLs
        text = re.sub(r'http\S+', '', text)
        
        # Remove mentions and hashtags
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Remove extra whitespaces
        text = re.sub(r'\s+', ' ', text)
        
        # Remove punctuation except for negation contractions
        text = re.sub(r"[^\w\s']", '', text)
        
        return text.strip()
    
    def tokenize_text(self, text: str) -> List[str]:
        """Tokenize text into words"""
        tokens = word_tokenize(text)
        return tokens
    
    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """Remove stopwords from tokens"""
        # Keep some negation words that are typically stopwords
        negation_words = {'not', 'no', 'never', 'neither', 'nowhere', 'nothing'}
        filtered_tokens = []
        
        for token in tokens:
            if token not in self.stop_words or token in negation_words:
                filtered_tokens.append(token)
                
        return filtered_tokens
    
    def lemmatize_tokens(self, tokens: List[str]) -> List[str]:
        """Lemmatize tokens"""
        return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def stem_tokens(self, tokens: List[str]) -> List[str]:
        """Stem tokens"""
        return [self.stemmer.stem(token) for token in tokens]
    
    def preprocess_text(self, text: str, use_stemming: bool = False) -> str:
        """Complete text preprocessing pipeline"""
        # Clean text
        cleaned_text = self.clean_text(text)
        
        # Tokenize
        tokens = self.tokenize_text(cleaned_text)
        
        # Remove stopwords
        tokens = self.remove_stopwords(tokens)
        
        # Apply stemming or lemmatization
        if use_stemming:
            tokens = self.stem_tokens(tokens)
        else:
            tokens = self.lemmatize_tokens(tokens)
        
        # Join tokens back to text
        processed_text = ' '.join(tokens)
        
        return processed_text
    
    def preprocess_dataframe(self, df: pd.DataFrame, text_column: str = 'review') -> pd.DataFrame:
        """Preprocess entire dataframe"""
        df_copy = df.copy()
        df_copy['processed_text'] = df_copy[text_column].apply(self.preprocess_text)
        return df_copy
    
    def split_data(self, X, y, test_size: float = 0.3, random_state: int = 42) -> Tuple:
        """Split data into train and test sets"""
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)