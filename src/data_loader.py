import pandas as pd
import numpy as np
from sklearn.datasets import fetch_20newsgroups
import nltk
import os
import requests
import tarfile
from typing import Tuple, List

class MovieReviewDataLoader:
    def __init__(self, data_dir: str = "data/"):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        
    def download_imdb_dataset(self) -> bool:
        """Download and extract IMDb movie review dataset"""
        try:
            url = "http://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
            filename = os.path.join(self.data_dir, "aclImdb_v1.tar.gz")
            
            if not os.path.exists(filename):
                print("Downloading IMDb dataset...")
                response = requests.get(url, stream=True)
                with open(filename, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                        
            # Extract tar file
            if not os.path.exists(os.path.join(self.data_dir, "aclImdb")):
                print("Extracting dataset...")
                with tarfile.open(filename, 'r:gz') as tar:
                    tar.extractall(self.data_dir)
                    
            return True
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            return False
    
    def load_imdb_data(self) -> Tuple[List[str], List[int]]:
        """Load IMDb dataset and return reviews and labels"""
        reviews = []
        labels = []
        
        # Load positive and negative reviews
        for sentiment in ['pos', 'neg']:
            label = 1 if sentiment == 'pos' else 0
            train_dir = os.path.join(self.data_dir, 'aclImdb', 'train', sentiment)
            test_dir = os.path.join(self.data_dir, 'aclImdb', 'test', sentiment)
            
            for directory in [train_dir, test_dir]:
                if os.path.exists(directory):
                    for filename in os.listdir(directory):
                        if filename.endswith('.txt'):
                            filepath = os.path.join(directory, filename)
                            with open(filepath, 'r', encoding='utf-8') as f:
                                review = f.read()
                                reviews.append(review)
                                labels.append(label)
        
        return reviews, labels
    
    def create_sample_dataset(self) -> pd.DataFrame:
        """Create a sample dataset for testing purposes"""
        sample_reviews = [
            ("This movie was absolutely fantastic! Great acting and storyline.", 1),
            ("I loved every minute of it. Brilliant cinematography and direction.", 1),
            ("One of the best films I've ever seen. Highly recommended!", 1),
            ("Amazing performances by all actors. A masterpiece!", 1),
            ("Excellent plot with unexpected twists. Must watch!", 1),
            ("This movie was terrible. Poor acting and boring plot.", 0),
            ("Waste of time. Completely disappointing and poorly made.", 0),
            ("I hated this film. Bad dialogue and weak characters.", 0),
            ("Awful movie with no redeeming qualities whatsoever.", 0),
            ("Boring and predictable. Would not recommend to anyone.", 0),
            ("The movie was okay, nothing special but watchable.", 1),
            ("Decent film with some good moments and average acting.", 1),
            ("Not the worst movie, but could have been much better.", 0),
            ("Mixed feelings about this one. Some parts good, others not.", 1),
            ("Great special effects but the story was lacking depth.", 1)
        ]
        
        reviews, labels = zip(*sample_reviews)
        return pd.DataFrame({'review': reviews, 'sentiment': labels})
    
    def load_data(self, use_sample: bool = True) -> pd.DataFrame:
        """Load either sample data or full IMDb dataset"""
        if use_sample:
            return self.create_sample_dataset()
        else:
            if self.download_imdb_dataset():
                reviews, labels = self.load_imdb_data()
                return pd.DataFrame({'review': reviews, 'sentiment': labels})
            else:
                print("Failed to download IMDb dataset, using sample data instead")
                return self.create_sample_dataset()