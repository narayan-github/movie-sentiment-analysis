import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib
import os

class SentimentClassifier:
    def __init__(self, model_dir: str = "models/"):
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)
        
        self.models = {}
        self.best_model = None
        self.scaler = StandardScaler()
        
    def create_models(self) -> Dict[str, Any]:
        """Create different classification models"""
        models = {
            'naive_bayes': MultinomialNB(),
            'logistic_regression': LogisticRegression(
                random_state=42, 
                max_iter=1000,
                C=1.0,
                solver='liblinear'
            ),
            'svm': SVC(
                random_state=42,
                kernel='rbf',
                C=1.0,
                gamma='scale',
                probability=True
            ),
            'random_forest': RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2
            )
        }
        
        return models
    
    def create_ensemble_model(self, individual_models: Dict[str, Any]) -> VotingClassifier:
        """Create ensemble model using voting classifier"""
        # Filter out scalers and Naive Bayes (which needs special handling)
        estimators = [(name, model) for name, model in individual_models.items() 
                     if not name.endswith('_scaler') and hasattr(model, 'predict') and name != 'naive_bayes']
        
        if not estimators:
            # If no other models, create a simple logistic regression ensemble
            from sklearn.linear_model import LogisticRegression
            lr = LogisticRegression(random_state=42, max_iter=1000)
            estimators = [('logistic_ensemble', lr)]
        
        ensemble = VotingClassifier(
            estimators=estimators,
            voting='soft',
            n_jobs=1  # Reduce parallel jobs to avoid issues
        )
        
        return ensemble
    
    def optimize_hyperparameters(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, Any]:
        """Optimize hyperparameters for each model"""
        param_grids = {
            'logistic_regression': {
                'C': [0.1, 1.0, 10.0],
                'solver': ['liblinear', 'lbfgs']
            },
            'svm': {
                'C': [0.1, 1.0, 10.0],
                'kernel': ['rbf', 'linear'],
                'gamma': ['scale', 'auto']
            },
            'random_forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10]
            }
        }
        
        models = self.create_models()
        optimized_models = {}
        
        for model_name, model in models.items():
            if model_name in param_grids:
                print(f"Optimizing {model_name}...")
                
                # For SVM and other models that need scaling
                if model_name in ['svm', 'logistic_regression']:
                    pipeline = Pipeline([
                        ('scaler', StandardScaler()),
                        ('classifier', model)
                    ])
                    # Adjust parameter names for pipeline
                    param_grid = {f'classifier__{k}': v for k, v in param_grids[model_name].items()}
                else:
                    pipeline = model
                    param_grid = param_grids[model_name]
                
                grid_search = GridSearchCV(
                    pipeline,
                    param_grid,
                    cv=5,
                    scoring='accuracy',
                    n_jobs=-1,
                    verbose=1
                )
                
                grid_search.fit(X_train, y_train)
                optimized_models[model_name] = grid_search.best_estimator_
                print(f"Best parameters for {model_name}: {grid_search.best_params_}")
                print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
            else:
                # For models without hyperparameter tuning
                if model_name == 'naive_bayes':
                    # Naive Bayes doesn't work well with negative values, so no scaling
                    optimized_models[model_name] = model
                else:
                    pipeline = Pipeline([
                        ('scaler', StandardScaler()),
                        ('classifier', model)
                    ])
                    optimized_models[model_name] = pipeline
        
        return optimized_models
    
    def train_models(self, X_train: np.ndarray, y_train: np.ndarray, 
                    optimize: bool = True) -> Dict[str, float]:
        """Train all models and return their cross-validation scores"""
        if optimize:
            self.models = self.optimize_hyperparameters(X_train, y_train)
        else:
            self.models = self.create_models()
        
        cv_scores = {}
        
        # Train individual models
        models_to_train = list(self.models.items())  # Create a copy to avoid iteration issues
        for name, model in models_to_train:
            if name.endswith('_scaler'):  # Skip scaler objects
                continue
                
            print(f"Training {name}...")
            
            try:
                # Special handling for Naive Bayes - ensure positive values
                if name == 'naive_bayes':
                    # Apply min-max scaling to ensure all values are positive
                    from sklearn.preprocessing import MinMaxScaler
                    scaler = MinMaxScaler()
                    X_train_scaled = scaler.fit_transform(X_train)
                    model.fit(X_train_scaled, y_train)
                    # Store scaler for prediction
                    self.models[f'{name}_scaler'] = scaler
                    # Calculate cross-validation score with scaled data
                    from sklearn.pipeline import Pipeline
                    nb_pipeline = Pipeline([('scaler', MinMaxScaler()), ('nb', model)])
                    cv_score = cross_val_score(nb_pipeline, X_train, y_train, cv=3, scoring='accuracy')
                else:
                    # Fit the model normally
                    model.fit(X_train, y_train)
                    # Calculate cross-validation score
                    cv_score = cross_val_score(model, X_train, y_train, cv=3, scoring='accuracy')
                
                cv_scores[name] = cv_score.mean()
                print(f"{name} - CV Score: {cv_score.mean():.4f} (+/- {cv_score.std() * 2:.4f})")
                
            except Exception as e:
                print(f"Error training {name}: {e}")
                # Skip removing models during training to avoid iteration issues
                continue
        
        # Create and train ensemble model
        print("Training ensemble model...")
        ensemble_model = self.create_ensemble_model(self.models)
        ensemble_model.fit(X_train, y_train)
        
        ensemble_cv_score = cross_val_score(ensemble_model, X_train, y_train, cv=5, scoring='accuracy')
        cv_scores['ensemble'] = ensemble_cv_score.mean()
        self.models['ensemble'] = ensemble_model
        
        print(f"Ensemble - CV Score: {ensemble_cv_score.mean():.4f} (+/- {ensemble_cv_score.std() * 2:.4f})")
        
        # Select best model
        best_model_name = max(cv_scores, key=cv_scores.get)
        self.best_model = self.models[best_model_name]
        print(f"\nBest model: {best_model_name} with CV score: {cv_scores[best_model_name]:.4f}")
        
        return cv_scores
    
    def predict(self, X: np.ndarray, use_best_model: bool = True) -> np.ndarray:
        """Make predictions using the specified model"""
        model = self.best_model if use_best_model else self.models.get('ensemble')
        
        if model is None:
            raise ValueError("No trained model available. Please train models first.")
        
        # Check if we need to apply Naive Bayes scaling
        if hasattr(self, 'models') and self.best_model == self.models.get('naive_bayes'):
            if 'naive_bayes_scaler' in self.models:
                X = self.models['naive_bayes_scaler'].transform(X)
        
        return model.predict(X)
    
    def predict_proba(self, X: np.ndarray, use_best_model: bool = True) -> np.ndarray:
        """Get prediction probabilities"""
        model = self.best_model if use_best_model else self.models.get('ensemble')
        
        if model is None:
            raise ValueError("No trained model available. Please train models first.")
        
        # Check if we need to apply Naive Bayes scaling
        if hasattr(self, 'models') and self.best_model == self.models.get('naive_bayes'):
            if 'naive_bayes_scaler' in self.models:
                X = self.models['naive_bayes_scaler'].transform(X)
        
        return model.predict_proba(X)
    
    def save_models(self, filename_prefix: str = "sentiment_model") -> None:
        """Save trained models to disk"""
        for name, model in self.models.items():
            filename = f"{filename_prefix}_{name}.joblib"
            filepath = os.path.join(self.model_dir, filename)
            joblib.dump(model, filepath)
            print(f"Saved {name} model to {filepath}")
    
    def load_model(self, model_name: str, filename_prefix: str = "sentiment_model") -> None:
        """Load a specific model from disk"""
        filename = f"{filename_prefix}_{model_name}.joblib"
        filepath = os.path.join(self.model_dir, filename)
        
        if os.path.exists(filepath):
            self.models[model_name] = joblib.load(filepath)
            print(f"Loaded {model_name} model from {filepath}")
        else:
            print(f"Model file {filepath} not found")
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about trained models"""
        info = {}
        
        for name, model in self.models.items():
            info[name] = {
                'type': type(model).__name__,
                'parameters': model.get_params() if hasattr(model, 'get_params') else 'N/A'
            }
        
        return info