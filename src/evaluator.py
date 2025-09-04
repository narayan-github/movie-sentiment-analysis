import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Any
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve
)
from sklearn.model_selection import learning_curve
import os

class ModelEvaluator:
    def __init__(self, results_dir: str = "results/"):
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)
        self.evaluation_results = {}
        
    def evaluate_model(self, y_true: np.ndarray, y_pred: np.ndarray, 
                      y_pred_proba: np.ndarray = None, model_name: str = "model") -> Dict[str, float]:
        """Comprehensive model evaluation"""
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, average='weighted')
        metrics['recall'] = recall_score(y_true, y_pred, average='weighted')
        metrics['f1_score'] = f1_score(y_true, y_pred, average='weighted')
        
        # Per-class metrics
        metrics['precision_pos'] = precision_score(y_true, y_pred, pos_label=1)
        metrics['recall_pos'] = recall_score(y_true, y_pred, pos_label=1)
        metrics['f1_pos'] = f1_score(y_true, y_pred, pos_label=1)
        
        metrics['precision_neg'] = precision_score(y_true, y_pred, pos_label=0)
        metrics['recall_neg'] = recall_score(y_true, y_pred, pos_label=0)
        metrics['f1_neg'] = f1_score(y_true, y_pred, pos_label=0)
        
        # AUC if probabilities are provided
        if y_pred_proba is not None and y_pred_proba.shape[1] == 2:
            fpr, tpr, _ = roc_curve(y_true, y_pred_proba[:, 1])
            metrics['auc_roc'] = auc(fpr, tpr)
            
            precision, recall, _ = precision_recall_curve(y_true, y_pred_proba[:, 1])
            metrics['auc_pr'] = auc(recall, precision)
        
        # Store results
        self.evaluation_results[model_name] = {
            'metrics': metrics,
            'y_true': y_true,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
        
        return metrics
    
    def print_evaluation_report(self, model_name: str) -> None:
        """Print detailed evaluation report"""
        if model_name not in self.evaluation_results:
            print(f"No evaluation results found for {model_name}")
            return
        
        results = self.evaluation_results[model_name]
        metrics = results['metrics']
        y_true = results['y_true']
        y_pred = results['y_pred']
        
        print(f"\n{'='*50}")
        print(f"EVALUATION REPORT FOR {model_name.upper()}")
        print(f"{'='*50}")
        
        print(f"\nOverall Metrics:")
        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1-Score:  {metrics['f1_score']:.4f}")
        
        if 'auc_roc' in metrics:
            print(f"AUC-ROC:   {metrics['auc_roc']:.4f}")
            print(f"AUC-PR:    {metrics['auc_pr']:.4f}")
        
        print(f"\nPer-Class Metrics:")
        print(f"Positive Class (1):")
        print(f"  Precision: {metrics['precision_pos']:.4f}")
        print(f"  Recall:    {metrics['recall_pos']:.4f}")
        print(f"  F1-Score:  {metrics['f1_pos']:.4f}")
        
        print(f"Negative Class (0):")
        print(f"  Precision: {metrics['precision_neg']:.4f}")
        print(f"  Recall:    {metrics['recall_neg']:.4f}")
        print(f"  F1-Score:  {metrics['f1_neg']:.4f}")
        
        print(f"\nDetailed Classification Report:")
        print(classification_report(y_true, y_pred, target_names=['Negative', 'Positive']))
    
    def plot_confusion_matrix(self, model_name: str, save_plot: bool = True) -> None:
        """Plot confusion matrix"""
        if model_name not in self.evaluation_results:
            print(f"No evaluation results found for {model_name}")
            return
        
        results = self.evaluation_results[model_name]
        y_true = results['y_true']
        y_pred = results['y_pred']
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Negative', 'Positive'],
                   yticklabels=['Negative', 'Positive'])
        plt.title(f'Confusion Matrix - {model_name}')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        
        if save_plot:
            plt.savefig(os.path.join(self.results_dir, f'confusion_matrix_{model_name}.png'), 
                       dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_roc_curve(self, model_names: List[str] = None, save_plot: bool = True) -> None:
        """Plot ROC curves for specified models"""
        if model_names is None:
            model_names = list(self.evaluation_results.keys())
        
        plt.figure(figsize=(10, 8))
        
        for model_name in model_names:
            if (model_name in self.evaluation_results and 
                self.evaluation_results[model_name]['y_pred_proba'] is not None):
                
                results = self.evaluation_results[model_name]
                y_true = results['y_true']
                y_pred_proba = results['y_pred_proba']
                
                fpr, tpr, _ = roc_curve(y_true, y_pred_proba[:, 1])
                auc_score = auc(fpr, tpr)
                
                plt.plot(fpr, tpr, linewidth=2, 
                        label=f'{model_name} (AUC = {auc_score:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        if save_plot:
            plt.savefig(os.path.join(self.results_dir, 'roc_curves.png'), 
                       dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_precision_recall_curve(self, model_names: List[str] = None, save_plot: bool = True) -> None:
        """Plot Precision-Recall curves"""
        if model_names is None:
            model_names = list(self.evaluation_results.keys())
        
        plt.figure(figsize=(10, 8))
        
        for model_name in model_names:
            if (model_name in self.evaluation_results and 
                self.evaluation_results[model_name]['y_pred_proba'] is not None):
                
                results = self.evaluation_results[model_name]
                y_true = results['y_true']
                y_pred_proba = results['y_pred_proba']
                
                precision, recall, _ = precision_recall_curve(y_true, y_pred_proba[:, 1])
                auc_score = auc(recall, precision)
                
                plt.plot(recall, precision, linewidth=2, 
                        label=f'{model_name} (AUC = {auc_score:.3f})')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curves')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        
        if save_plot:
            plt.savefig(os.path.join(self.results_dir, 'pr_curves.png'), 
                       dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_learning_curve(self, model, X, y, model_name: str, save_plot: bool = True) -> None:
        """Plot learning curve to analyze overfitting"""
        train_sizes, train_scores, val_scores = learning_curve(
            model, X, y, cv=5, n_jobs=-1,
            train_sizes=np.linspace(0.1, 1.0, 10),
            scoring='accuracy'
        )
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        plt.figure(figsize=(10, 6))
        plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training Score')
        plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
        
        plt.plot(train_sizes, val_mean, 'o-', color='red', label='Validation Score')
        plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.1, color='red')
        
        plt.xlabel('Training Set Size')
        plt.ylabel('Accuracy Score')
        plt.title(f'Learning Curve - {model_name}')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        
        if save_plot:
            plt.savefig(os.path.join(self.results_dir, f'learning_curve_{model_name}.png'), 
                       dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def compare_models(self, metric: str = 'accuracy') -> pd.DataFrame:
        """Compare all models based on a specific metric"""
        comparison_data = []
        
        for model_name, results in self.evaluation_results.items():
            metrics = results['metrics']
            if metric in metrics:
                comparison_data.append({
                    'Model': model_name,
                    'Metric': metric,
                    'Score': metrics[metric]
                })
        
        df = pd.DataFrame(comparison_data)
        df = df.sort_values('Score', ascending=False)
        
        return df
    
    def save_results_to_csv(self, filename: str = 'evaluation_results.csv') -> None:
        """Save all evaluation results to CSV"""
        all_results = []
        
        for model_name, results in self.evaluation_results.items():
            metrics = results['metrics']
            row = {'model': model_name}
            row.update(metrics)
            all_results.append(row)
        
        df = pd.DataFrame(all_results)
        filepath = os.path.join(self.results_dir, filename)
        df.to_csv(filepath, index=False)
        print(f"Results saved to {filepath}")
    
    def get_best_model(self, metric: str = 'accuracy') -> str:
        """Get the name of the best performing model"""
        best_score = -1
        best_model = None
        
        for model_name, results in self.evaluation_results.items():
            score = results['metrics'].get(metric, -1)
            if score > best_score:
                best_score = score
                best_model = model_name
        
        return best_model