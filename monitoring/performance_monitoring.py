import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
 
 
class PerformanceMonitor:
 
    def evaluate_model(self, model, X, y):
 
        predictions = model.predict(X)
 
        accuracy = accuracy_score(y, predictions)
        precision = precision_score(y, predictions)
        recall = recall_score(y, predictions)
        f1 = f1_score(y, predictions)
 
        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        }
 
    def compare_performance(self, baseline_metrics, production_metrics):
 
        comparison = {}
 
        for metric in baseline_metrics:
 
            comparison[metric] = {
                "baseline": baseline_metrics[metric],
                "production": production_metrics[metric],
                "change": production_metrics[metric] - baseline_metrics[metric]
            }
 
        return pd.DataFrame(comparison).T
    
performance_monitor = PerformanceMonitor()



