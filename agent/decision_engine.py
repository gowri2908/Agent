class DecisionEngine:
 
    def recommend_action(self, drift_report, performance_report):
 
        severe_drift_features = drift_report[drift_report["drift_detected"] == True]
 
        accuracy_drop = performance_report.loc["accuracy", "change"]
 
        if len(severe_drift_features) > 0 and accuracy_drop < -0.02:
            return "Retrain the model using updated production data."
 
        elif len(severe_drift_features) > 0:
            return "Monitor the system closely. Feature drift detected."
 
        else:
            return "System healthy. No action required."
        
        
        
        
 