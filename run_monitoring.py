import pandas as pd
import joblib
 
from monitoring.drift_detector import DriftDetector
from monitoring.performance_monitoring import PerformanceMonitor
from monitoring.root_cause_analyser import RootCauseAnalyzer
from agent.diagnosis_agent import DiagnosisAgent
from agent.decision_engine import DecisionEngine
from agent.retraining_agent import RetrainingAgent

# Load feature datasets
baseline = pd.read_csv("baseline_val_features.csv")
production = pd.read_csv("production_features.csv")
 
# Load labels
baseline_labels = pd.read_csv("baseline_val_labels.csv").squeeze()
production_labels = pd.read_csv("production_labels.csv").squeeze()
 
 
# Load trained model
model = joblib.load("baseline_model.pkl")
scaler = joblib.load("baseline_scaler.pkl")
 
 
# Initialize monitors
drift_detector = DriftDetector()
performance_monitor = PerformanceMonitor()
analyzer=RootCauseAnalyzer()
agent=DiagnosisAgent()
decision_engine = DecisionEngine()
retraining_agent = RetrainingAgent()

#scale the input features
baseline_scaled =pd.DataFrame(scaler.transform(baseline), columns=baseline.columns)
production_scaled = pd.DataFrame(scaler.transform(production), columns=production.columns)
 
# -------- Feature Drift Monitoring --------
drift_report = drift_detector.generate_report(baseline_scaled, production_scaled)
 
print("\nFeature Drift Report\n")
print(drift_report.head(10))
 
 
# -------- Performance Monitoring --------
 
baseline_metrics = performance_monitor.evaluate_model(
    model,
    baseline_scaled,
    baseline_labels
)
 
production_metrics = performance_monitor.evaluate_model(
    model,
    production_scaled,
    production_labels
)
 
performance_report = performance_monitor.compare_performance(
    baseline_metrics,
    production_metrics
)
 
print("\nPerformance Drift Report\n")
print(performance_report)


print("\nRoot Cause Analysis\n")
analysis = analyzer.analyze(drift_report, performance_report)
print(analysis)

print("\nDiagnosis Agent Explanation\n")
diagnosis = agent.diagnose(drift_report.to_string(), performance_report.to_string(), analysis)
print(diagnosis)

action=decision_engine.recommend_action(drift_report, performance_report)
print("\nRecommended Action\n")

print(action)

if "Retrain" in action:
    retraining_agent.retrain()
    


