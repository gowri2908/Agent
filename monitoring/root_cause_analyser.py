class RootCauseAnalyzer:
 
    def analyze(self, drift_report, performance_report):
 
        severe_features = drift_report[
            drift_report["drift_severity"] == "Severe"
        ]["feature"].tolist()
 
        moderate_features = drift_report[
            drift_report["drift_severity"] == "Moderate"
        ]["feature"].tolist()
 
        accuracy_drop = performance_report.loc["accuracy", "change"]
 
        analysis = []
 
        if accuracy_drop < -0.02:
            analysis.append(
                f"Model accuracy dropped by {abs(accuracy_drop):.3f}."
            )
 
        if severe_features:
            analysis.append(
                "Severe feature drift detected in: "
                + ", ".join(severe_features)
            )
 
        if moderate_features:
            analysis.append(
                "Moderate drift detected in: "
                + ", ".join(moderate_features)
            )
 
        if severe_features and accuracy_drop < -0.02:
            analysis.append(
                "Feature drift is likely responsible for the performance degradation."
            )
 
        if not analysis:
            analysis.append(
                "No significant issues detected."
            )
 
        return "\n".join(analysis)
    
    
 