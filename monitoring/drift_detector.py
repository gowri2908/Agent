import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
 
 
class DriftDetector:
 
    def __init__(self, alpha=0.05, psi_bins=10):
        self.alpha = alpha
        self.psi_bins = psi_bins
 
    def ks_test(self, baseline, production):
        results = []
 
        for feature in baseline.columns:
            ks_stat, p_value = ks_2samp(
                baseline[feature],
                production[feature]
            )
 
            results.append({
                "feature": feature,
                "ks_statistic": ks_stat,
                "p_value": p_value,
                "drift_detected": p_value < self.alpha
            })
 
        return pd.DataFrame(results)
 
    def calculate_psi(self, expected, actual):
 
        breakpoints = np.percentile(
            expected,
            np.linspace(0, 100, self.psi_bins + 1)
        )
        breakpoints = np.unique(breakpoints)
 
        expected_counts, _ = np.histogram(expected, bins=breakpoints)
        actual_counts, _ = np.histogram(actual, bins=breakpoints)
 
        expected_percents = expected_counts / len(expected)
        actual_percents = actual_counts / len(actual)
 
        expected_percents = np.where(expected_percents == 0, 0.0001, expected_percents)
        actual_percents = np.where(actual_percents == 0, 0.0001, actual_percents)
 
        psi = np.sum(
            (actual_percents - expected_percents) *
            np.log(actual_percents / expected_percents)
        )
 
        return psi
 
    def psi_test(self, baseline, production):
 
        psi_results = []
 
        for feature in baseline.columns:
            psi_value = self.calculate_psi(
                baseline[feature].values,
                production[feature].values
            )
 
            psi_results.append({
                "feature": feature,
                "psi": psi_value
            })
 
        return pd.DataFrame(psi_results)
 
    def classify_drift(self, row):
 
        if row["psi"] > 0.25:
            return "Severe"
        elif row["psi"] > 0.1:
            return "Moderate"
        elif row["drift_detected"]:
            return "Mild (Statistical)"
        else:
            return "No Drift"
 
    def generate_report(self, baseline, production):
 
        ks_df = self.ks_test(baseline, production)
        psi_df = self.psi_test(baseline, production)
 
        report = ks_df.merge(psi_df, on="feature")
 
        report["drift_severity"] = report.apply(
            self.classify_drift,
            axis=1
        )
 
        return report.sort_values(by="psi", ascending=False)
    
    
    
    
    
    