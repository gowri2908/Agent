import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
 
 
class RetrainingAgent:
 
    def retrain(self):
 
        print("\nRetraining model using production data...\n")
 
        # Load production data
        X_prod = pd.read_csv("production_features.csv")
        y_prod = pd.read_csv("production_labels.csv")
 
        # Train new scaler
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_prod)
 
        # Train new model
        model = LogisticRegression(max_iter=1000)
        model.fit(X_scaled, y_prod.values.ravel())
 
        # Save new model
        joblib.dump(model, "retrained_model.pkl")
        joblib.dump(scaler, "retrained_scaler.pkl")
 
        print("New model trained and saved successfully.")
