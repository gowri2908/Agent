# AI ML Debugging Agent
 
An intelligent monitoring system that detects ML model failures, diagnoses root causes using LLMs, and automatically retrains models when drift occurs.
 
## Problem
 
Machine learning models in production often degrade due to data drift and distribution changes. Detecting and diagnosing these failures manually is time-consuming.
 
This project builds an **AI agent that automatically monitors, diagnoses, and resolves ML model failures.**
 
## System Architecture
 
![Architecture](architecture.png)
 
## Features
 
- Feature drift detection using KS test
- PSI (Population Stability Index) analysis
- Model performance monitoring
- Root cause analysis
- LLM-based diagnosis agent (Llama3 via Ollama)
- Decision engine for corrective actions
- Automatic model retraining
 
## Tech Stack
 
- Python
- Scikit-learn
- Pandas
- NumPy
- LangChain
- Ollama
- Llama3
 
## Example Output
 
Feature drift detected in: mean_texture, mean_radius, mean_area
 
Diagnosis Agent Explanation:
Feature drift caused distribution shift leading to performance degradation.
 
Recommended Action:
Retrain the model using updated production data.
 