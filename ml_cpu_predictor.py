"""
ML-Based CPU Workload Predictor (v3 -- Real Google Cluster Data)
================================================================
A Random Forest model trained on REAL Google Cluster Trace data.
Predicts the next CPU usage value given the last 4 time-steps.

DATASET SOURCE:
  This model is trained on 'google_cluster_cpu_dataset.csv', which
  contains real-world CPU telemetry from Google's Borg clusters.
  The dataset has been cleaned and balanced to include diverse
  workload patterns (stable, moderate, and spiky).

ML Pipeline:
  1. Load 'google_cluster_cpu_dataset.csv' (Real Traces)
  2. Features: [cpu_t4, cpu_t3, cpu_t2, cpu_t1]
  3. Target:   cpu_next
  4. Model:    RandomForestRegressor
  5. Metrics:  MAE, RMSE, R2, Feature Importances

Usage:
    # Standalone: train and evaluate
    python ml_cpu_predictor.py

    # Imported by the VM simulator:
    from ml_cpu_predictor import train_model, predict_next_cpu
    model = train_model(verbose=False)
    predicted = predict_next_cpu(model, [3.5, 4.2, 3.8, 4.0])

Author : Research Prototype
Date   : 2026-04-14 (v3)
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os
import warnings

warnings.filterwarnings('ignore')

# ================================================================
# Configuration
# ================================================================
DATASET_FILE = "google_cluster_cpu_dataset.csv"
WINDOW_SIZE  = 4          # fixed by dataset structure
RANDOM_SEED  = 42         # reproducibility
TEST_SPLIT   = 0.2        # 20% for testing


# ================================================================
# Step 1: Load Real Google Cluster Dataset
# ================================================================
def load_real_dataset(file_path: str = DATASET_FILE):
    """
    Load the preprocessed Google Cluster CPU dataset.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file '{file_path}' not found. Please run extract_cluster_data.py first.")

    df = pd.read_csv(file_path)
    
    # Features: past 4 steps
    X = df[['cpu_t4', 'cpu_t3', 'cpu_t2', 'cpu_t1']].values
    # Target: next step
    y = df['cpu_next'].values
    
    return X, y


# ================================================================
# Step 2: Train Random Forest Regressor
# ================================================================
def train_model(X=None, y=None, 
                test_size: float = TEST_SPLIT,
                seed: int = RANDOM_SEED,
                verbose: bool = True):
    """
    Train a Random Forest Regressor on REAL Google Cluster data.
    """
    def _print(*args, **kwargs):
        if verbose:
            print(*args, **kwargs)

    # Load real data if not provided
    if X is None or y is None:
        _print("=" * 60)
        _print("  STEP 1: Loading REAL Google Cluster CPU dataset")
        _print("=" * 60)
        X, y = load_real_dataset()
        _print(f"  Loaded {len(X)} samples from {DATASET_FILE}")
        _print(f"  Input shape : {X.shape} (last 4 steps)")
        _print(f"  Output shape: {y.shape} (next step)")
        _print()

    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )

    _print("=" * 60)
    _print("  STEP 2: Training Random Forest (Real Traces)")
    _print("=" * 60)
    _print(f"    Training samples : {len(X_train)}")
    _print(f"    Testing samples  : {len(X_test)}")

    # Create and train the model
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        random_state=seed,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # Evaluate on test set
    y_pred = model.predict(X_test)
    y_pred = np.clip(y_pred, 0, 100)

    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)

    _print()
    _print(f"    Model Accuracy (on REAL test set):")
    _print(f"      MAE  (Mean Absolute Error) : {mae:.4f}%")
    _print(f"      RMSE (Root Mean Sq. Error)  : {rmse:.4f}%")
    _print(f"      R2 Score                   : {r2:.4f}")
    _print()

    # Feature importance
    importances = model.feature_importances_
    _print(f"    Feature Importance (Temporal contribution):")
    for i, imp in enumerate(importances):
        label = f"t-{WINDOW_SIZE - i}"
        bar = "#" * int(imp * 40)
        _print(f"      {label} : {imp:.3f}  {bar}")
    _print()

    return model


# ================================================================
# Step 3: Prediction Function
# ================================================================
def predict_next_cpu(model, history: list) -> float:
    """
    Predict next CPU usage using the trained RF model.
    """
    if len(history) != WINDOW_SIZE:
        raise ValueError(f"Expected {WINDOW_SIZE} values, got {len(history)}")

    X_input = np.array(history).reshape(1, -1)
    prediction = model.predict(X_input)[0]
    
    # Ensure physical validity
    prediction = max(0.0, min(100.0, prediction))
    return round(float(prediction), 4)


# ================================================================
# Main (Evaluation)
# ================================================================
if __name__ == "__main__":
    model = train_model(verbose=True)
    
    print("=" * 60)
    print("  Model Test Cases (Real-world patterns)")
    print("=" * 60)
    test_cases = [
        ("Stable Low Load",   [0.05, 0.05, 0.05, 0.05]),
        ("Sudden Spike",      [0.10, 0.10, 0.10, 5.50]),
        ("Gradual Ramp Up",   [1.20, 1.50, 1.80, 2.10]),
        ("Workload Drop",     [8.50, 6.20, 4.10, 2.50]),
    ]
    
    for desc, history in test_cases:
        pred = predict_next_cpu(model, history)
        print(f"  {desc:<20} : {history} -> Predicted: {pred:.2f}%")
