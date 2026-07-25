import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

print("Loading data...")
df = pd.read_csv('daily_features.csv')
truth_df = pd.read_csv('ground_truth.csv')

print("Calculating behavioral baselines (Z-scores)...")
numeric_cols = ['total_events', 'login_count', 'file_access_count', 
                'restricted_files_accessed', 'off_hours_events', 'data_transfer_mb']

df_baseline = df.copy()
for col in numeric_cols:
    df_baseline[f'{col}_user_zscore'] = df.groupby('user_id')[col].transform(
        lambda x: (x - x.mean()) / (x.std() + 1e-9)
    )

features_to_drop = ['user_id', 'date', 'role', 'dept']
X = df_baseline.drop(columns=features_to_drop)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Training Isolation Forest Model...")
iso_forest = IsolationForest(n_estimators=150, contamination=0.09, random_state=42)
iso_forest.fit(X_scaled)

raw_scores = iso_forest.decision_function(X_scaled)
severity_scores = 100 * (raw_scores.max() - raw_scores) / (raw_scores.max() - raw_scores.min())

df_baseline['is_anomaly_pred'] = iso_forest.predict(X_scaled)
df_baseline['is_anomaly_pred'] = df_baseline['is_anomaly_pred'].map({-1: 1, 1: 0})
df_baseline['severity_score'] = np.round(severity_scores, 1)

results = pd.merge(
    df_baseline, 
    truth_df[['user_id', 'date', 'is_anomaly', 'anomaly_type']], 
    on=['user_id', 'date'], 
    how='left'
)

tn, fp, fn, tp = confusion_matrix(results['is_anomaly'], results['is_anomaly_pred']).ravel()
fpr = fp / (fp + tn)

print(f"\n--- EVALUATION METRICS ---")
print(f"False Positive Rate (FPR): {fpr:.4f} ({(fpr*100):.2f}%)")
print("\nClassification Report:")
print(classification_report(results['is_anomaly'], results['is_anomaly_pred']))

final_export_cols = ['user_id', 'date', 'role', 'dept', 'is_anomaly_pred', 'severity_score', 'anomaly_type', 'data_transfer_mb', 'file_access_count']
results[final_export_cols].to_csv('scored_threats.csv', index=False)
print("\nPipeline complete! Saved 'scored_threats.csv' for the dashboard.")