import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Set seed for reproducibility
np.random.seed(42)
users = [f'EMP00{i}' for i in range(1, 9)]
start_date = datetime(2026, 6, 25)
dates = [start_date + timedelta(days=i) for i in range(30)]

data, truth = [], []

for user in users:
    for day, date in enumerate(dates):
        # Baseline behavior
        login = np.random.randint(1, 4)
        file_acc = np.random.randint(10, 50)
        rest_acc = np.random.randint(0, 2)
        off_hr = 0
        transfer = np.random.uniform(5.0, 50.0)
        is_anomaly, anom_type = 0, 'None'

        # Inject Anomalies
        if user == 'EMP004' and day >= 25: 
            # Pattern 1: Departing employee sweep (last 5 days)
            file_acc = np.random.randint(150, 300)
            rest_acc = np.random.randint(10, 30)
            is_anomaly, anom_type = 1, 'Departing employee sweep'
            
        elif user == 'EMP006' and day in [5, 12, 19, 26]: 
            # Pattern 2: Off-hour exfiltration (huge spikes on specific days)
            off_hr = np.random.randint(5, 15)
            transfer = np.random.uniform(700.0, 900.0)
            is_anomaly, anom_type = 1, 'Off-hour exfiltration'
            
        elif user == 'EMP008': 
            # Pattern 3: Incremental slow leak
            transfer += (day * 15) 
            if day >= 15:
                is_anomaly, anom_type = 1, 'Incremental exfiltration'

        total_events = login + file_acc + rest_acc + off_hr
        date_str = date.strftime('%Y-%m-%d')
        
        data.append([user, date_str, 'IT', 'Tech', total_events, login, file_acc, rest_acc, off_hr, transfer])
        truth.append([user, date_str, is_anomaly, anom_type])

# Save to CSV
df = pd.DataFrame(data, columns=['user_id', 'date', 'role', 'dept', 'total_events', 'login_count', 'file_access_count', 'restricted_files_accessed', 'off_hours_events', 'data_transfer_mb'])
df_truth = pd.DataFrame(truth, columns=['user_id', 'date', 'is_anomaly', 'anomaly_type'])

df.to_csv('daily_features.csv', index=False)
df_truth.to_csv('ground_truth.csv', index=False)
print("Success! Created 'daily_features.csv' and 'ground_truth.csv'.")