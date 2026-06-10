import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv('Project_Nova_GrabHack2025/data/raw/simulated_grab_partners.csv')

X = df.drop(['credit_default', 'partner_id'], axis=1)
y = df['credit_default']
partner_ids = df['partner_id']

X_temp, X_test, y_temp, y_test, ids_temp, ids_test = train_test_split(
    X, y, partner_ids, test_size=0.15, stratify=y, random_state=42)

X_train, X_val, y_train, y_val, ids_train, ids_val = train_test_split(
    X_temp, y_temp, ids_temp, test_size=0.176, stratify=y_temp, random_state=42)

train_df = pd.concat([ids_train, X_train, y_train], axis=1)
val_df = pd.concat([ids_val, X_val, y_val], axis=1)
test_df = pd.concat([ids_test, X_test, y_test], axis=1)

train_df.to_csv('Project_Nova_GrabHack2025/data/processed/train_data.csv', index=False)
val_df.to_csv('Project_Nova_GrabHack2025/data/processed/validation_data.csv', index=False)
test_df.to_csv('Project_Nova_GrabHack2025/data/processed/test_data.csv', index=False)

print("Data splits created and saved successfully.")
