import pandas as pd
import numpy as np
import zipfile
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor

# =============================
# LOAD DATA
# =============================

zip_path = "Zomato Dataset.csv.zip"
extract_path = "zomato_data"

os.makedirs(extract_path, exist_ok=True)

csv_file_name = "Zomato Dataset.csv"
csv_path = os.path.join(extract_path, csv_file_name)

# Extract only once
if not os.path.exists(csv_path):
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_path)

print("Using CSV:", csv_path)

df = pd.read_csv(csv_path)

print("\nDataset Shape:", df.shape)
print("\nColumns:", df.columns.tolist())

# =============================
# BASIC CLEANING
# =============================

drop_cols = [c for c in df.columns if "id" in c.lower() or "name" in c.lower()]
df = df.drop(columns=drop_cols, errors="ignore")

# =============================
# FEATURE ENGINEERING
# =============================

print("\nApplying Feature Engineering...")

# ---------- DISTANCE FEATURE ----------
def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    c = 2*np.arcsin(np.sqrt(a))
    return R*c

df["distance_km"] = haversine(
    df["Restaurant_latitude"],
    df["Restaurant_longitude"],
    df["Delivery_location_latitude"],
    df["Delivery_location_longitude"]
)

# =============================
# SAFE TIME PARSING (NO WARNINGS + NO ROW LOSS)
# =============================

# =============================
# FINAL ZERO-WARNING TIME PARSING
# =============================

def normalize_time(t):
    if pd.isna(t):
        return np.nan
    
    t = str(t).strip()
    
    if t == "" or t.lower() == "nan":
        return np.nan
    
    parts = t.split(":")
    
    # If HH:MM → convert to HH:MM:00
    if len(parts) == 2:
        return f"{parts[0].zfill(2)}:{parts[1].zfill(2)}:00"
    
    # If already HH:MM:SS
    if len(parts) == 3:
        return f"{parts[0].zfill(2)}:{parts[1].zfill(2)}:{parts[2].zfill(2)}"
    
    return np.nan


# Normalize first
df["Time_Orderd"] = df["Time_Orderd"].apply(normalize_time)
df["Time_Order_picked"] = df["Time_Order_picked"].apply(normalize_time)

# Now parse with FIXED format (no warning possible)
df["Time_Orderd"] = pd.to_datetime(
    df["Time_Orderd"],
    format="%H:%M:%S",
    errors="coerce"
)

df["Time_Order_picked"] = pd.to_datetime(
    df["Time_Order_picked"],
    format="%H:%M:%S",
    errors="coerce"
)


# =============================
# TIME FEATURES
# =============================

df["order_hour"] = df["Time_Orderd"].dt.hour

df["prep_time"] = (
    df["Time_Order_picked"] - df["Time_Orderd"]
).dt.total_seconds() / 60

df["is_peak_hour"] = df["order_hour"].apply(
    lambda x: 1 if pd.notnull(x) and 18 <= x <= 22 else 0
)

# =============================
# TRAFFIC FEATURE
# =============================

traffic_map = {
    "Low": 1,
    "Medium": 2,
    "High": 3,
    "Jam": 4
}

df["traffic_num"] = df["Road_traffic_density"].map(traffic_map)

# =============================
# WEATHER FEATURE
# =============================

df["bad_weather"] = df["Weather_conditions"].isin(
    ["Stormy", "Fog", "Sandstorms"]
).astype(int)

# =============================
# INTERACTION FEATURE
# =============================

df["distance_traffic"] = df["distance_km"] * df["traffic_num"]

# =============================
# DROP RAW TIME COLUMNS
# =============================

df = df.drop(columns=["Time_Orderd", "Time_Order_picked"], errors="ignore")

# =============================
# REMOVE MISSING VALUES
# =============================

df = df.dropna()

print("\nAfter Cleaning Shape:", df.shape)

# =============================
# TARGET COLUMN
# =============================

target_col = "Time_taken (min)"

# =============================
# ENCODE CATEGORICAL
# =============================

df = pd.get_dummies(df, drop_first=True)

# =============================
# TRAIN TEST SPLIT
# =============================

X = df.drop(columns=[target_col])
y = df[target_col]

print("\nTotal Features After FE:", X.shape[1])

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# =============================
# MODEL
# =============================

model = RandomForestRegressor(
    n_estimators=300,
    max_depth=18,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# =============================
# PREDICT
# =============================

y_pred = model.predict(X_test)

# =============================
# EVALUATE
# =============================

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n===== MODEL PERFORMANCE =====")
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

# =============================
# FEATURE IMPORTANCE
# =============================

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)

print("\nTop Feature Importances:")
print(feature_importance.head(15))

# =============================
# SAMPLE PREDICTIONS
# =============================

comparison = pd.DataFrame({
    "Actual": y_test.values[:10],
    "Predicted": y_pred[:10]
})

print("\nSample Predictions:")
print(comparison)

import matplotlib.pyplot as plt

plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Delivery Time")
plt.ylabel("Predicted Delivery Time")
plt.title("Actual vs Predicted Delivery Time")
plt.show()
