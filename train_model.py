import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# =========================
# 1. SAMPLE HEART DATA
# =========================
# (In real projects this comes from CSV or hospital data)
data = {
    "age": [45, 54, 65, 34, 50, 60, 40, 70],
    "gender": [1, 0, 1, 0, 1, 1, 0, 1],
    "chest_pain": [3, 2, 4, 1, 3, 4, 2, 4],
    "bp": [130, 140, 150, 120, 135, 160, 125, 170],
    "cholesterol": [230, 250, 300, 180, 240, 280, 200, 320],
    "sugar": [0, 1, 1, 0, 0, 1, 0, 1],
    "ecg": [0, 1, 2, 0, 1, 2, 0, 2],
    "max_hr": [150, 140, 120, 170, 145, 110, 165, 100],
    "exercise_angina": [0, 1, 1, 0, 0, 1, 0, 1],
    "oldpeak": [1.0, 2.5, 3.0, 0.5, 1.2, 2.8, 0.8, 3.5],
    "slope": [2, 1, 0, 2, 1, 0, 2, 0],
    "vessels": [0, 1, 2, 0, 1, 2, 0, 3],
    "thal": [2, 3, 3, 2, 2, 3, 2, 3],
    "target": [0, 1, 1, 0, 0, 1, 0, 1]  # 1 = disease, 0 = no disease
}

df = pd.DataFrame(data)

# =========================
# 2. SPLIT FEATURES & LABEL
# =========================
X = df.drop("target", axis=1)
y = df["target"]

# =========================
# 3. SCALE THE DATA
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================
# 4. TRAIN MODEL
# =========================
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_scaled, y)

# =========================
# 5. SAVE MODEL & SCALER
# =========================
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("✅ Model and Scaler saved successfully!")
