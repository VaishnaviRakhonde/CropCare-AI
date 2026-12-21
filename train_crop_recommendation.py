
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# ==========================================
# 1. FILE PATHS
# ==========================================

DATA_PATH = os.path.join(
    "crop_recommendation_data",
    "Crop_recommendation.csv"
)

MODEL_DIR = "models"

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "crop_recommendation_model.pkl"
)

CROP_NAMES_PATH = os.path.join(
    MODEL_DIR,
    "recommended_crop_names.txt"
)


# ==========================================
# 2. CHECK DATASET
# ==========================================

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

os.makedirs(MODEL_DIR, exist_ok=True)

print("\nLoading crop recommendation dataset...")

df = pd.read_csv(DATA_PATH)

# Normalize column names
df.columns = df.columns.str.strip().str.lower()

print("\nDataset columns:")
print(df.columns.tolist())

# Required columns
features = [
    "n",
    "p",
    "k",
    "temperature",
    "humidity",
    "ph",
    "rainfall"
]

target = "label"

required_columns = features + [target]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in CSV: {missing_columns}"
    )


# ==========================================
# 3. CLEAN DATA
# ==========================================

df = df[required_columns].copy()

df[target] = df[target].astype(str).str.strip()

for column in features:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

df = df.dropna()

if df.empty:
    raise ValueError("Dataset has no valid rows.")

print("\nDataset shape:", df.shape)

print("\nCrop categories:")
print(sorted(df[target].unique()))


# ==========================================
# 4. PREPARE FEATURES AND TARGET
# ==========================================

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================
# 5. TRAIN RANDOM FOREST MODEL
# ==========================================

print("\nTraining Random Forest model...")

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

model.fit(X_train, y_train)


# ==========================================
# 6. MODEL EVALUATION
# ==========================================

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\n================================")
print("CROP MODEL TRAINING RESULTS")
print("================================")

print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)


# ==========================================
# 7. SAVE TRAINED MODEL
# ==========================================

joblib.dump(model, MODEL_PATH)

crop_names = sorted(y.unique())

with open(
    CROP_NAMES_PATH,
    "w",
    encoding="utf-8"
) as file:
    file.write("\n".join(crop_names))


# ==========================================
# 8. COMPLETION MESSAGE
# ==========================================

print("\n================================")
print("MODEL TRAINING COMPLETED!")
print("================================")

print("Model saved:", MODEL_PATH)
print("Crop names saved:", CROP_NAMES_PATH)
print("Total crop categories:", len(crop_names))

print("\nRecommended crops:")
for crop in crop_names:
    print("-", crop)
