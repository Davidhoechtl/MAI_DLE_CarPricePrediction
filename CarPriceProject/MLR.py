from datasets import load_dataset
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import seaborn as sns

# === Load and preprocess ===
ds = load_dataset("VarunKumarGupta2003/Car-Price-Dataset")
# Concatenate all available splits into one DataFrame
df = pd.concat([split.to_pandas() for split in ds.values()], ignore_index=True)

numeric_cols = ["Year", "Engine Size", "Mileage", "Price"]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')
df = df.dropna(subset=numeric_cols)

# === Define features and target ===
target = "Price"
categorical_features = ["Fuel Type", "Transmission"]  # adjust depending on dataset
numeric_features = ["Year", "Engine Size", "Mileage"]

X = df[categorical_features + numeric_features]
y = df[target]

# === Split into train/test ===
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# === Preprocessing pipeline ===
numeric_transformer = Pipeline(steps=[
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# === Build full model pipeline ===
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

# === Train model ===
model.fit(X_train, y_train)

# === Evaluate ===
y_pred = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("✅ Model Evaluation:")
print(f"RMSE: {rmse:,.2f}")
print(f"R² Score: {r2:.3f}")

# === Example prediction ===
example = X_test.iloc[:3]
predictions = model.predict(example)
print("\nExample Predictions:")
for i, p in enumerate(predictions):
    print(f"Predicted Price: {p:,.0f} | Actual Price: {y_test.iloc[i]:,.0f}")

# === Evaluation of Features ===
corr_matrix = df[["Year", "Engine Size", "Mileage", "Price"]].corr()
print(corr_matrix["Price"].sort_values(ascending=False))
# === Plot Heatmap ===

# Extract coefficients after preprocessing
feature_names = model.named_steps["preprocessor"].get_feature_names_out()
coefs = model.named_steps["regressor"].coef_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefs
}).sort_values(by="Coefficient", ascending=False)

print(importance_df.head(10))
print(importance_df.tail(10))