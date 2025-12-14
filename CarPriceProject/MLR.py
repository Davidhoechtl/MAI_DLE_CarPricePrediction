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
import matplotlib.pyplot as plt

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

print(importance_df.head(20))

# Create a copy for plotting to avoid modifying the original DF
df_plot = importance_df.copy()
df_plot["abs_coef"] = df_plot["Coefficient"].abs()

# Select top 20 features by absolute coefficient value
top_n = 20
df_plot = df_plot.sort_values("abs_coef", ascending=True).tail(top_n)

plt.figure(figsize=(10, 8))
sns.set_style("whitegrid")

# Color bars based on positive or negative coefficient
colors = ["tab:blue" if c >= 0 else "tab:orange" for c in df_plot["Coefficient"]]

bars = plt.barh(df_plot["Feature"], df_plot["Coefficient"], color=colors, edgecolor="black", alpha=0.8)

plt.xlabel("Coefficient Value")
plt.title(f"Top {top_n} Feature Importances (Linear Regression Coefficients)")
plt.axvline(x=0, color='black', linestyle='--', linewidth=0.8)

plt.tight_layout()
plt.show()

import shap
# === SHAP Analysis ===
print("\n=== Calculating SHAP Values ===")

# 1. Extract the regressor and preprocessor from the pipeline
regressor = model.named_steps["regressor"]
preprocessor_step = model.named_steps["preprocessor"]

# 2. Transform X_train and X_test to the numeric format the model actually sees
X_train_trans = preprocessor_step.transform(X_train)
X_test_trans = preprocessor_step.transform(X_test)

# Convert sparse matrices (from OneHotEncoder) to dense arrays for SHAP
if hasattr(X_train_trans, "toarray"):
    X_train_trans = X_train_trans.toarray()
    X_test_trans = X_test_trans.toarray()

# 3. Initialize LinearExplainer
# We pass the regressor and the training data (as background distribution)
explainer = shap.LinearExplainer(regressor, X_train_trans)

# 4. Calculate SHAP values for the test set
shap_values = explainer.shap_values(X_test_trans)

# 5. Generate Summary Plot
plt.figure()
plt.title("SHAP Summary Plot")
shap.summary_plot(shap_values, X_test_trans, feature_names=feature_names)
plt.show()