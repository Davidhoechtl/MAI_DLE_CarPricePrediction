from datasets import load_dataset
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
import shap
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

mlp_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("mlp", MLPRegressor(
        hidden_layer_sizes=(256, 64),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        learning_rate="adaptive",
        max_iter=1000,
        early_stopping=True,
        random_state=42
    ))
])

# Ensure y is 1D numeric array
y_train_array = np.asarray(y_train).ravel()
y_test_array = np.asarray(y_test).ravel()

mlp_pipeline.fit(X_train, y_train_array)

y_pred = mlp_pipeline.predict(X_test)
mse = mean_squared_error(y_test_array, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test_array, y_pred)

print(f"MLP RMSE: {rmse:.2f}")
print(f"MLP R^2: {r2:.3f}")


# === SHAP Values ===
print("Calculating SHAP values...")

# 1. Extract steps to access transformed features
preprocessor_step = mlp_pipeline.named_steps["preprocessor"]
mlp_model = mlp_pipeline.named_steps["mlp"]

# 2. Transform data to the format the MLP expects (numeric/encoded)
X_train_trans = preprocessor_step.transform(X_train)
X_test_trans = preprocessor_step.transform(X_test)

# Convert sparse matrix to dense if necessary (for SHAP compatibility)
if hasattr(X_train_trans, "toarray"):
    X_train_trans = X_train_trans.toarray()
    X_test_trans = X_test_trans.toarray()

# Get feature names created by OneHotEncoder
feature_names = preprocessor_step.get_feature_names_out()

# 3. Initialize KernelExplainer
# We use a summary (kmeans) of X_train to speed up the explainer
# Using 50 clusters as background data
X_train_summary = shap.kmeans(X_train_trans, 50)

explainer = shap.KernelExplainer(mlp_model.predict, X_train_summary)

# 4. Calculate SHAP values for a subset of test data
# KernelExplainer is computationally expensive, so we limit to a subset (e.g., 50 samples)
subset_size = 50
X_test_subset = X_test_trans[:subset_size]
shap_values = explainer.shap_values(X_test_subset)

# 5. Plot summary
plt.figure()
shap.summary_plot(shap_values, X_test_subset, feature_names=feature_names)
plt.show()


# 6. Print Feature Importance based on SHAP values
print("\n=== SHAP Feature Importance ===")
# Calculate mean absolute SHAP value for each feature
mean_abs_shap = np.abs(shap_values).mean(axis=0)

# Create a DataFrame for better display
shap_importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Mean Abs SHAP": mean_abs_shap
}).sort_values("Mean Abs SHAP", ascending=False)

print(shap_importance_df)