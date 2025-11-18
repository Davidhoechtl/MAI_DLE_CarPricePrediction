from datasets import load_dataset
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score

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