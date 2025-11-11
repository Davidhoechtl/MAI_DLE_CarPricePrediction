from datasets import load_dataset
import matplotlib.pyplot as plt
import pandas as pd

# === Load and preprocess ===
ds = load_dataset("VarunKumarGupta2003/Car-Price-Dataset")
# Concatenate all available splits into one DataFrame
df = pd.concat([split.to_pandas() for split in ds.values()], ignore_index=True)

numeric_cols = ["Year", "Engine Size", "Mileage", "Price"]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')
df = df.dropna(subset=numeric_cols)

# === Create subplots ===
fig, axes = plt.subplots(2, 3, figsize=(20, 10))
fig.suptitle("Comprehensive Car Price Analysis", fontsize=18, y=1.02)

# 1️⃣ Price distribution
df['Price'].plot(kind='hist', bins=30, color='lightcoral', ax=axes[0,0])
axes[0,0].set_title("Price Distribution")
axes[0,0].set_xlabel("Price")
axes[0,0].set_ylabel("Frequency")

# 2️⃣ Average price by fuel type
df.groupby("Fuel Type")['Price'].mean().plot(kind='bar', color='goldenrod', ax=axes[0,1])
axes[0,1].set_title("Average Price by Fuel Type")
axes[0,1].set_ylabel("Average Price")

# 3️⃣ Engine size vs price
df.plot.scatter(x='Engine Size', y='Price', color='teal', ax=axes[0,2])
axes[0,2].set_title("Engine Size vs Price")

# 4️⃣ Cars per model year
df["Year"].value_counts().sort_index().plot(kind="bar", color="skyblue", ax=axes[1,0])
axes[1,0].set_title("Number of Cars per Model Year")
axes[1,0].set_xlabel("Year")
axes[1,0].set_ylabel("Count")

# 5️⃣ Average price per year
avg_price_per_year = df.groupby("Year")["Price"].mean()
avg_price_per_year.plot(marker="o", color="green", ax=axes[1,1])
axes[1,1].set_title("Average Car Price by Model Year")
axes[1,1].set_xlabel("Year")
axes[1,1].set_ylabel("Average Price")
axes[1,1].grid(True)

# 6️⃣ Correlation text box
corr = df["Year"].corr(df["Price"])
axes[1,2].axis('off')
axes[1,2].text(0.5, 0.5,
               f"Correlation between Year and Price:\n\n{corr:.3f}",
               ha='center', va='center', fontsize=14, bbox=dict(facecolor='lightgrey', alpha=0.5))

# === Layout adjustments ===
plt.tight_layout()
plt.show()