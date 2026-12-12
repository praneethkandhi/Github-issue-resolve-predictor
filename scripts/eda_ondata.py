import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("issues.csv")

# Basic inspection
print("Dataset shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())



# 1. Data types
print("DATA TYPES")
display(df.dtypes)

# 2. Missing values
missing = pd.DataFrame({
    "Missing Count": df.isnull().sum(),
    "Missing %": (df.isnull().mean() * 100).round(2)
})

print("\nMISSING VALUES")
display(missing)

# 3. Duplicate records
print("\nDUPLICATES")
print("Duplicate rows:", df.duplicated().sum())
print("Duplicate issue numbers:", df["number"].duplicated().sum())

# 4. Unique closure reasons
print("\nCLOSURE REASONS")
print(df["state_reason"].value_counts(dropna=False))





df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
df["closed_at"] = pd.to_datetime(df["closed_at"], utc=True)

print("Closed issues:", df["closed_at"].notna().sum())
print("Open issues:", df["closed_at"].isna().sum())

print("\nClosure reasons:")
print(df["state_reason"].value_counts())




status = df["closed_at"].notna().value_counts()

plt.figure(figsize=(6, 4))
plt.bar(["Open", "Closed"], [status.get(False, 0), status.get(True, 0)])
plt.title("Open vs Closed Issues")
plt.ylabel("Number of Issues")
plt.show()