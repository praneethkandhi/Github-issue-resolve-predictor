# Keep issues that have at least 7 days of observation
reference_date = df["created_at"].max()

df = df[
    df["created_at"] <= reference_date - pd.Timedelta(days=7)
].copy()

# Calculate time taken to close each issue
df["resolution_days"] = (
    df["closed_at"] - df["created_at"]
).dt.total_seconds() / 86400

# Create target: closed within 7 days
df["closed_in_7_days"] = (
    df["resolution_days"].between(0, 7)
).astype(int)

print("Dataset shape:", df.shape)
print("\nTarget distribution:")
print(df["closed_in_7_days"].value_counts())

print("\nTarget percentage:")
print((df["closed_in_7_days"].value_counts(normalize=True) * 100).round(2))







# Target distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="closed_in_7_days")
plt.title("7-Day Issue Closure Distribution")
plt.xlabel("Closed Within 7 Days (0 = No, 1 = Yes)")
plt.ylabel("Number of Issues")
plt.show()


# Monthly closure rate
df["created_month"] = df["created_at"].dt.to_period("M").astype(str)

monthly_rate = (
    df.groupby("created_month")["closed_in_7_days"]
    .mean() * 100
)

plt.figure(figsize=(9, 4))
monthly_rate.plot(marker="o")
plt.title("7-Day Closure Rate by Creation Month")
plt.xlabel("Creation Month")
plt.ylabel("Closure Rate (%)")
plt.xticks(rotation=45)
plt.grid(alpha=0.3)
plt.show()