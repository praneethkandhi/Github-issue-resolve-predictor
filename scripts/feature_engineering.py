# Date-based features
df["created_day"] = df["created_at"].dt.dayofweek
df["created_hour"] = df["created_at"].dt.hour
df["created_month"] = df["created_at"].dt.month

# Text length features
df["title_length"] = df["title"].str.len()
df["body_length"] = df["body"].fillna("").str.len()
df["word_count"] = (
    df["title"].fillna("") + " " + df["body"].fillna("")
).str.split().str.len()

# Weekend or weekday
df["is_weekend"] = (df["created_day"] >= 5).astype(int)