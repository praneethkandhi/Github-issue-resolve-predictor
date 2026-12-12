from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

baseline_pred = baseline.predict(X_val)

print("Baseline Results")
print("----------------")
print("Accuracy:", accuracy_score(y_val, baseline_pred))
print("Precision:", precision_score(y_val, baseline_pred, zero_division=0))
print("Recall:", recall_score(y_val, baseline_pred, zero_division=0))
print("F1 Score:", f1_score(y_val, baseline_pred, zero_division=0))



df = df.sort_values("created_at").reset_index(drop=True)

X = df[features]
y = df["closed_in_7_days"]

train_end = int(len(df) * 0.70)
val_end = int(len(df) * 0.85)

X_train = X.iloc[:train_end]
X_val = X.iloc[train_end:val_end]
X_test = X.iloc[val_end:]

y_train = y.iloc[:train_end]
y_val = y.iloc[train_end:val_end]
y_test = y.iloc[val_end:]

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

print("\nTest target distribution:")
print(y_test.value_counts(normalize=True).round(3))




from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from scipy.sparse import hstack, csr_matrix

df["issue_text"] = (
    df["title"].fillna("") + " " +
    df["body"].fillna("")
)

X_text_train = df.loc[X_train.index, "issue_text"]
X_text_val = df.loc[X_val.index, "issue_text"]
X_text_test = df.loc[X_test.index, "issue_text"]

tfidf = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    min_df=3,
    stop_words="english"
)

X_train_tfidf = tfidf.fit_transform(X_text_train)
X_val_tfidf = tfidf.transform(X_text_val)
X_test_tfidf = tfidf.transform(X_text_test)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

X_train_combined = hstack([
    X_train_tfidf, csr_matrix(X_train_scaled)
])

X_val_combined = hstack([
    X_val_tfidf, csr_matrix(X_val_scaled)
])

X_test_combined = hstack([
    X_test_tfidf, csr_matrix(X_test_scaled)
])

print("Training features:", X_train_combined.shape)
print("Validation features:", X_val_combined.shape)
print("Test features:", X_test_combined.shape)



combined_model = LogisticRegression(
    class_weight="balanced",
    solver="saga",
    max_iter=5000,
    random_state=42
)

combined_model.fit(X_train_combined, y_train)

val_prob = combined_model.predict_proba(X_val_combined)[:, 1]

print("Validation PR-AUC:",
      round(average_precision_score(y_val, val_prob), 4))

print("Iterations:", combined_model.n_iter_[0])








#model saving
import joblib
import os

os.makedirs("models", exist_ok=True)

model_bundle = {
    "model": combined_model,
    "tfidf": tfidf,
    "scaler": scaler,
    "features": features,
    "threshold": 0.55
}

joblib.dump(model_bundle, "models/issue_classifier.pkl")

print("Final model bundle saved!")