from sklearn.metrics import precision_score, recall_score, f1_score

thresholds = np.arange(0.10, 0.91, 0.05)
results = []

for threshold in thresholds:
    preds = (val_prob >= threshold).astype(int)

    results.append({
        "threshold": round(threshold, 2),
        "precision": precision_score(y_val, preds, zero_division=0),
        "recall": recall_score(y_val, preds, zero_division=0),
        "f1": f1_score(y_val, preds, zero_division=0)
    })

threshold_results = pd.DataFrame(results)

threshold_results.sort_values(
    "f1", ascending=False
).head(5).round(3)




from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    f1_score
)

test_prob = combined_model.predict_proba(X_test_combined)[:, 1]

test_preds = (test_prob >= 0.55).astype(int)

print("Test PR-AUC:",
      round(average_precision_score(y_test, test_prob), 4))

print("\nTest F1:",
      round(f1_score(y_test, test_preds), 4))

print("\nClassification Report:")
print(classification_report(y_test, test_preds, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_preds))



errors = df.loc[X_test.index, ["title", "body"]].copy()

errors["actual"] = y_test
errors["predicted"] = test_preds
errors["probability"] = test_prob

false_positives = errors[
    (errors["actual"] == 0) & (errors["predicted"] == 1)
]

false_negatives = errors[
    (errors["actual"] == 1) & (errors["predicted"] == 0)
]

print("False positives:", len(false_positives))
print("False negatives:", len(false_negatives))

false_negatives[["title", "probability"]].head(10)

false_positives[["title", "probability"]].head(10)
