words = pd.DataFrame({
    "word": tfidf.get_feature_names_out(),
    "importance": combined_model.coef_[0][:len(tfidf.get_feature_names_out())]
})

print("Words associated with faster closure:")
display(words.sort_values("importance", ascending=False).head(15))

print("Words associated with slower closure:")
display(words.sort_values("importance").head(15))