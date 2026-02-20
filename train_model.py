import re
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.base import BaseEstimator, TransformerMixin

# ✅ 1. Load dataset
df = pd.read_csv("IMDB Dataset.csv")
X = df["review"].astype(str)
y = df["sentiment"].map({"positive": 1, "negative": 0})

# ✅ 2. Preprocessing
def clean_text(s):
    s = re.sub(r"<.*?>", " ", s)
    s = re.sub(r"http\S+|www.\S+", " ", s)
    s = re.sub(r"[^a-zA-Z0-9\s']", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.lower()

df_sample = df.sample(25000, random_state=42)
X_clean = df_sample["review"].astype(str).apply(clean_text)
y = df_sample["sentiment"].map({"positive": 1, "negative": 0})

# ✅ 3. Visualizations — Raw Distribution
plt.figure(figsize=(8,4))
df["sentiment"].value_counts().plot(kind="bar")
plt.title("Sentiment Distribution (Raw)")
plt.savefig("raw_sentiment_distribution.png")
plt.close()

# ✅ 4. Visualizations — After cleaning
df2 = pd.DataFrame({"word_count": X_clean.str.split().apply(len)})
df2.hist(bins=40)
plt.title("Word Count Distribution (Cleaned)")
plt.savefig("cleaned_wordcount_distribution.png")
plt.close()

# ✅ 5. Meta Features
def meta_features(series):
    return pd.DataFrame({
        "char_len": series.str.len(),
        "word_count": series.str.split().apply(lambda x: len(x) if isinstance(x, list) else 0),
        "exclams": series.str.count("!"),
        "questions": series.str.count(r"\?")
    })

meta_transformer = FunctionTransformer(meta_features, validate=False)

# ✅ 6. Custom selectors
class TextSelector(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X): return X

# ✅ 7. TF-IDF (optimized)
tfidf = TfidfVectorizer(
    ngram_range=(1,2),
    max_features=12000,
    min_df=5,
    max_df=0.85,
    sublinear_tf=True
)

text_pipeline = Pipeline([
    ("selector", TextSelector()),
    ("tfidf", tfidf)
])

meta_pipeline = Pipeline([
    ("selector", TextSelector()),
    ("meta", meta_transformer),
    ("scale", StandardScaler())
])

# ✅ 8. Combine features
features = FeatureUnion([
    ("tfidf", text_pipeline),
    ("meta", meta_pipeline)
])

# ✅ 9. AdaBoost (optimized)
base_dt = DecisionTreeClassifier(max_depth=1, random_state=42)
ada = AdaBoostClassifier(
    estimator=base_dt,
    n_estimators=200,
    learning_rate=0.6,
    algorithm="SAMME",
    random_state=42
)

pipe = Pipeline([
    ("tfidf", tfidf),
    ("clf", ada)
])

# ✅ 10. Train/Test
X_train, X_test, y_train, y_test = train_test_split(
    X_clean, y,
    test_size=0.15,
    stratify=y,
    random_state=42
)

print("Training...")
pipe.fit(X_train, y_train)

# ✅ 11. Evaluate
y_pred = pipe.predict(X_test)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

y_proba = pipe.predict_proba(X_test)[:,1]
print("\nROC AUC:", roc_auc_score(y_test, y_proba))

# ✅ 12. Save final model
joblib.dump(pipe, "ada_sentiment_model.joblib")
print("\n✅ Model saved as ada_sentiment_model.joblib")
