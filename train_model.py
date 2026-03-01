import pandas as pd
import re
import nltk
import joblib

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

nltk.download('stopwords')

# =========================
# 1. LOAD DATA
# =========================

real = pd.read_csv("True.csv")
fake = pd.read_csv("Fake.csv")

real["label"] = 1   # REAL
fake["label"] = 0   # FAKE

data = pd.concat([real, fake], ignore_index=True)

# Combine title + text
data["content"] = data["title"] + " " + data["text"]

# =========================
# 2. CLEAN TEXT
# =========================

stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z]", " ", text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

data["content"] = data["content"].apply(clean_text)

# =========================
# 3. SPLIT DATA
# =========================

X = data["content"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# 4. BUILD PIPELINE (TF-IDF + SVM)
# =========================

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=30000,
        ngram_range=(1,2),
        stop_words='english',
        min_df=2
    )),
    ("clf", LinearSVC(class_weight='balanced'))
])

# =========================
# 5. TRAIN MODEL
# =========================

model.fit(X_train, y_train)

# =========================
# 6. EVALUATE
# =========================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n🔥 Model Accuracy:", round(accuracy * 100, 2), "%\n")
print("Classification Report:\n")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

# =========================
# 7. SAVE MODEL
# =========================

joblib.dump(model, "model.pkl")

print("\n✅ SVM Model saved successfully!")