import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score
import joblib

# Dataset path
base_path = "dataset"

texts = []
labels = []

# Read all files
for category in os.listdir(base_path):
    category_path = os.path.join(base_path, category)

    for file in os.listdir(category_path):
        file_path = os.path.join(category_path, file)

        with open(file_path, "r", encoding="utf-8") as f:
            texts.append(f.read())
            labels.append(category)

# Convert to DataFrame
data = pd.DataFrame({"text": texts, "label": labels})

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    data["text"], data["label"], test_size=0.2, random_state=42
)

# TF-IDF
vectorizer = TfidfVectorizer(stop_words="english")
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# -------- NAIVE BAYES --------
nb_model = MultinomialNB()
nb_model.fit(X_train_tfidf, y_train)
nb_preds = nb_model.predict(X_test_tfidf)

print("Naive Bayes Accuracy:", accuracy_score(y_test, nb_preds))
print(classification_report(y_test, nb_preds))

# -------- SVM --------
svm_model = LinearSVC()
svm_model.fit(X_train_tfidf, y_train)
svm_preds = svm_model.predict(X_test_tfidf)

print("SVM Accuracy:", accuracy_score(y_test, svm_preds))
print(classification_report(y_test, svm_preds))

# Save models
joblib.dump(nb_model, "models/naive_bayes.pkl")
joblib.dump(svm_model, "models/svm.pkl")
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

print("Models saved successfully!")