

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("news_dataset_redesigned.csv")

df["title"] = df["title"].fillna("")
df["body"] = df["body"].fillna("")
df["text"] = df["title"] + " " + df["body"]

x = df["text"]
y = df["category_pri"]

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size = 0.2,
    random_state = 42,
    stratify = y
)

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            ngram_range = (1,2),
            min_df = 2,
            max_df = 0.9,
            sublinear_tf = True
        )
    ),
    (
        "classifier",
        LinearSVC(
            C = 20,
            class_weight = None,
            max_iter = 5000
        )
    )
])

model.fit(x_train, y_train)

predictions = model.predict(x_test)

print("Accuracy score: ")
print(accuracy_score(y_test, predictions))
print()

print("Classification report: ")
print(classification_report(y_test, predictions))
print()