import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv("news_dataset.csv")

df["body"] = df["body"].fillna("")

encoder = LabelEncoder()

df["category_num"] = encoder.fit_transform(df["category"])

x = df[["title", "body"]]
y = df["category_num"]

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size = 0.2,
    random_state = 42,
    stratify = y
)

feature_processor = ColumnTransformer(
    transformers=[
        (
            "title_tfidf",
            TfidfVectorizer(ngram_range=(1, 2)),
            "title"
        ),
        (
            "body_tfidf",
            TfidfVectorizer(ngram_range=(1, 2)),
            "body"
        )
    ],
    transformer_weights={
        "title_tfidf": 0.5,
        "body_tfidf": 1.0
    }
)

model = Pipeline([
    ("features", feature_processor),
    (
        "classifier",
        LinearSVC(
            C=10,
            class_weight="balanced"
        )
    )
])

model.fit(x_train, y_train)

predictions = model.predict(x_test)

predictions = model.predict(x_test)

accuracy = accuracy_score(y_test, predictions)

print("Accuracy: ")
print(accuracy)
print()

cm = confusion_matrix(y_test, predictions)

print("Confusion matrix:")
print(cm)
print()

print("Classification report: ")
print(classification_report(
    y_test,
    predictions,
    target_names=encoder.classes_
).title())

for number, category in enumerate(encoder.classes_):
    print(number, "->", category.title())

print()