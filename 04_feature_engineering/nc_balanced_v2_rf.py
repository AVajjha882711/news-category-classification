import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, f1_score

df = pd.read_csv("news_dataset_redesigned.csv")

df["title"] = df["title"].fillna("")
df["body"] = df["body"].fillna("")
df["text"] = df["title"] + " " + df["body"]

version_2_parts = []

for category, group in df.groupby("category_org"):
    if len(group) > 500:
        group = group.sample(n=500, random_state=42)

    version_2_parts.append(group)

version_2_df = pd.concat(version_2_parts, ignore_index=True)

version_2_df = (
    version_2_df
    .sample(frac=1, random_state=42)
    .reset_index(drop=True)
)

x = version_2_df["text"]
y = version_2_df["category_org"]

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
            ngram_range=(1, 2),
            min_df=3,
            max_df=0.95,
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        RandomForestClassifier(
            random_state = 42,
            n_jobs = -1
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

print("Macro F1:")
print(f1_score(y_test, predictions, average="macro"))

print("Weighted F1:")
print(f1_score(y_test, predictions, average="weighted"))