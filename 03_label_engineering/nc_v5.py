# Label Engineering

# Label Engineering

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

df = pd.read_csv("news_dataset.csv")

df["title"] = df["title"].fillna("")
df["body"] = df["body"].fillna("")

df["category_org"] = df["category"].copy()
df["category_pri"] = df["category_org"].copy()

df["women_focused"] = (
    df["category_org"] == "WOMEN"
).astype(int)

df.loc[
    df["category_org"] == "WOMEN",
    "category_pri"
] = pd.NA

training_df = df[df["category_pri"].notna()].copy()
women_review_df = df[df["category_pri"].isna()].copy()

training_df["text"] = (
    training_df["title"] + " " + training_df["body"]
)

women_review_df["text"] = (
    women_review_df["title"] + " " + women_review_df["body"]
)

x = training_df["text"]
y = training_df["category_pri"]

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

helper_model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.9,
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        LinearSVC(
            C=20,
            class_weight=None,
            max_iter=5000
        )
    )
])

helper_model.fit(x_train, y_train)

predictions = helper_model.predict(x_test)

print("Helper Model Accuracy:")
print(accuracy_score(y_test, predictions))
print()

women_review_df["suggestion_1"] = helper_model.predict(
    women_review_df["text"]
)

women_review_df["category_pri"] = (
    women_review_df["suggestion_1"]
)

redesigned_df = pd.concat(
    [training_df, women_review_df],
    ignore_index=True
)

redesigned_df.to_csv(
    "news_dataset_redesigned_NoMerge.csv",
    index=False
)

review_columns = [
    "title",
    "body",
    "category_org",
    "category_pri",
    "suggestion_1"
]

women_review_df[review_columns].to_csv(
    "women_label_review.csv",
    index=False
)

print("Redesigned dataset saved.")
print("Women review CSV saved.")