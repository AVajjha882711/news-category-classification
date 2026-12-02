# Current best at 85.47%

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, f1_score

df = pd.read_csv("news_dataset_redesigned_NoMerge.csv")

df["title"] = df["title"].fillna("")
df["body"] = df["body"].fillna("")
df["text"] = df["title"] + " " + df["body"]

large_categories = ["ARTS & CULTURE"]

sampled_large = (
    df[df["category_pri"].isin(large_categories)]
    .groupby("category_pri", group_keys=False)
    .sample(n=500, random_state=42)
)

other_categories = df[~df["category_pri"].isin(large_categories)]

balanced_df = pd.concat(
    [other_categories, sampled_large],
    ignore_index=True
).sample(frac=1, random_state=42).reset_index(drop=True)

x = balanced_df["text"]
y = balanced_df["category_pri"]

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
            max_df=0.9,
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        LinearSVC(
            C=10,
            class_weight=None,
            max_iter=5000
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

# pipeline = Pipeline([
#     (
#         "tfidf",
#         TfidfVectorizer()
#     ),
#     (
#         "classifier",
#         LinearSVC(max_iter=5000)
#     )
# ])

# param_grid = {
#     "tfidf__ngram_range": [
#         (1, 1),
#         (1, 2)
#     ],
#     "tfidf__min_df": [
#         1,
#         2,
#         3
#     ],
#     "tfidf__max_df": [
#         0.9,
#         0.95,
#         1.0
#     ],
#     "tfidf__sublinear_tf": [
#         True,
#         False
#     ],
#     "classifier__C": [
#         0.5,
#         1,
#         5,
#         10,
#         20
#     ],
#     "classifier__class_weight": [
#         None,
#         "balanced"
#     ]
# }

# grid_search = GridSearchCV(
#     estimator=pipeline,
#     param_grid=param_grid,
#     scoring="f1_macro",
#     cv=5,
#     n_jobs=-1,
#     verbose=2
# )

# grid_search.fit(x_train, y_train)

# print("\nBest parameters:")
# print(grid_search.best_params_)

# print("\nBest cross-validation macro F1:")
# print(grid_search.best_score_)

# best_model = grid_search.best_estimator_

# y_pred = best_model.predict(x_test)

# print("\nTest accuracy:")
# print(accuracy_score(y_test, y_pred))

# print("\nTest macro F1:")
# print(f1_score(y_test, y_pred, average="macro"))

# print("\nTest weighted F1:")
# print(f1_score(y_test, y_pred, average="weighted"))

# print("\nClassification report:")
# print(classification_report(y_test, y_pred))