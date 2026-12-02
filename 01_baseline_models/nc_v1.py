import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv("news_dataset.csv")

df["body"] = df["body"].fillna("")
df["text"] = df["title"] + " " + df["body"]

encoder = LabelEncoder()

df["category_num"] = encoder.fit_transform(df["category"])

x = df["text"]
y = df["category_num"]

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size = 0.2,
    random_state = 42,
    stratify = y
)

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_df = 0.9,
    min_df = 2, 
    sublinear_tf = True
)

x_train_vectorized = vectorizer.fit_transform(x_train)
x_test_vectorized = vectorizer.transform(x_test)

model = LinearSVC(
    C = 20,
    class_weight = None
)

model.fit(x_train_vectorized, y_train)

predictions = model.predict(x_test_vectorized)

error_df = pd.DataFrame({
    "row_index": x_test.index.to_numpy(),
    "actual_num": y_test.to_numpy(),
    "predicted_num": predictions
})

error_df["actual"] = encoder.inverse_transform(
    error_df["actual_num"]
)

error_df["predicted"] = encoder.inverse_transform(
    error_df["predicted_num"]
)

error_df["title"] = df.loc[
    error_df["row_index"], "title"
].to_numpy()

error_df["body"] = df.loc[
    error_df["row_index"], "body"
].to_numpy()

error_df = error_df[
    error_df["actual"] != error_df["predicted"]
]

confusion_pairs = (
    error_df
    .groupby(["actual", "predicted"])
    .size()
    .sort_values(ascending=False)
)

print("Top confusion pairs:")
print(confusion_pairs.head(15))

top_actual, top_predicted = confusion_pairs.index[0]

print("\nMost common confusion:")
print(top_actual, "->", top_predicted)

examples = error_df[
    (error_df["actual"] == top_actual) &
    (error_df["predicted"] == top_predicted)
]

for _, row in examples.head(5).iterrows():
    print("\nActual:", row["actual"])
    print("Predicted:", row["predicted"])
    print("Title:", row["title"])
    print("Body:", row["body"][:700])
    print("-" * 80)

# accuracy = accuracy_score(y_test, predictions)

# print("Accuracy: ")
# print(accuracy)
# print()

# cm = confusion_matrix(y_test, predictions)

# print("Confusion matrix:")
# print(cm)
# print()

# print("Classification report: ")
# print(classification_report(
#     y_test,
#     predictions,
#     target_names=encoder.classes_
# ).title())

# for number, category in enumerate(encoder.classes_):
#     print(number, "->", category.title())

# print()

# pipeline = Pipeline([
#     (
#         "tfidf",
#         TfidfVectorizer(
#             ngram_range=(1, 2),
#             max_df = 0.9,
#             min_df = 2, 
#             sublinear_tf = True
#         )
#     ),
#     (
#         "classifier",
#         LinearSVC()
#     )
# ])

# param_grid = {
#     "classifier__C": [10, 20, 30, 50, 75, 100]
# }

# cv = StratifiedKFold(
#     n_splits=3,
#     shuffle=True,
#     random_state=42
# )

# grid = GridSearchCV(
#     pipeline,
#     param_grid,
#     cv=cv,
#     scoring="f1_weighted",
#     n_jobs=1,
#     verbose=2
# )

# grid.fit(x_train, y_train)

# print("\nBest Parameters:")
# print(grid.best_params_)

# print("\nBest CV Weighted F1:")
# print(grid.best_score_)

# predictions = grid.predict(x_test)

# print("\nTest Accuracy:")
# print(accuracy_score(y_test, predictions))

# print("\nConfusion Matrix:")
# print(confusion_matrix(y_test, predictions))

# print("\nClassification Report:")
# print(classification_report(
#     y_test,
#     predictions,
#     target_names=encoder.classes_
# ))