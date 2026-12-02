# Experimentation after nc_balanced_v1.py -> version 2
# weighted model -> title word + body word/char with weighted combination - splitting importances
# 

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, f1_score

df = pd.read_csv("news_dataset_redesigned_NoMerge.csv")

df["title"] = df["title"].fillna("")
df["body"] = df["body"].fillna("")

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


x = balanced_df[["title", "body"]]
y = balanced_df["category_pri"]

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size = 0.2,
    random_state = 42,
    stratify = y
)

title_word_vectorizer = TfidfVectorizer(
    ngram_range = (1,2),
    min_df = 2,
    sublinear_tf = True
)

x_train_title_word = title_word_vectorizer.fit_transform(x_train["title"])
x_test_title_word = title_word_vectorizer.transform(x_test["title"])

body_word_vectorizer = TfidfVectorizer(
    ngram_range = (1,2),
    min_df = 2,
    sublinear_tf = True
)

x_train_body_word = body_word_vectorizer.fit_transform(x_train["body"])
x_test_body_word = body_word_vectorizer.transform(x_test["body"])

body_char_vectorizer = TfidfVectorizer(
    analyzer = "char_wb",
    ngram_range = (3,5),
    min_df = 2,
    sublinear_tf = True
)

x_train_body_char = body_char_vectorizer.fit_transform(x_train["body"])
x_test_body_char = body_char_vectorizer.transform(x_test["body"])


x_train_combined = hstack([
    0.5 * x_train_title_word,
    1.0 * x_train_body_word,
    1.0 * x_train_body_char
]).tocsr()

x_test_combined = hstack([
    0.5 * x_test_title_word,
    1.0 * x_test_body_word,
    1.0 * x_test_body_char
]).tocsr()

classifier = LinearSVC(
    C = 5,
    class_weight = None,
    max_iter = 5000
)

classifier.fit(x_train_combined, y_train)

# print("Training Complete\n")

# predictions = classifier.predict(x_test_combined)

# print("Accuracy: ", accuracy_score(y_test, predictions))
# print("Macro F1:", f1_score(y_test, predictions, average="macro"))
# print("Weighted F1:", f1_score(y_test, predictions, average="weighted"))
# print()

# print("classification report: ")
# print(classification_report(y_test, predictions))

a = input("Title: ")
b = input("Body: ")

a_title_word = title_word_vectorizer.transform([a])
b_body_word = body_word_vectorizer.transform([b])
b_body_char = body_char_vectorizer.transform([b])

test_combined = hstack([
    0.5 * a_title_word,
    1.0 * b_body_word,
    1.0 * b_body_char
]).tocsr()

pred = classifier.predict(test_combined)

print("Predicted category:", pred[0])


# param_grid = {
#     "C" : [1, 3, 5, 7, 10],
#     "class_weight" : [None, "balanced"]
# }

# cv = StratifiedKFold(
#     n_splits = 5,
#     shuffle = True,
#     random_state = 42
# )

# grid_search = GridSearchCV(
#     estimator = LinearSVC(max_iter = 5000),
#     param_grid = param_grid,
#     cv = cv,
#     scoring = "accuracy",
#     n_jobs = -1,
#     verbose = 2
# )

# grid_search.fit(x_train_combined, y_train)

# print("Grid search complete")
# print("Best parameters:", grid_search.best_params_)
# print("Best cross-validation macro F1:", grid_search.best_score_)

# best_classifier = grid_search.best_estimator_

# y_pred = best_classifier.predict(x_test_combined)

# print("\nTest accuracy:", accuracy_score(y_test, y_pred))
# print("Test macro F1:", f1_score(y_test, y_pred, average="macro"))
# print("Test weighted F1:",f1_score(y_test, y_pred, average="weighted"))

# print("\nClassification report:")
# print(classification_report(y_test, y_pred))