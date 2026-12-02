# Experimentation after nc_balanced_v1.py

# separate title and body
# char features also used
# Word only:                        83.16%
# Word + title characters:          80.29%
# Word + title/body characters:     84.68%
# Original combined-text TF-IDF:    85.47%
# Word + body character:            85.79%, f1_macro -> 85.47%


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

# title_char_vectorizer = TfidfVectorizer(
#     analyzer = "char_wb",
#     ngram_range = (3,5),
#     min_df = 2,
#     sublinear_tf = True
# )

# x_train_title_char = title_char_vectorizer.fit_transform(x_train["title"])
# x_test_title_char = title_char_vectorizer.transform(x_test["title"])

body_char_vectorizer = TfidfVectorizer(
    analyzer = "char_wb",
    ngram_range = (3,5),
    min_df = 2,
    sublinear_tf = True
)

x_train_body_char = body_char_vectorizer.fit_transform(x_train["body"])
x_test_body_char = body_char_vectorizer.transform(x_test["body"])


x_train_combined = hstack([
    x_train_title_word,
    x_train_body_word,
    # x_train_title_char
    x_train_body_char
]).tocsr()

x_test_combined = hstack([
    x_test_title_word,
    x_test_body_word,
    # x_test_title_char,
    x_test_body_char
]).tocsr()

classifier = LinearSVC(
    C = 1,
    class_weight = None,
    max_iter = 5000
)

# cv = StratifiedKFold(
#     n_splits = 3,
#     shuffle = True,
#     random_state = 42
# )

# cv_scores = cross_val_score(
#     classifier,
#     x_train_combined,
#     y_train,
#     scoring="f1_macro",
#     cv=cv,
#     n_jobs=1
# )

classifier.fit(x_train_combined, y_train)

print("Training Complete\n")

predictions = classifier.predict(x_test_combined)

print("Accuracy: ", accuracy_score(y_test, predictions))
print("Macro F1:", f1_score(y_test, predictions, average="macro"))
print("Weighted F1:", f1_score(y_test, predictions, average="weighted"))
print()

print("classification report: ")
print(classification_report(y_test, predictions))



# param_grid = {
#     "C" : [0.01, 0.03, 0.1, 0.3, 1, 3, 10],
#     "class_weight" : [None, "balanced"]
# }

# cv = StratifiedKFold(
#     n_splits = 3,
#     shuffle = True,
#     random_state = 42
# )

# grid_search = GridSearchCV(
#     estimator = LinearSVC(max_iter = 5000),
#     param_grid = param_grid,
#     cv = cv,
#     scoring = "f1_macro",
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