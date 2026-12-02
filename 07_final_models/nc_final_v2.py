

import pandas as pd
from scipy.sparse import hstack
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold

df = pd.read_csv("news_dataset_final.csv")

x = df[["title", "body"]]
y = df["category"]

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
    C = 10,
    class_weight = "balanced",
    max_iter = 5000
)

classifier.fit(x_train_combined, y_train)

print("Training Complete\n")

predictions = classifier.predict(x_test_combined)

print("Accuracy: ", accuracy_score(y_test, predictions))
print("Macro F1:", f1_score(y_test, predictions, average="macro"))
print("Weighted F1:", f1_score(y_test, predictions, average="weighted"))
print()

print("classification report: ")
print(classification_report(y_test, predictions))