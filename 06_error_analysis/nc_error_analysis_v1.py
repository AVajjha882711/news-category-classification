import time
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score

train_df = pd.read_csv("news_train_v1.csv")
dev_df = pd.read_csv("news_dev_v1.csv")

train_df["title"] = train_df["title"].fillna("")
train_df["body"] = train_df["body"].fillna("")

dev_df["title"] = dev_df["title"].fillna("")
dev_df["body"] = dev_df["body"].fillna("")

x_train = train_df[["title", "body"]]
y_train = train_df["category_pri"]

x_dev = dev_df[["title", "body"]]
y_dev = dev_df["category_pri"]

title_word_vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

x_train_title_word = title_word_vectorizer.fit_transform(
    x_train["title"]
)

x_dev_title_word = title_word_vectorizer.transform(
    x_dev["title"]
)

body_word_vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=3,
    max_df=0.9,
    sublinear_tf=True
)

x_train_body_word = body_word_vectorizer.fit_transform(
    x_train["body"]
)

x_dev_body_word = body_word_vectorizer.transform(
    x_dev["body"]
)

body_char_vectorizer = TfidfVectorizer(
    analyzer = "char_wb",
    ngram_range = (3,5),
    min_df = 2,
    sublinear_tf = True
)

x_train_body_char = body_char_vectorizer.fit_transform(x_train["body"])
x_dev_body_char = body_char_vectorizer.transform(x_dev["body"])

x_train_combined = hstack([
    0.5 * x_train_title_word,
    1.0 * x_train_body_word,
    1.0 * x_train_body_char
]).tocsr()

x_dev_combined = hstack([
    0.5 * x_dev_title_word,
    1.0 * x_dev_body_word,
    1.0 * x_dev_body_char
]).tocsr()

classifier = LinearSVC(
    C = 10,
    class_weight = "balanced",
    max_iter = 5000
)

start = time.time()

classifier.fit(x_train_combined, y_train)

print(
    "Training complete in:",
    round(time.time() - start, 2),
    "seconds"
)

predictions = classifier.predict(x_dev_combined)

decision_scores = classifier.decision_function(
    x_dev_combined
)

top_two_positions = np.argsort(
    decision_scores,
    axis=1
)[:, -2:]

second_best_positions = top_two_positions[:, 0]
best_positions = top_two_positions[:, 1]

top_scores = decision_scores[
    np.arange(len(dev_df)),
    best_positions
]

second_best_scores = decision_scores[
    np.arange(len(dev_df)),
    second_best_positions
]

score_margins = top_scores - second_best_scores

# print("Accuracy: ", accuracy_score(y_dev, predictions))
# print("Macro F1:", f1_score(y_dev, predictions, average="macro"))
# print("Weighted F1:", f1_score(y_dev, predictions, average="weighted"))
# print()

# print("classification report: ")
# print(classification_report(y_dev, predictions))

audit_df = dev_df.copy()

audit_df["actual_label"] = y_dev.to_numpy()
audit_df["predicted_label"] = predictions

audit_df["second_best_label"] = classifier.classes_[
    second_best_positions
]

audit_df["top_score"] = top_scores
audit_df["second_best_score"] = second_best_scores
audit_df["score_margin"] = score_margins

audit_df["correct"] = (
    audit_df["actual_label"]
    == audit_df["predicted_label"]
)

error_df = audit_df[
    audit_df["correct"] == False
].copy()

# print("Total development rows:", len(audit_df))
# print("Correct predictions:", audit_df["correct"].sum())
# print("Incorrect predictions:", len(error_df))

error_df["review_decision"] = ""
error_df["corrected_label"] = ""
error_df["error_type"] = ""
error_df["rule_id"] = ""
error_df["review_notes"] = ""

error_df = error_df.sort_values(
    by="score_margin",
    ascending=False
)

# error_df.to_csv(
#     "news_error_analysis_v1.csv",
#     index=False
# )

# print("Error-analysis file saved.")

confusion_pairs = (
    error_df
    .groupby(["actual_label", "predicted_label"])
    .size()
    .reset_index(name="error_count")
    .sort_values(
        by="error_count",
        ascending=False
    )
)

print("\nMost common confusion pairs:")
print(confusion_pairs.head(20))

confusion_pairs.to_csv(
    "news_confusion_pairs_v1.csv",
    index=False
)