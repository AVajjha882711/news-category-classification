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
    analyzer="char_wb",
    ngram_range=(3, 5),
    min_df=2,
    sublinear_tf=True
)

x_train_body_char = body_char_vectorizer.fit_transform(
    x_train["body"]
)

x_dev_body_char = body_char_vectorizer.transform(
    x_dev["body"]
)

x_train_combined = hstack([
    0.5 * x_train_title_word,
    x_train_body_word,
    x_train_body_char
]).tocsr()

x_dev_combined = hstack([
    0.5 * x_dev_title_word,
    x_dev_body_word,
    x_dev_body_char
]).tocsr()

classifier = LinearSVC(
    C=10,
    class_weight="balanced",
    max_iter=5000
)

classifier.fit(
    x_train_combined,
    y_train
)

# print("Training complete\n")

predictions = classifier.predict(x_dev_combined)

# print("Accuracy: ", accuracy_score(y_dev, predictions))
# print("Macro F1:", f1_score(y_dev, predictions, average="macro"))
# print("Weighted F1:", f1_score(y_dev, predictions, average="weighted"))
# print()

# print("classification report: ")
# print(classification_report(y_dev, predictions))

results_df = dev_df[
    ["id", "title", "body", "category_pri"]
].copy()

results_df = results_df.rename(
    columns={
        "category_pri": "actual_label"
    }
)

results_df["predicted_label"] = predictions

results_df["correct"] = (
    results_df["actual_label"]
    == results_df["predicted_label"]
)

error_df = results_df[
    results_df["correct"] == False
].copy()

results_df["correct"] == False

reviewed_errors = pd.read_csv("news_error_analysis_reviewed_v2.csv")

corrected_label_map = reviewed_errors.set_index("id")["corrected_label"]

dev_df["category_pri_corrected"] = (
    dev_df["id"]
    .map(corrected_label_map)
    .fillna(dev_df["category_pri"])
)

corrected_accuracy = accuracy_score(
    dev_df["category_pri_corrected"],
    predictions
)

print(
    "Accuracy after manually correcting incorrectly labelled rows:",
    corrected_accuracy
)

dev_df["category_pri"] = dev_df["category_pri_corrected"]
dev_df = dev_df.drop(columns=["category_pri_corrected"])

dev_df.to_csv("news_dev_corrected_v2.csv", index=False)