import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

df = pd.read_csv("news_dataset_redesigned.csv")

df["title"] = df["title"].fillna("")
df["body"] = df["body"].fillna("")
df["text"] = df["title"] + " " + df["body"]

trusted_df = df[df["category_org"] != "WOMEN"].copy()

pseudo_df = df[df["category_org"] == "WOMEN"].copy()

trusted_train_df, trusted_test_df = train_test_split(
    trusted_df,
    test_size=0.2,
    random_state=42,
    stratify=trusted_df["category_pri"]
)

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            ngram_range = (1,2),
            min_df = 2,
            max_df = 0.9,
            sublinear_tf = True
        )
    ),
    (
        "classifier",
        LinearSVC(
            C = 20,
            class_weight = None,
            max_iter = 5000
        )
    )
])

model.fit(trusted_train_df["body"], trusted_train_df["category_pri"])

predictions = model.predict(trusted_test_df["body"])

print("Accuracy: ")
print(accuracy_score(trusted_test_df["category_pri"], predictions))

print(classification_report(trusted_test_df["category_pri"], predictions))

cm = confusion_matrix(trusted_test_df["category_pri"], predictions, labels=model.classes_)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

disp.plot(xticks_rotation=90)
plt.tight_layout()
plt.show()