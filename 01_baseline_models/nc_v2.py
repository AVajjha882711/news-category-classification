import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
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

vectorizer = TfidfVectorizer()

x_train_vectorized = vectorizer.fit_transform(x_train)
x_test_vectorized = vectorizer.transform(x_test)

model = LogisticRegression()

model.fit(x_train_vectorized, y_train)

predictions = model.predict(x_test_vectorized)

accuracy = accuracy_score(y_test, predictions)

print("Accuracy: ")
print(accuracy)
print()

cm = confusion_matrix(y_test, predictions)

print("Confusion matrix:")
print(cm)
print()

print("Classification report: ")
print(classification_report(y_test, predictions))