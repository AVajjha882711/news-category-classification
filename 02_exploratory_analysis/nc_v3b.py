import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF

df = pd.read_csv("news_dataset.csv")

df["body"] = df["body"].fillna("")

df["text"] = df["title"] + " " + df["body"]

x = df["text"]

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_df=0.8,
    min_df=3,
    max_features=10000
)

x_vectorized = vectorizer.fit_transform(x)

print("TF-IDF shape:")
print(x_vectorized.shape)

nmf = NMF(
    n_components=14,
    random_state=42,
    init="nndsvda",
    max_iter=500
)

topic_matrix = nmf.fit_transform(x_vectorized)

print("Topic matrix shape:")
print(topic_matrix.shape)

df["topic"] = topic_matrix.argmax(axis=1)

print("\nTopic sizes:")
print(df["topic"].value_counts().sort_index())

print(pd.crosstab(df["topic"], df["category"]))

topic_category_table = pd.crosstab(df["topic"], df["category"])

summary_rows = []

for topic_num in topic_category_table.index:
    row = topic_category_table.loc[topic_num]
    
    dominant_category = row.idxmax()
    dominant_count = row.max()
    total_count = row.sum()
    purity = dominant_count / total_count
    
    summary_rows.append({
        "Topic": topic_num,
        "Dominant Category": dominant_category,
        "Dominant Count": dominant_count,
        "Total Topic Size": total_count,
        "Purity": round(purity, 3)
    })

summary_df = pd.DataFrame(summary_rows)

print(summary_df)