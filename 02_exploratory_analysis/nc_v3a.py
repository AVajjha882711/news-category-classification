import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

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

kmeans = KMeans(
    n_clusters = 14,
    random_state = 42,
    n_init = 10
)

clusters = kmeans.fit_predict(x_vectorized)

df["cluster"] = clusters

print("\nCluster sizes:")
print(df["cluster"].value_counts().sort_index())

feature_names = vectorizer.get_feature_names_out()

print("\nTop words per cluster:")

for cluster_num in range(14):
    center = kmeans.cluster_centers_[cluster_num]
    top_indices = center.argsort()[-15:][::-1]
    top_words = [feature_names[i] for i in top_indices]

    print(f"\nCluster {cluster_num}:")
    print(", ".join(top_words))

print("\nCluster vs Actual Category:")
print(pd.crosstab(df["cluster"], df["category"]))