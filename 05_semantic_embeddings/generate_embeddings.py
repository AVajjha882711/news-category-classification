import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split

# Load the redesigned dataset
df = pd.read_csv("news_dataset_redesigned_NoMerge.csv")

df["title"] = df["title"].fillna("")
df["body"] = df["body"].fillna("")

# Selectively downsample ARTS & CULTURE
large_categories = ["ARTS & CULTURE"]

sampled_large = (
    df[df["category_pri"].isin(large_categories)]
    .groupby("category_pri", group_keys=False)
    .sample(n=500, random_state=42)
)

other_categories = df[
    ~df["category_pri"].isin(large_categories)
]

balanced_df = pd.concat(
    [other_categories, sampled_large],
    ignore_index=True
).sample(frac=1, random_state=42).reset_index(drop=True)

# Reproduce the original train-test split
title_train, title_test, body_train, body_test, y_train, y_test = (
    train_test_split(
        balanced_df["title"],
        balanced_df["body"],
        balanced_df["category_pri"],
        test_size=0.2,
        random_state=42,
        stratify=balanced_df["category_pri"]
    )
)

# Load pretrained MPNet
model = SentenceTransformer(
    "sentence-transformers/all-mpnet-base-v2"
)

def encode(texts):
    return model.encode(
        list(texts),
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True
    )

# Version 1: Direct embeddings
for split, titles, bodies in [
    ("train", title_train, body_train),
    ("test", title_test, body_test)
]:
    np.save(
        f"title_{split}_mpnet_embeddings.npy",
        encode(titles)
    )

    np.save(
        f"body_{split}_mpnet_embeddings.npy",
        encode(bodies)
    )

# Version 2: Chunk-based article embeddings
tokenizer = model.tokenizer

special_token_count = tokenizer.num_special_tokens_to_add(
    pair=False
)

chunk_size = model.max_seq_length - special_token_count

def create_body_chunks(texts):
    all_chunks = []
    article_numbers = []

    for article_number, text in enumerate(texts):
        token_ids = tokenizer.encode(
            str(text),
            add_special_tokens=False
        )

        chunks = [
            token_ids[start:start + chunk_size]
            for start in range(0, len(token_ids), chunk_size)
        ]

        if not chunks:
            chunks = [[]]

        for chunk_token_ids in chunks:
            chunk_text = tokenizer.decode(
                chunk_token_ids,
                skip_special_tokens=True
            )

            all_chunks.append(chunk_text)
            article_numbers.append(article_number)

    return all_chunks, np.array(article_numbers)

for split, bodies in [
    ("train", body_train),
    ("test", body_test)
]:
    chunks, article_numbers = create_body_chunks(bodies)

    np.save(
        f"{split}_chunks_mpnet_embeddings.npy",
        encode(chunks)
    )

    np.save(
        f"{split}_chunk_article_numbers.npy",
        article_numbers
    )

print("All embedding files generated successfully.")
