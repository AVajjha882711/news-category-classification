import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split, GridSearchCV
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

title = balanced_df["title"]
body = balanced_df["body"]
y = balanced_df["category_pri"]

title_train, title_test, body_train, body_test, y_train, y_test = train_test_split(
    title,
    body,
    y,
    test_size = 0.2,
    random_state = 42,
    stratify = y
)

embedding_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")

# tokenizer = embedding_model.tokenizer

# special_token_count = tokenizer.num_special_tokens_to_add(pair = False)

# chunk_size = (embedding_model.max_seq_length - special_token_count)

# def create_body_chunks(texts):
#     all_chunks = []
#     article_numbers = []

#     for article_number, text in enumerate(texts):
#         token_ids = tokenizer.encode(
#             str(text),
#             add_special_tokens = False
#         )

#         chunks = []

#         for start in range(0, len(token_ids), chunk_size):
#             end = start + chunk_size

#             chunk_token_ids = token_ids[start:end]

#             chunks.append(chunk_token_ids)

#         if len(chunks) == 0:
#             chunks = [[]]   

#         for chunk_token_ids in chunks:
#             chunk_text = tokenizer.decode(
#                 chunk_token_ids,
#                 skip_special_tokens = True
#             )
#             all_chunks.append(chunk_text)
#             article_numbers.append(article_number)

#     return all_chunks, np.array(article_numbers)

# train_chunks, train_article_numbers = create_body_chunks(body_train)

# test_chunks, test_article_numbers = create_body_chunks(body_test)

# train_chunks_embed = embedding_model.encode(
#     train_chunks,
#     batch_size = 32,
#     show_progress_bar = True,
#     convert_to_numpy = True
# )

# test_chunks_embed = embedding_model.encode(
#     test_chunks,
#     batch_size = 32,
#     show_progress_bar = True,
#     convert_to_numpy = True
# )

# np.save("train_chunks_mpnet_embeddings.npy", train_chunks_embed)
# np.save("test_chunks_mpnet_embeddings.npy", test_chunks_embed)

# np.save("train_chunk_article_numbers.npy",train_article_numbers)
# np.save("test_chunk_article_numbers.npy",test_article_numbers)

train_chunks_embed = np.load("train_chunks_mpnet_embeddings.npy")
test_chunks_embed = np.load("test_chunks_mpnet_embeddings.npy")

train_article_numbers = np.load("train_chunk_article_numbers.npy")
test_article_numbers = np.load("test_chunk_article_numbers.npy")

title_train_embed = np.load("title_train_mpnet_embeddings.npy")
title_test_embed = np.load("title_test_mpnet_embeddings.npy")

def average_chunk_embeddings(chunk_embeddings, article_numbers, number_of_articles):
    article_embeddings = np.zeros((number_of_articles, chunk_embeddings.shape[1]))

    chunk_counts = np.zeros(number_of_articles)

    for chunk_embedding, article_number in zip(chunk_embeddings, article_numbers):
        article_embeddings[article_number] += (chunk_embedding)

        chunk_counts[article_number] += 1

    article_embeddings = (article_embeddings / chunk_counts[:, np.newaxis])

    return article_embeddings

body_train_chunked_embed = average_chunk_embeddings(
    train_chunks_embed, 
    train_article_numbers,
    len(y_train)
)

body_test_chunked_embed = average_chunk_embeddings(
    test_chunks_embed,
    test_article_numbers,
    len(y_test)
)

x_train = np.concatenate(
    [
        title_train_embed,
        body_train_chunked_embed
    ],
    axis=1
)

x_test = np.concatenate(
    [
        title_test_embed,
        body_test_chunked_embed
    ],
    axis=1
)

# param_grid = {
#     "C" : [0.01, 0.05, 0.1, 1, 2, 5, 10],
#     "class_weight" : [None, "balanced"]
# }

# grid_search = GridSearchCV(
#     estimator=LinearSVC(max_iter=5000),
#     param_grid=param_grid,
#     scoring="f1_macro",
#     cv=5,
#     n_jobs=-1,
#     verbose = 2
# )

# grid_search.fit(
#     x_train,
#     y_train
# )

# print("Best parameters:")
# print(grid_search.best_params_)

# print("\nBest cross-validation acuuracy")
# print(grid_search.best_score_)
# print()

# best_classifier = grid_search.best_estimator_

# tuned_predictions = best_classifier.predict(
#     x_test
# )

# print("Test accuracy:")
# print(accuracy_score(y_test, tuned_predictions))

# print("\nTest macro F1:")
# print(f1_score(
#     y_test,
#     tuned_predictions,
#     average="macro"
# ))

# print("\nTest weighted F1:")
# print(f1_score(
#     y_test,
#     tuned_predictions,
#     average="weighted"
# ))

# print("\nClassification report:")
# print(classification_report(
#     y_test,
#     tuned_predictions
# ))

classifier = LinearSVC(
    C = 0.1,
    class_weight = None,
    max_iter = 5000
)

classifier.fit(x_train, y_train)

predictions = classifier.predict(x_test)

print("Accuracy score: ")
print(accuracy_score(y_test, predictions))

print("Classification report: ")
print(classification_report(y_test, predictions))

print("Macro f1: ")
print(f1_score(y_test, predictions, average = "macro"))

print("Weighted f1: ")
print(f1_score(y_test, predictions, average = "weighted"))