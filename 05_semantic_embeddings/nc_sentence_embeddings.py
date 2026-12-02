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

# title_train_embed = embedding_model.encode(
#     title_train.tolist(),
#     batch_size = 32,
#     show_progress_bar = True,
#     convert_to_numpy = True
# )

# title_test_embed = embedding_model.encode(
#     title_test.tolist(),
#     batch_size = 32,
#     show_progress_bar = True,
#     convert_to_numpy = True
# )

# np.save("title_train_mpnet_embeddings.npy", title_train_embed)
# np.save("title_test_mpnet_embeddings.npy", title_test_embed)

# body_train_embed = embedding_model.encode(
#     body_train.tolist(),
#     batch_size = 32,
#     show_progress_bar = True,
#     convert_to_numpy = True
# )

# body_test_embed = embedding_model.encode(
#     body_test.tolist(),
#     batch_size = 32,
#     show_progress_bar = True,
#     convert_to_numpy = True
# )

# np.save("body_train_mpnet_embeddings.npy", body_train_embed)
# np.save("body_test_mpnet_embeddings.npy", body_test_embed)

body_train_embed = np.load("body_train_mpnet_embeddings.npy")
body_test_embed = np.load("body_test_mpnet_embeddings.npy")
title_train_embed = np.load("title_train_mpnet_embeddings.npy")
title_test_embed = np.load("title_test_mpnet_embeddings.npy")

x_train = np.concatenate(
    [title_train_embed, body_train_embed], 
    axis = 1
)

x_test = np.concatenate(
    [title_test_embed, body_test_embed], 
    axis = 1
)

classifier = LinearSVC(
    C = 0.1,
    class_weight = "balanced",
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





# param_grid = {
#     "C" : [0.01, 0.1, 1, 2, 5, 10],
#     "class_weight" : [None, "balanced"]
# }

# grid_search = GridSearchCV(
#     estimator=LinearSVC(max_iter=5000),
#     param_grid=param_grid,
#     scoring="accuracy",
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