# Data cleaning

import pandas as pd
from sklearn.model_selection import train_test_split

# df = pd.read_csv("news_dataset_redesigned_NoMerge.csv")

# if "id" not in df.columns:
#     df.insert(0, "id", range(len(df)))

# large_categories = ["ARTS & CULTURE"]

# sampled_large = (
#     df[df["category_pri"].isin(large_categories)]
#     .groupby("category_pri", group_keys=False)
#     .sample(n=500, random_state=42)
# )

# other_categories = df[~df["category_pri"].isin(large_categories)]

# balanced_df = pd.concat(
#     [other_categories, sampled_large],
#     ignore_index=True
# ).sample(frac=1, random_state=42).reset_index(drop=True)

# print("Shape after balancing:", balanced_df.shape)

# empty_body_mask = (
#     balanced_df["body"].fillna("").astype(str).str.strip().eq("")
# )

# print("Empty body rows: ", empty_body_mask.sum())

# print(balanced_df.loc[empty_body_mask, ["id", "title", "category_pri"]])

# clean_df = balanced_df.loc[~empty_body_mask].copy()

# print("original shape: ", balanced_df.shape)
# print("Cleaned shape: ", clean_df.shape)

# clean_df.to_csv("news_dataset_clean_v1.csv", index = False)

df = pd.read_csv("news_dataset_clean_v1.csv")

train_df, dev_df = train_test_split(
    df,
    test_size = 0.2,
    random_state = 42,
    stratify = df["category_pri"]
)

train_df.to_csv("news_train_v1.csv")
dev_df.to_csv("news_dev_v1.csv")

print("Training shape:", train_df.shape)
print("Development shape:", dev_df.shape)

print("Overlapping IDs:",len(set(train_df["id"]) & set(dev_df["id"])))