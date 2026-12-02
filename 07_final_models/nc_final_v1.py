

import pandas as pd

# train_df = pd.read_csv("news_train_v1.csv")
# dev_df = pd.read_csv("news_dev_v1.csv")
# reviewed_errors_df = pd.read_csv("news_error_analysis_reviewed_v2.csv")

# corrected_label_map = (reviewed_errors_df.set_index("id")["corrected_label"])

# dev_df["category_corrected"] = (dev_df["id"].map(corrected_label_map).fillna(dev_df["category_pri"]))

# labels_changed = (dev_df["category_pri"]!= dev_df["category_corrected"]).sum()

# y_train = train_df["category_pri"]
# y_dev = dev_df["category_corrected"]

# dev_corrected_df = dev_df.copy()
# dev_corrected_df["category_pri"] = dev_corrected_df["category_corrected"]

# dev_corrected_df = dev_corrected_df.drop(columns=["category_corrected"])

# dev_corrected_df.to_csv("news_dev_corrected_v2.csv", index=False)

# print("Corrected dev file saved:", dev_corrected_df.shape)

train_df = pd.read_csv("news_train_v1.csv")
dev_df = pd.read_csv("news_dev_corrected_v2.csv")

train_final = train_df[["category_pri", "title", "body"]].copy()
dev_final = dev_df[["category_pri", "title", "body"]].copy()

final_df = pd.concat([train_final, dev_final], ignore_index = True)

final_df = final_df.rename(columns = {"category_pri" : "category"})

final_df = final_df[["category", "title", "body"]]

final_df.to_csv("news_dataset_final.csv", index = False)

print("Final shape:", final_df.shape)
print(final_df["category"].value_counts())