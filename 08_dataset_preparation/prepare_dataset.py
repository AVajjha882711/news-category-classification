"""Reconstruct the historical news classification datasets from the Kaggle CSV."""
import json
import hashlib
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent

def mapping(name):
    return {int(k): v for k, v in json.loads((HERE / name).read_text()).items()}

def main():
    df = pd.read_csv('news_dataset.csv')
    assert len(df) == 6877 and list(df.columns) == ['category', 'title', 'body']
    for col in ['title', 'body']:
        df[col] = (df[col].fillna('').str.replace('\r\n', '\n', regex=False)
                   .str.replace('\r', '\n', regex=False).str.replace('\u2028', '', regex=False))
    fingerprint = hashlib.sha256(df.to_csv(index=False, lineterminator='\n').encode('utf-8')).hexdigest()
    if fingerprint != '0d7a759d1caf5318830883066d046c2bc2733897dfff950c339087a7cd71b412':
        raise ValueError('Dataset content or row order differs from the verified source.')
    df['category_org'] = df['category']
    df['category_pri'] = df['category']
    df['women_focused'] = df['category'].eq('WOMEN').astype(int)
    df['text'] = df['title'] + ' ' + df['body']
    df = pd.concat([df[df.women_focused.eq(0)], df[df.women_focused.eq(1)]], ignore_index=True)
    reassign = mapping('category_reassignments.json')
    assert set(reassign) == set(df.index[df.women_focused.eq(1)])
    df['suggestion_1'] = df.index.to_series().map(reassign)
    df['category_pri'] = df['suggestion_1'].fillna(df['category_pri'])
    df.to_csv('news_dataset_redesigned_NoMerge.csv', index=False)
    df.insert(0, 'id', range(len(df)))
    large = df.category_pri.eq('ARTS & CULTURE')
    sampled = df[large].groupby('category_pri', group_keys=False).sample(n=500, random_state=42)
    balanced = pd.concat([df[~large], sampled], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    clean = balanced[balanced.body.str.strip().ne('')].copy()
    assert len(clean) == 6259
    clean.to_csv('news_dataset_clean_v1.csv', index=False)
    # Historical cleaning script reloaded the CSV before splitting.
    clean = pd.read_csv('news_dataset_clean_v1.csv')
    train, dev = train_test_split(clean, test_size=0.2, random_state=42, stratify=clean.category_pri)
    train.to_csv('news_train_v1.csv')
    dev.to_csv('news_dev_v1.csv')
    corrections = mapping('label_corrections.json')
    assert set(corrections).issubset(set(dev.id))
    dev = dev.copy()
    dev['category_pri'] = dev.id.map(corrections).fillna(dev.category_pri)
    dev.to_csv('news_dev_corrected_v2.csv')
    cols = ['category_pri', 'title', 'body']
    final = pd.concat([train[cols], dev[cols]], ignore_index=True).rename(columns={'category_pri': 'category'})
    final.to_csv('news_dataset_final.csv', index=False)
    print(f'Prepared {len(final)} articles across {final.category.nunique()} categories.')

if __name__ == '__main__':
    main()
