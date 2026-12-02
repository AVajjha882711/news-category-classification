# Semantic Embedding Experiments

This stage explores transformer-based semantic representations as an alternative to traditional TF-IDF features for news article classification.

## Embedding Model

The experiments use the pretrained `sentence-transformers/all-mpnet-base-v2` model to generate 768-dimensional embeddings.

## Version 1 — Direct Embeddings

Headlines and article bodies are encoded independently. The resulting embeddings are concatenated into a 1,536-dimensional feature representation for each article.

## Version 2 — Chunk-Based Embeddings

To address the input token limitations of the pretrained model, a chunk-based approach was implemented:

1. Tokenise the article body.
2. Divide the tokens into chunks within the model's input limit.
3. Generate an embedding for each chunk.
4. Retain the article index associated with each chunk.
5. Average the chunk embeddings to obtain an article-level representation.
6. Concatenate the article-level embedding with the headline embedding.
7. Perform multiclass classification using LinearSVC.

This approach allows longer articles to be represented without relying exclusively on truncated input.

## Dataset Dependencies

Both experiments use `news_dataset_redesigned_NoMerge.csv`, with selective downsampling of ARTS & CULTURE and an 80:20 stratified train-test split.

## Generated Embeddings

Precomputed embeddings and article indices are not distributed with this repository. They must be regenerated using the corresponding dataset and embedding generation procedure.

The semantic embedding experiments were exploratory alternatives to the traditional feature-based classification models.

## Usage

From the repository root, generate the required embeddings:

```bash
python 05_semantic_embeddings/generate_embeddings.py
```

Run the direct embedding experiment:

```bash
python 05_semantic_embeddings/nc_sentence_embeddings.py
```

Run the chunk-based embedding experiment:

```bash
python 05_semantic_embeddings/nc_sentence_embeddings_v2.py
```

Embedding generation is computationally intensive and may take considerable time on CPU-only systems.
