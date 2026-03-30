# Nearest Neighbor Search with Embeddings

## Overview

This example demonstrates how to perform **nearest neighbor search** using text embeddings.

Given a query, the system retrieves the most semantically similar documents by comparing vector representations.

Nearest neighbor search is a core component of modern AI systems such as:

* vector databases
* semantic search engines
* retrieval pipelines
* recommendation systems

---

## From Embeddings to Retrieval

Each document is converted into a vector representation using a language model.

Example:

```text
"Pizza is a popular Italian dish"
↓
[0.12, -0.48, 0.91, ...]
```

A query is also converted into a vector:

```text
"food with cheese"
↓
[0.09, -0.37, 0.82, ...]
```

The system then finds the **closest vectors** to the query vector.

---

## What Is Nearest Neighbor Search?

Nearest neighbor search identifies the data points that are closest to a given query in vector space.

Given:

* a query vector
* a set of document vectors

the goal is to find the vectors with the smallest **distance** to the query.

---

## Distance vs Similarity

This example uses **cosine distance**, which is derived from cosine similarity.

* cosine similarity → higher is more similar
* cosine distance → lower is more similar

Relationship:

```text
cosine distance = 1 - cosine similarity
```

---

## Algorithm Used

This example uses:

* scikit-learn `NearestNeighbors`

It performs an **exact nearest neighbor search**:

1. Store all document vectors
2. Compare the query vector against each document vector
3. Return the closest matches

For small datasets, this approach is simple and effective.

For large-scale systems, specialized vector databases are used.

---

## Libraries Used

* sentence-transformers — generate embeddings
* scikit-learn — nearest neighbor search

Embedding model:

```text
all-MiniLM-L6-v2
```

Produces **384-dimensional vectors**.

---

## Installation

```bash
pip install sentence-transformers scikit-learn
```

---

## Running the Example

```bash
python main.py
```

Example output:

```text
Query: food with cheese

Result 1: Pizza is a popular Italian dish.
Distance: 0.35
```

The system retrieves the most semantically similar documents based on vector distance.

---

## Notes

This example performs a **linear scan** over all vectors.

In production systems with millions of vectors, approximate nearest neighbor (ANN) algorithms are used for efficiency.

---

## References

* Hugging Face
* sentence-transformers
* scikit-learn
