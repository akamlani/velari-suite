# Projecting and clustering embeddings

How to use the drivers in `velari_ai/integrations/sklearn/`, and how to read the results. `encoding.ipynb` shows them on the FAQ questions.

## Usage

Cluster in a few dimensions and draw in two. Full-size vectors sit too far apart for HDBSCAN, and a 2-D picture distorts distances too much to cluster on.

```python
reducer     = UMAPProjection(mode=ProjectionMode.TRANSFORM, n_components=5).fit(doc_vecs)
reduced     = reducer.transform(doc_vecs)
driver      = HDBSCANDriver(min_cluster_size=2, min_samples=1)
df_clusters = driver.to_frame(reduced, labels=categories)    # fits, then returns one row per text
q_reduced   = reducer.transform(query_vecs)                # queries use the already-fitted projection
driver.predict(q_reduced), driver.predict_proba(q_reduced)
```

| Driver | Use it for |
|---|---|
| `HDBSCANDriver` | finding the number of clusters itself; leaves outliers unassigned (`-1`) |
| `KMeansDriver` | a baseline when you know how many clusters to expect |

`scorer_cluster(categories, labels)` from `velari_evals` rates how well the clusters match the known categories, for example `scores.pairwise.adjusted_rand`. Prefer the chance-corrected scores (adjusted Rand, adjusted mutual information) on small datasets.

## Why a query can be noise and still score high

`predict` and `predict_proba` answer different questions. `predict` asks whether the query is in a dense enough spot to belong to a cluster, and returns `-1` if not. `predict_proba` asks which cluster is closest. A query at the edge of the data can fail the first test and still score high on one cluster.

## Limits

- With 20 questions and 2 to 4 per category, the results show what the tools do. They are not a verdict on a model.
- Results change with the model and the random seed.
- A 2-D position is approximate. Trust the cosine scores over the picture.
- `KMeansDriver.predict_proba` is a score based on distance, not a calibrated probability.
- GitHub does not draw the notebook's Plotly charts.
