from __future__ import annotations
import  numpy as np
from    scipy.optimize            import linear_sum_assignment
from    sklearn                   import metrics
from    sklearn.metrics.cluster   import contingency_matrix
from    sklearn.metrics.pairwise  import cosine_similarity
from    typing                    import Any, Optional, Union
# package modules
from    ....schemas.cluster       import ScorerClusterResult


def _to_matrix(x: Any) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    return arr.reshape(1, -1) if arr.ndim < 2 else arr.reshape(arr.shape[0], -1)


def cosine_similarity_matrix(a: Any, b: Optional[Any] = None) -> np.ndarray:
    """Pairwise cosine similarity between embeddings; any-dimension inputs are flattened to (n_samples, n_features).

    Args:
        a (Any): List or array: 1D (n,) is one sample; 2D (n_a, n) is a batch; ND keeps axis 0 and flattens the rest.
        b (Optional[Any]): Same forms as `a`; defaults to `a` (self-similarity).

    Returns:
        np.ndarray: Similarity matrix of shape (n_a, n_b), values in [-1, 1].

    Examples:
        >>> query  = [0.1, 0.8, 0.3, 0.5]                                    # 1D: one query embedding
        >>> corpus = [[0.2, 0.7, 0.4, 0.6], [0.5, 0.3, 0.8, 0.1]]            # 2D: two document embeddings
        >>> scores = cosine_similarity_matrix(query, corpus)
        >>> scores
        array([[0.981, 0.586]])
        >>> score_doc_0, score_doc_1 = scores[0]                             # unpack the single query row
        >>> cosine_similarity_matrix(corpus)                                        # self-similarity, shape (2, 2)
        array([[1.   , 0.677],
               [0.677, 1.   ]])
        >>> cosine_similarity_matrix(np.ones((2, 2, 2)), np.ones((3, 2, 2))).shape  # 3D: trailing axes flattened
        (2, 3)
    """
    return cosine_similarity(_to_matrix(a), None if b is None else _to_matrix(b))


def scorer_cluster(y: Any, yhat: Any) -> ScorerClusterResult:
    """Agreement between known categories and discovered clusters, grouped by what each family of scores measures.

    Args:
        y (Any): Known category per row.
        yhat (Any): Cluster label per row; HDBSCAN noise (`-1`) is scored as one more cluster.

    Returns:
        ScorerClusterResult: Scores by group, then metric; 1.0 is a perfect match except `noise_fraction`.
            `pairwise`: `adjusted_rand` (chance-corrected), `fowlkes_mallows`.
            `information`: `adjusted_mutual_info` (chance-corrected), `normalized_mutual_info`.
            `entropy`: `homogeneity` (one category per cluster), `completeness` (one cluster per category),
                `v_measure` (their harmonic mean); read the first two together.
            `matching`: `purity` (rows in their cluster's majority category), `matched_accuracy` (rows correct under the
                best one-to-one cluster-to-category assignment).
            `outliers`: `noise_fraction` (share of rows labeled `-1`; 0.0 for KMeans).
            Scores that are not chance-corrected rise as clusters multiply.

    Examples:
        >>> labels = HDBSCANDriver(min_cluster_size=2).fit_predict(reduced_faq_embeddings)
        >>> scores = scorer_cluster(df_faq["category"], labels)
        >>> scores.pairwise.adjusted_rand, scores.outliers.noise_fraction
    """
    y, yhat    = np.asarray(y), np.asarray(yhat)
    # rows: categories, columns: clusters
    counts     = np.asarray(contingency_matrix(y, yhat))
    rows, cols = linear_sum_assignment(counts, maximize=True)
    return ScorerClusterResult(
        pairwise=ScorerClusterResult.Pairwise(
            adjusted_rand          = float(metrics.adjusted_rand_score(y, yhat)),
            fowlkes_mallows        = float(metrics.fowlkes_mallows_score(y, yhat)),
        ),
        information=ScorerClusterResult.Information(
            adjusted_mutual_info   = float(metrics.adjusted_mutual_info_score(y, yhat)),
            normalized_mutual_info = float(metrics.normalized_mutual_info_score(y, yhat)),
        ),
        entropy=ScorerClusterResult.Entropy(
            homogeneity            = float(metrics.homogeneity_score(y, yhat)),
            completeness           = float(metrics.completeness_score(y, yhat)),
            v_measure              = float(metrics.v_measure_score(y, yhat)),
        ),
        matching=ScorerClusterResult.Matching(
            purity                 = float(counts.max(axis=0).sum() / counts.sum()),
            matched_accuracy       = float(counts[rows, cols].sum() / counts.sum()),
        ),
        outliers=ScorerClusterResult.Outliers(
            noise_fraction         = float((yhat == -1).mean()),
        ),
    )
