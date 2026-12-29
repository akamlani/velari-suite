from __future__ import annotations
from collections.abc import Iterator, Mapping
from dataclasses     import asdict, is_dataclass
from typing          import Any, Dict, Tuple
from pydantic        import BaseModel


def _as_mapping(scores: Any) -> Mapping[str, Any]:
    """Convert a dataclass instance or pydantic model to a nested dict; a mapping is returned as it is.

    Args:
        scores (Any): A dataclass instance, a pydantic model, or a mapping.

    Returns:
        Mapping[str, Any]: The nested mapping to flatten.

    Raises:
        TypeError: If `scores` is none of the accepted kinds.
    """
    if is_dataclass(scores) and not isinstance(scores, type):
        return asdict(scores)
    if isinstance(scores, BaseModel):
        return scores.model_dump()
    if isinstance(scores, Mapping):
        return scores
    raise TypeError(f"flat_scores expects a dataclass instance, a pydantic model or a mapping, got {type(scores).__name__}")


def _walk(node: Mapping[str, Any], path: Tuple[str, ...] = ()) -> Iterator[Tuple[Tuple[str, ...], Any]]:
    """Yield `(path, value)` for every leaf under `node`, where `path` is the tuple of keys leading to it.

    Args:
        node (Mapping[str, Any]): The nested mapping to walk.
        path (Tuple[str, ...]): Keys already passed on the way to `node`.

    Yields:
        Tuple[Tuple[str, ...], Any]: The key path to one leaf and that leaf's value.
    """
    for key, value in node.items():
        if isinstance(value, Mapping):
            yield from _walk(value, path + (key,))
        else:
            yield path + (key,), value


def flat_scores(scores: Any) -> Dict[Tuple[str, ...], Any]:
    """Flatten a nested result into `{(group, ..., metric): value}` so a DataFrame shows each level as an index level.

    Accepts a dataclass instance (such as `ScorerClusterResult`), a pydantic model (such as `ScoreSummary`),
    or a nested mapping, at any depth. Each leaf is keyed by the path of field names that leads to it.

    Args:
        scores (Any): A dataclass instance, a pydantic model, or a nested mapping.

    Returns:
        Dict[Tuple[str, ...], Any]: One entry per leaf value, keyed by its path of field names.

    Raises:
        TypeError: If `scores` is not a dataclass instance, a pydantic model, or a mapping.

    Examples:
        Compare a clustering of the support-FAQ questions against their known categories:

        >>> categories = ["billing", "billing", "returns", "returns", "shipping", "shipping"]
        >>> labels     = [0, 0, 1, 1, 1, -1]                           # -1 is HDBSCAN noise
        >>> scores     = scorer_cluster(categories, labels)            # a ScorerClusterResult with five groups
        >>> flat       = flat_scores(scores)                           # keys are (group, metric) paths
        >>> flat[("matching", "purity")]
        0.8333333333333334
        >>> df_scores  = pd.DataFrame({"hdbscan": flat}).round(3)      # the group becomes a row-index level
        >>> df_scores.loc[["pairwise", "matching", "outliers"]]
                                   hdbscan
        pairwise adjusted_rand       0.444
                 fowlkes_mallows     0.577
        matching purity              0.833
                 matched_accuracy    0.833
        outliers noise_fraction      0.167
    """
    return dict(_walk(_as_mapping(scores)))
