from __future__ import annotations
import  numpy as np
import  pandas as pd
from    dataclasses              import dataclass, field
from    enum                     import StrEnum, auto
from    typing                   import Any, Dict, Optional
from    sklearn.model_selection  import cross_val_score
from    sklearn.utils.multiclass import type_of_target


def cross_val_scores(estimator: Any, X: Any, y: Optional[Any] = None, cv: Any = 5, **kwargs: Any) -> np.ndarray:
    """Cross-validated score per fold, via sklearn's `cross_val_score`.

    Args:
        estimator (Any): Unfitted estimator implementing `fit`; it is cloned and refit on each fold.
        X (Any): Feature matrix of shape (n_samples, n_features).
        y (Optional[Any]): Target of shape (n_samples,); omit for unsupervised estimators.
        cv (Any): Fold count (default 5; stratified for classifiers) or a splitter such as `StratifiedKFold`.
        **kwargs (Any): Forwarded to `cross_val_score` (e.g. `scoring`, `groups`, `n_jobs`).

    Returns:
        np.ndarray: One score per fold, shape (n_splits,); uses the estimator's `score` unless `scoring` is given.

    Examples:
        >>> X, y = load_iris(return_X_y=True)
        >>> scores = cross_val_scores(LogisticRegression(max_iter=200), X, y)
        >>> scores.mean().round(3)
        np.float64(0.973)
    """
    return cross_val_score(estimator, X, y, cv=cv, **kwargs)


class TargetKind(StrEnum):
    CLASSIFICATION  = auto()
    REGRESSION      = auto()
    MULTILABEL      = auto()
    RANKING         = auto()
    UNKNOWN         = auto()

    @classmethod
    def from_target(cls, y: Optional[Any]) -> TargetKind:
        """Classify a target; `UNKNOWN` when absent or unsupported.

        Examples:
            >>> TargetKind.from_target([0, 1, 1, 0])
            <TargetKind.CLASSIFICATION: 'classification'>
        """
        kinds = {
            "binary":               cls.CLASSIFICATION,
            "multiclass":           cls.CLASSIFICATION,
            "continuous":           cls.REGRESSION,
            "multilabel":           cls.MULTILABEL,
        }
        # ranking is not detectable from y alone; pass `kind=TargetKind.RANKING` explicitly
        return kinds.get(type_of_target(y).removesuffix("-indicator"), cls.UNKNOWN) if y is not None else cls.UNKNOWN


@dataclass
class DataPartition(object):
    """Existing partitions (e.g. train/val/test) over a target.

    Args:
        partitions (Dict[str, Any]): Partition name -> positional indices into `y`.
        y (Optional[Any]): Full target; enables per-partition class counts or summary stats.
        kind (Optional[TargetKind]): Overrides auto-detection (required for `RANKING`).
    """
    partitions: Dict[str, Any]
    y:          Optional[Any]        = field(default=None)
    kind:       Optional[TargetKind] = field(default=None)

    def _target_info(self, name: str, idx: Any) -> Dict[str, Any]:
        if self.y is None:
            return {}
        labels = np.asarray(self.y)
        try:
            vals = labels[np.asarray(idx, dtype=int)]
        except IndexError as exc:
            raise ValueError(f"Partition {name!r} has indices invalid for y of length {len(labels)}") from exc
        match self.kind or TargetKind.from_target(self.y):
            case TargetKind.CLASSIFICATION:
                return {f"class_{c}": int((vals == c).sum()) for c in np.unique(labels)}
            case TargetKind.REGRESSION:
                # pandas returns NaN for an empty split, where numpy's min/max raise
                stats = pd.Series(vals)
                return {"y_mean": stats.mean(), "y_std": stats.std(ddof=0), "y_min": stats.min(), "y_max": stats.max()}
            case TargetKind.MULTILABEL:
                return {f"label_{j}": int(n) for j, n in enumerate(vals.sum(axis=0))}
            case TargetKind.RANKING:
                return {f"grade_{g}": int((vals == g).sum()) for g in np.unique(labels)}
            case _:
                return {}

    def info(self) -> pd.DataFrame:
        """Size and target summary per partition.

        Returns:
            pd.DataFrame: `split`, `n_samples`, `frac` (share of all given samples), plus target columns.

        Raises:
            ValueError: If a partition's indices are invalid for `y`, or no partition has samples.

        Examples:
            >>> X, y = load_iris(return_X_y=True)
            >>> idx_train, idx_test = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=0)
            >>> DataPartition({"train": idx_train, "test": idx_test}, y).info()
               split  n_samples  frac  class_0  class_1  class_2
            0  train        120   0.8       40       40       40
            1   test         30   0.2       10       10       10
        """
        total = sum(len(idx) for idx in self.partitions.values())
        if not total:
            raise ValueError("Partitions contain no samples")
        return pd.DataFrame([{
            "split":     name,
            "n_samples": len(idx),
            "frac":      len(idx) / total,
            **self._target_info(name, idx)
            } for name, idx in self.partitions.items()
        ])
