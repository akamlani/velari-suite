import  pandas as pd
from    typing      import Dict, List
from    pydantic    import BaseModel, Field, computed_field
# velari-evals
from    velari_evals.metrics.statistics import calc_column_stats, n_na
from    velari_evals.schemas.score      import ScoreSummary
# package modules
from    .record     import TrialRecord
from    ..types     import Status


class Result(BaseModel):
    """What one harness run produced: the harness name, one record per task input in order, and how long it took.

    `summary` has each scorer's mean, standard error and counts.
    """
    name:          str
    records:       List[TrialRecord]
    duration_sec:  float              = Field(ge=0)

    @computed_field
    @property
    def trials(self) -> Dict[Status, int]:
        """How many trials ended in each status; a run is complete even if every trial failed, so check `ERROR`."""
        return {status: sum(record.outcome.status == status for record in self.records) for status in Status}

    @computed_field
    @property
    def usage(self) -> Dict[str, float]:
        """Total of each usage key over the trials that reported it, such as tokens for a whole run."""
        totals: Dict[str, float] = {}
        for record in self.records:
            if (output := record.outcome.output) is not None:
                for name, amount in output.usage.items():
                    totals[name] = totals.get(name, 0.0) + amount
        return totals

    @computed_field
    @property
    def summary(self) -> Dict[str, ScoreSummary]:
        """Each scorer's mean, standard error and counts over the trials it scored, sorted by scorer name."""
        df_stats = (
            pd.DataFrame(
                [(name, score.value) for record in self.records for name, score in record.scores.items()],
                columns=["scorer", "value"],
            )
            .pipe(calc_column_stats, "value", by="scorer", stats=(n_na,))
        )
        return {
            str(name): ScoreSummary(
                mean=None if pd.isna(stats["mean"]) else stats["mean"],
                stderr=None if pd.isna(stats["sem"]) else stats["sem"],
                n=int(stats["count"]),
                invalid=int(stats["n_na"]),
            )
            for name, stats in df_stats.to_dict("index").items()
        }
