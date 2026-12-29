from __future__ import annotations
from dataclasses import dataclass


@dataclass
class ScorerClusterResult(object):
    """Agreement between known categories and discovered clusters, grouped by what each family of scores measures.

    Examples:
        >>> scores = scorer_cluster(df_faq["category"], labels)
        >>> scores.pairwise.adjusted_rand, scores.outliers.noise_fraction
    """
    @dataclass
    class Pairwise:
        """Do pairs of rows land together (or apart) in both the categories and the clusters?"""
        adjusted_rand:          float
        fowlkes_mallows:        float

    @dataclass
    class Information:
        """How much does knowing the cluster tell you about the category?"""
        adjusted_mutual_info:   float
        normalized_mutual_info: float

    @dataclass
    class Entropy:
        """Are clusters single-category (homogeneity) and categories single-cluster (completeness)?"""
        homogeneity:            float
        completeness:           float
        v_measure:              float

    @dataclass
    class Matching:
        """What share of rows is right if each cluster is named after its best category?"""
        purity:                 float
        matched_accuracy:       float

    @dataclass
    class Outliers:
        """How many rows were left unclustered as noise?"""
        noise_fraction:         float

    pairwise:    ScorerClusterResult.Pairwise
    information: ScorerClusterResult.Information
    entropy:     ScorerClusterResult.Entropy
    matching:    ScorerClusterResult.Matching
    outliers:    ScorerClusterResult.Outliers
