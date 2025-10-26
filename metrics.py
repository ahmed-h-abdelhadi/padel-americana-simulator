
from typing import Dict, List, Tuple
import math
from collections import defaultdict
from models import Player

def rank(values_by_id: Dict[int, float], reverse: bool = True) -> Dict[int, int]:
    # reverse True means larger is better
    items = sorted(values_by_id.items(), key=lambda x: (x[1], x[0]), reverse=reverse)
    ranks = {}
    r = 1
    for i, (pid, val) in enumerate(items):
        if i > 0 and val == items[i-1][1]:
            # tie gets same rank as previous
            ranks[pid] = r
        else:
            r = i + 1
            ranks[pid] = r
    return ranks

def spearman_corr(a: Dict[int, float], b: Dict[int, float]) -> float:
    """
    Spearman rank correlation coefficient.
    Measures monotonic relationship between rankings.
    Range: [-1, 1] where 1 = perfect agreement, 0 = no correlation, -1 = perfect disagreement
    """
    ra = rank(a, reverse=True)
    rb = rank(b, reverse=True)
    ids = set(ra.keys()) & set(rb.keys())
    if len(ids) < 2:
        return 0.0
    n = len(ids)
    d2 = 0.0
    for i in ids:
        d = ra[i] - rb[i]
        d2 += d * d
    return 1.0 - (6.0 * d2) / (n * (n*n - 1))

def pearson_corr(a: Dict[int, float], b: Dict[int, float]) -> float:
    """
    Pearson correlation coefficient.
    Measures linear relationship between actual values (not just ranks).
    Range: [-1, 1] where 1 = perfect positive linear, 0 = no linear correlation, -1 = perfect negative linear
    """
    ids = set(a.keys()) & set(b.keys())
    if len(ids) < 2:
        return 0.0

    vals_a = [a[i] for i in ids]
    vals_b = [b[i] for i in ids]

    mean_a = sum(vals_a) / len(vals_a)
    mean_b = sum(vals_b) / len(vals_b)

    numerator = sum((vals_a[i] - mean_a) * (vals_b[i] - mean_b) for i in range(len(vals_a)))
    denom_a = math.sqrt(sum((v - mean_a)**2 for v in vals_a))
    denom_b = math.sqrt(sum((v - mean_b)**2 for v in vals_b))

    if denom_a == 0 or denom_b == 0:
        return 0.0

    return numerator / (denom_a * denom_b)

def kendall_tau(a: Dict[int, float], b: Dict[int, float]) -> float:
    """
    Kendall's Tau correlation coefficient.
    Measures ordinal association based on concordant/discordant pairs.
    Range: [-1, 1]. More robust to outliers than Spearman.
    """
    ids = sorted(set(a.keys()) & set(b.keys()))
    if len(ids) < 2:
        return 0.0

    n = len(ids)
    concordant = 0
    discordant = 0

    for i in range(n):
        for j in range(i + 1, n):
            sign_a = (a[ids[i]] > a[ids[j]]) - (a[ids[i]] < a[ids[j]])
            sign_b = (b[ids[i]] > b[ids[j]]) - (b[ids[i]] < b[ids[j]])

            if sign_a * sign_b > 0:
                concordant += 1
            elif sign_a * sign_b < 0:
                discordant += 1

    total_pairs = n * (n - 1) / 2
    return (concordant - discordant) / total_pairs if total_pairs > 0 else 0.0

def top_k_overlap(a: Dict[int, float], b: Dict[int, float], k: int = 3) -> float:
    """
    Measures overlap in top-k rankings.
    Returns fraction of top-k items that appear in both top-k sets.
    Range: [0, 1] where 1 = complete overlap, 0 = no overlap
    """
    if k <= 0:
        return 0.0

    ids = set(a.keys()) & set(b.keys())
    if len(ids) < k:
        k = len(ids)
    if k == 0:
        return 0.0

    top_k_a = set(sorted(ids, key=lambda x: a[x], reverse=True)[:k])
    top_k_b = set(sorted(ids, key=lambda x: b[x], reverse=True)[:k])

    return len(top_k_a & top_k_b) / k

def mean_absolute_rank_error(a: Dict[int, float], b: Dict[int, float]) -> float:
    """
    Mean absolute difference in rankings.
    Lower is better. Measures average rank distance.
    Range: [0, n-1] where 0 = perfect, n-1 = maximum error
    """
    ra = rank(a, reverse=True)
    rb = rank(b, reverse=True)
    ids = set(ra.keys()) & set(rb.keys())
    if len(ids) == 0:
        return 0.0

    return sum(abs(ra[i] - rb[i]) for i in ids) / len(ids)

def normalized_discounted_cumulative_gain(standings: Dict[int, float], true_skills: Dict[int, float]) -> float:
    """
    NDCG@all - measures ranking quality with position-based discounting.
    Higher positions matter more. Range: [0, 1] where 1 = perfect ranking.
    Commonly used in information retrieval.

    Modified for potentially negative skill values by normalizing to positive relevance scores.
    """
    ids = sorted(set(standings.keys()) & set(true_skills.keys()))
    if len(ids) == 0:
        return 0.0

    # Normalize skills to positive values (shift by min + add small constant)
    min_skill = min(true_skills.values())
    relevance = {pid: true_skills[pid] - min_skill + 0.1 for pid in ids}

    # Sort by predicted standings
    sorted_by_standings = sorted(ids, key=lambda x: standings[x], reverse=True)

    # DCG: sum of (relevance / log2(position + 1))
    dcg = sum((relevance[pid]) / math.log2(i + 2) for i, pid in enumerate(sorted_by_standings))

    # IDCG: DCG if sorted by true skills (perfect ranking)
    sorted_by_true = sorted(ids, key=lambda x: true_skills[x], reverse=True)
    idcg = sum((relevance[pid]) / math.log2(i + 2) for i, pid in enumerate(sorted_by_true))

    return dcg / idcg if idcg > 0 else 0.0

def winner_accuracy(standings: Dict[int, float], true_skills: Dict[int, float]) -> float:
    """
    Binary accuracy: does the system correctly identify the best player?
    Range: [0, 1] where 1 = correct winner identified
    """
    ids = set(standings.keys()) & set(true_skills.keys())
    if len(ids) == 0:
        return 0.0

    predicted_winner = max(ids, key=lambda x: standings[x])
    true_winner = max(ids, key=lambda x: true_skills[x])

    return 1.0 if predicted_winner == true_winner else 0.0

def compute_basic_metrics(standings_final: Dict[int, float], players: List[Player]) -> Dict[str, float]:
    """
    Compute comprehensive set of metrics comparing final standings to true player skills.

    Returns dictionary with multiple metrics:
    - Correlation metrics: spearman, pearson, kendall_tau
    - Ranking metrics: top_3_overlap, mean_rank_error, ndcg
    - Accuracy metrics: winner_accuracy
    """
    mu_by_id = {p.id: p.mu for p in players}
    # filter to active ids present in standings
    common_ids = set(standings_final.keys()) & set(mu_by_id.keys())
    standings = {i: standings_final[i] for i in common_ids}
    skills = {i: mu_by_id[i] for i in common_ids}

    return {
        # Rank correlation metrics
        "spearman_correlation": spearman_corr(standings, skills),
        "pearson_correlation": pearson_corr(standings, skills),
        "kendall_tau": kendall_tau(standings, skills),

        # Top-k metrics
        "top_3_overlap": top_k_overlap(standings, skills, k=3),
        "top_5_overlap": top_k_overlap(standings, skills, k=5),

        # Error metrics
        "mean_rank_error": mean_absolute_rank_error(standings, skills),

        # Information retrieval metrics
        "ndcg": normalized_discounted_cumulative_gain(standings, skills),

        # Accuracy metrics
        "winner_accuracy": winner_accuracy(standings, skills),
    }
