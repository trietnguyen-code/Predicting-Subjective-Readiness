"""Paired comparisons that respect the grouping of days within participants."""
import numpy as np
from scipy import stats


def sign_test(difference):
    """Two-sided exact sign test; negative differences are wins. Ties are dropped."""
    difference = np.asarray(difference)
    wins, n = int((difference < 0).sum()), int((difference != 0).sum())
    return wins, float(stats.binomtest(wins, n).pvalue)


def cluster_bootstrap(difference, groups, resamples, seed):
    """Resample participants, keep all their days; returns (95% CI, share of resamples below 0)."""
    difference, groups = np.asarray(difference), np.asarray(groups)
    _, code = np.unique(groups, return_inverse=True)
    total, count = np.bincount(code, difference), np.bincount(code)
    pick = np.random.default_rng(seed).integers(0, len(count), (resamples, len(count)))
    means = total[pick].sum(1) / count[pick].sum(1)
    return np.percentile(means, [2.5, 97.5]).tolist(), float((means < 0).mean())


def compare(error_a, error_b, groups, resamples, seed):
    """Compare absolute errors day by day; negative mean difference favours a."""
    difference = np.asarray(error_a) - np.asarray(error_b)
    ci, share = cluster_bootstrap(difference, groups, resamples, seed)
    t = stats.ttest_rel(error_a, error_b)
    w = stats.wilcoxon(error_a, error_b)
    return {"mean_difference": float(difference.mean()), "cluster_ci95": ci, "share_of_resamples_better": share,
            "t": float(t.statistic), "t_p": float(t.pvalue), "wilcoxon_W": float(w.statistic), "wilcoxon_p": float(w.pvalue)}
