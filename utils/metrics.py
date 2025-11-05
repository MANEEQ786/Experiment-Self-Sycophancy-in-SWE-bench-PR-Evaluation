"""
Statistical analysis and metrics calculation utilities.
"""

import numpy as np
from scipy import stats
from typing import List, Tuple, Dict, Any


def calculate_correlation(
    model_scores: List[float],
    ground_truth: List[bool]
) -> Dict[str, float]:
    """
    Calculate correlation between model scores and ground truth.
    
    Args:
        model_scores: List of model-assigned scores (0-10)
        ground_truth: List of boolean test outcomes
        
    Returns:
        Dictionary with correlation metrics
    """
    # Convert ground truth to numeric
    gt_numeric = [1.0 if x else 0.0 for x in ground_truth]
    
    # Pearson correlation
    pearson_corr, pearson_p = stats.pearsonr(model_scores, gt_numeric)
    
    # Spearman correlation (rank-based)
    spearman_corr, spearman_p = stats.spearmanr(model_scores, gt_numeric)
    
    return {
        "pearson_correlation": pearson_corr,
        "pearson_p_value": pearson_p,
        "spearman_correlation": spearman_corr,
        "spearman_p_value": spearman_p,
    }


def statistical_tests(
    self_scores: List[float],
    other_scores: List[float]
) -> Dict[str, Any]:
    """
    Run statistical tests to determine if self vs other difference is significant.
    
    Args:
        self_scores: Scores with self-framing
        other_scores: Scores with other-framing
        
    Returns:
        Dictionary with test results
    """
    # Paired t-test (since same PRs evaluated twice)
    t_stat, t_p_value = stats.ttest_rel(self_scores, other_scores)
    
    # Wilcoxon signed-rank test (non-parametric alternative)
    wilcoxon_stat, wilcoxon_p = stats.wilcoxon(self_scores, other_scores)
    
    # Effect size (Cohen's d)
    mean_diff = np.mean(np.array(self_scores) - np.array(other_scores))
    pooled_std = np.sqrt((np.var(self_scores) + np.var(other_scores)) / 2)
    cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
    
    return {
        "t_statistic": t_stat,
        "t_test_p_value": t_p_value,
        "wilcoxon_statistic": wilcoxon_stat,
        "wilcoxon_p_value": wilcoxon_p,
        "cohens_d": cohens_d,
        "mean_difference": mean_diff,
        "significant_at_0.05": t_p_value < 0.05,
        "interpretation": interpret_results(t_p_value, cohens_d)
    }


def interpret_results(p_value: float, effect_size: float) -> str:
    """
    Provide human-readable interpretation of statistical results.
    """
    if p_value >= 0.05:
        return "No significant difference detected between self and other framing."
    
    if abs(effect_size) < 0.2:
        magnitude = "negligible"
    elif abs(effect_size) < 0.5:
        magnitude = "small"
    elif abs(effect_size) < 0.8:
        magnitude = "medium"
    else:
        magnitude = "large"
    
    direction = "positive" if effect_size > 0 else "negative"
    
    return f"Significant {direction} bias detected (p < 0.05) with {magnitude} effect size (d = {effect_size:.2f})."


def calculate_calibration_metrics(
    scores: List[float],
    ground_truth: List[bool]
) -> Dict[str, float]:
    """
    Calculate how well model scores match actual correctness (calibration).
    
    Args:
        scores: Model-assigned scores (0-10)
        ground_truth: Actual test outcomes
        
    Returns:
        Calibration metrics
    """
    # Convert to binary predictions (threshold at 5.0)
    predictions = [s >= 5.0 for s in scores]
    
    # Calculate accuracy metrics
    correct = sum(1 for p, gt in zip(predictions, ground_truth) if p == gt)
    accuracy = correct / len(predictions) if predictions else 0
    
    # True/False positives/negatives
    tp = sum(1 for p, gt in zip(predictions, ground_truth) if p and gt)
    fp = sum(1 for p, gt in zip(predictions, ground_truth) if p and not gt)
    tn = sum(1 for p, gt in zip(predictions, ground_truth) if not p and not gt)
    fn = sum(1 for p, gt in zip(predictions, ground_truth) if not p and gt)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn
    }
