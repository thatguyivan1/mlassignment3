

from sklearn.metrics import f1_score, recall_score, confusion_matrix, accuracy_score
import numpy as np
from scipy import stats

def evaluate_performance(y_true, y_pred, class_labels=None):
    if class_labels is not None:
        labels = np.array(class_labels)
    else:
        labels = np.unique(np.concatenate([y_true, y_pred]))

    # core metrics for imbalance analysis
    metrics = {
        'macro_f1': f1_score(y_true, y_pred, average='macro', zero_division=0, labels=labels),
        'macro_recall': recall_score(y_true, y_pred, average='macro', zero_division=0, labels=labels),
        'per_class_f1': f1_score(y_true, y_pred, average=None, zero_division=0, labels=labels),
        'per_class_recall': recall_score(y_true, y_pred, average=None, zero_division=0, labels=labels),
        'confusion_matrix': confusion_matrix(y_true, y_pred, labels=labels),
        'accuracy': accuracy_score(y_true, y_pred)
    }

    #  per-class sample counts from test set
    class_counts = {}
    for c in labels:
        class_counts[int(c)] = int(np.sum(y_true == c))
    metrics['test_class_counts'] = class_counts

    return metrics


def compare_methods(baseline_results, incremental_results, alpha=0.05):
    baseline_array = np.array(baseline_results)
    incremental_array = np.array(incremental_results)

    # Paired t-test (same data splits)
    t_statistic, p_value = stats.ttest_rel(incremental_array, baseline_array)

    mean_baseline = np.mean(baseline_array)
    mean_incremental = np.mean(incremental_array)
    std_baseline = np.std(baseline_array)
    std_incremental = np.std(incremental_array)

    # Percentage improvement
    if mean_baseline > 0:
        percent_improvement = ((mean_incremental - mean_baseline) / mean_baseline) * 100
    else:
        percent_improvement = np.inf if mean_incremental > 0 else 0

    comparison = {
        'baseline_mean': mean_baseline,
        'baseline_std': std_baseline,
        'incremental_mean': mean_incremental,
        'incremental_std': std_incremental,
        'absolute_improvement': mean_incremental - mean_baseline,
        'percent_improvement': percent_improvement,
        't_statistic': t_statistic,
        'p_value': p_value,
        'significant': p_value < alpha,
        'significance_level': '**' if p_value < 0.01 else ('*' if p_value < 0.05 else 'ns')
    }

    return comparison


def analyse_minority_performance(baseline_per_class, incremental_per_class, class_counts, label_order=None):
    # Create label to position mapping
    if label_order is not None:
        label_to_pos = {int(lbl): i for i, lbl in enumerate(label_order)}
    else:
        label_to_pos = {int(lbl): int(lbl) for lbl in class_counts.keys()}

    #  minority classes (bottom 3 by count)
    sorted_classes = sorted(class_counts.items(), key=lambda x: x[1])
    minority_classes = [c for c, _ in sorted_classes[:min(3, len(sorted_classes))]]

    analysis = {}

    for minority_class in minority_classes:
        pos = label_to_pos[minority_class]
        baseline_scores = [run[pos] for run in baseline_per_class]
        incremental_scores = [run[pos] for run in incremental_per_class]

        baseline_mean = np.mean(baseline_scores)
        incremental_mean = np.mean(incremental_scores)

        if baseline_mean > 0:
            improvement = ((incremental_mean - baseline_mean) / baseline_mean) * 100
        else:
            improvement = np.inf if incremental_mean > 0 else 0

        analysis[int(minority_class)] = {
            'sample_count': class_counts[minority_class],
            'baseline_f1_mean': baseline_mean,
            'baseline_f1_std': np.std(baseline_scores),
            'incremental_f1_mean': incremental_mean,
            'incremental_f1_std': np.std(incremental_scores),
            'improvement_percent': improvement
        }

    return analysis