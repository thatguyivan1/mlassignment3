

import numpy as np
from sklearn.model_selection import train_test_split
from collections import Counter
import time
import warnings
warnings.filterwarnings('ignore')

from baseline_model import train_baseline, predict_baseline
from incremental_model import IncrementalNeuralNet
from evaluate import evaluate_performance, compare_methods, analyse_minority_performance
from dataset_loader import load_yeast, load_glass, load_wine_red, print_class_distribution


def run_single_experiment(X, y, seed=42):
    """
    one holdout split
    """

    all_labels = np.unique(y)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)

    # class order:
    class_counts = Counter(y_train)
    class_order = [cls for cls, _ in sorted(class_counts.items(), key=lambda x: x[1])]

    results = {'seed': seed}

    # 1. Train and evaluate baseline
    start_time = time.time()
    baseline_model, baseline_params, baseline_cv_results = train_baseline(X_train, y_train, random_state=seed)
    baseline_preds = predict_baseline(baseline_model, X_test)
    baseline_time = time.time() - start_time

    baseline_metrics = evaluate_performance(y_test, baseline_preds, class_labels=all_labels)
    results['baseline'] = {
        'metrics': baseline_metrics,
        'architecture': baseline_params['hidden_layer_sizes'],
        'training_time': baseline_time,
        'cv_results': baseline_cv_results
    }

    # 2. Train and evaluate incremental
    start_time = time.time()
    inc_model = IncrementalNeuralNet(random_state=seed)
    inc_model.train_incremental(X_train, y_train, class_order)
    inc_preds = inc_model.predict(X_test)
    incremental_time = time.time() - start_time

    incremental_metrics = evaluate_performance(y_test, inc_preds, class_labels=all_labels)
    architecture_summary = inc_model.get_architecture_summary()

    results['incremental'] = {
        'metrics': incremental_metrics,
        'architecture': (architecture_summary['final_hidden_neurons'],) if architecture_summary['final_hidden_neurons'] > 0 else 'linear',
        'total_stages': architecture_summary['total_stages'],
        'growth_log': architecture_summary['growth_log'],
        'training_time': incremental_time
    }

    return results

def run_dataset_experiments(dataset_name, X, y, num_runs=10):
    """
    COMPLETE
    """
    print(f"Running experiments on {dataset_name} Dataset")
    print(f"Dataset shape: {X.shape}")
    print(f"Number of classes: {len(np.unique(y))}")
    print_class_distribution(y, dataset_name)

    all_results = []
    baseline_f1_scores = []
    incremental_f1_scores = []
    baseline_per_class_f1 = []
    incremental_per_class_f1 = []

    #  with different seeds
    print(f"\nRunning {num_runs} stratified holdout evaluations-")
    for seed in range(num_runs):
        print(f" Run {seed + 1}/{num_runs}...", end='', flush=True)

        result = run_single_experiment(X, y, seed)
        all_results.append(result)
        baseline_f1_scores.append(result['baseline']['metrics']['macro_f1'])
        incremental_f1_scores.append(result['incremental']['metrics']['macro_f1'])
        baseline_per_class_f1.append(result['baseline']['metrics']['per_class_f1'])
        incremental_per_class_f1.append(result['incremental']['metrics']['per_class_f1'])

        print(f" Baseline F1={result['baseline']['metrics']['macro_f1']:.3f}, "
              f"Incremental F1={result['incremental']['metrics']['macro_f1']:.3f}")

    # Statistical comparison
    comparison = compare_methods(baseline_f1_scores, incremental_f1_scores)

    class_counts = Counter(y)
    all_labels = np.unique(y)

    minority_analysis = analyse_minority_performance(baseline_per_class_f1, incremental_per_class_f1, class_counts, all_labels)
    baseline_architectures = [r['baseline']['architecture'] for r in all_results]
    incremental_architectures = [r['incremental']['architecture'] for r in all_results]
    baseline_mode = Counter(map(str, baseline_architectures)).most_common(1)[0][0] #most common
    inc_mode = Counter(map(str, incremental_architectures)).most_common(1)[0][0]

    # Average training times
    avg_baseline_time = np.mean([r['baseline']['training_time'] for r in all_results])
    avg_incremental_time = np.mean([r['incremental']['training_time'] for r in all_results])
    avg_stages = np.mean([r['incremental']['total_stages'] for r in all_results])

    # Compile final results
    final_results = {
        'dataset_name': dataset_name,
        'dataset_shape': X.shape,
        'num_classes': len(np.unique(y)),
        'class_distribution': dict(Counter(y)),
        'num_runs': num_runs,
        'individual_runs': all_results,
        'statistical_comparison': comparison,
        'minority_analysis': minority_analysis,
        'baseline_architecture': baseline_mode,
        'incremental_architecture': inc_mode,
        'avg_baseline_time': avg_baseline_time,
        'avg_incremental_time': avg_incremental_time,
        'avg_total_stages': avg_stages
    }

    # Print summary
    print(f"RESULTS SUMMARY , {dataset_name}")
    print("="*60)
    print(f"Baseline: {comparison['baseline_mean']:.3f} ± {comparison['baseline_std']:.3f} "
          f"(Architecture: {baseline_mode})")
    print(f"Incremental: {comparison['incremental_mean']:.3f} ± {comparison['incremental_std']:.3f} "
          f"(Architecture: {inc_mode}, Avg stages: {avg_stages:.1f})")
    print(f"Improvement: {comparison['percent_improvement']:+.1f}% "
          f"(p={comparison['p_value']:.4f} {comparison['significance_level']})")

    print(f"\nMinority Class Performance (top 3 smallest):")
    for class_idx, analysis in sorted(minority_analysis.items(),
                                     key=lambda x: x[1]['sample_count']):
        print(f"  Class {class_idx} (n={analysis['sample_count']}): "
              f"Baseline F1={analysis['baseline_f1_mean']:.3f}, "
              f"Incremental F1={analysis['incremental_f1_mean']:.3f} "
              f"({analysis['improvement_percent']:+.1f}%)")

    return final_results

def run_all_experiments():
    """
    ALL THREE DATASETS
    """
    print("\nINCREMENTAL CLASS LEARNING EXPERIMENTAL EVALUATION")

    all_results = {}

    # 1. Yeast dataset (extreme imbalance)
    print("\n1. YEAST DATASET")
    X_yeast, y_yeast, _ = load_yeast()
    all_results['yeast'] = run_dataset_experiments('Yeast', X_yeast, y_yeast)

    # 2. Glass dataset (small dataset)
    print("\n2. GLASS DATASET")
    X_glass, y_glass, _ = load_glass()
    all_results['glass'] = run_dataset_experiments('Glass', X_glass, y_glass)

    # 3. Wine Red dataset (largest)
    print("\n3. WINE RED DATASET")
    X_wine, y_wine, _ = load_wine_red()
    all_results['wine_red'] = run_dataset_experiments('Wine Red', X_wine, y_wine)

    return all_results

def print_baseline_tuning_table(results):
    """
    Print baseline hyperparameter tuning results table for the report
    """
    print("BASELINE HYPERPARAMETER TUNING RESULTS")
    print("="*60)
    print("\nTable: Baseline Architecture Selection (Cross-Validation Macro-F1)")
    print("-"*60)
    print(f"{'Dataset':<10} {'25 neurons':<15} {'50 neurons':<15} {'100 neurons':<15} {'Selected'}")
    print("-"*60)

    for dataset_key in ['yeast', 'glass', 'wine_red']:
        if dataset_key not in results:
            continue
        res = results[dataset_key]

        first_run = res['individual_runs'][0]
        cv_results = first_run['baseline']['cv_results']

        scores_by_arch = {}
        for i, params in enumerate(cv_results['params']):
            neurons = params['hidden_layer_sizes'][0]
            scores_by_arch[neurons] = cv_results['mean_test_score'][i]

        selected = res['baseline_architecture']

        print(f"{res['dataset_name']:<10} "
              f"{scores_by_arch.get(25, 0):.3f}{' ':<11} "
              f"{scores_by_arch.get(50, 0):.3f}{' ':<11} "
              f"{scores_by_arch.get(100, 0):.3f}{' ':<11} "
              f"{selected}")

def print_report_tables(results):
    print("\nTABLES FOR REPORT")

    print_baseline_tuning_table(results)

    # TableMain Comparison
    print("\nTable 1: Overall Performance Comparison")
    print("-"*60)
    print(f"{'Dataset':<10} {'Method':<12} {'Macro-F1':<20} {'Macro-Recall':<15} "
          f"{'p-value':<10} {'Architecture':<15} {'Stages':<10}")
    print("-"*60)

    for dataset_key in ['yeast', 'glass', 'wine_red']:
        if dataset_key not in results:
            continue
        res = results[dataset_key]
        comp = res['statistical_comparison']

        #  macro-recall means
        baseline_recalls = []
        incremental_recalls = []
        for run in res['individual_runs']:
            baseline_recalls.append(run['baseline']['metrics']['macro_recall'])
            incremental_recalls.append(run['incremental']['metrics']['macro_recall'])

        baseline_recall_mean = np.mean(baseline_recalls)
        baseline_recall_std = np.std(baseline_recalls)
        incremental_recall_mean = np.mean(incremental_recalls)
        incremental_recall_std = np.std(incremental_recalls)

        # Baseline row
        print(f"{res['dataset_name']:<10} {'Baseline':<12} "
              f"{comp['baseline_mean']:.3f}±{comp['baseline_std']:.3f}      "
              f"{baseline_recall_mean:.3f}±{baseline_recall_std:.3f}    "
              f"{'-':<10} {res['baseline_architecture']:<15} {'-':<10}")

        # Incremental row
        print(f"{'':<10} {'Incremental':<12} "
              f"{comp['incremental_mean']:.3f}±{comp['incremental_std']:.3f}      "
              f"{incremental_recall_mean:.3f}±{incremental_recall_std:.3f}    "
              f"{comp['p_value']:.4f}{comp['significance_level']:<4} "
              f"{res['incremental_architecture']:<15} "
              f"{res['avg_total_stages']:.1f}")
        print()

    print("\nTable 2: Minority Class Performance (Rarest Classes)")
    print("-"*60)
    print(f"{'Dataset':<10} {'Class':<10} {'n':<5} {'Baseline F1':<15} "
          f"{'Incremental F1':<15} {'Improvement':<15}")
    print("-"*60)

    for dataset_key in ['yeast', 'glass', 'wine_red']:
        if dataset_key not in results:
            continue
        res = results[dataset_key]

        minority = min(res['minority_analysis'].items(), key=lambda x: x[1]['sample_count'])
        class_idx, analysis = minority #fixed

        print(f"{res['dataset_name']:<10} {'Class '+str(class_idx):<10} "
              f"{analysis['sample_count']:<5} "
              f"{analysis['baseline_f1_mean']:.3f}±{analysis['baseline_f1_std']:.3f}   "
              f"{analysis['incremental_f1_mean']:.3f}±{analysis['incremental_f1_std']:.3f}   "
              f"{analysis['improvement_percent']:+.1f}%")