

import json
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from experiments import run_all_experiments, print_report_tables


class NumpyEncoder(json.JSONEncoder):

    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        return json.JSONEncoder.default(self, obj)


def main():

    results = run_all_experiments()
    print_report_tables(results)
    results_file = 'experimental_results.json'

    # Removing individual run details for cleaner JSON (they're very large)
    save_results = {}
    for dataset_key, dataset_results in results.items():
        save_results[dataset_key] = {
            'dataset_name': dataset_results['dataset_name'],
            'dataset_shape': dataset_results['dataset_shape'],
            'num_classes': dataset_results['num_classes'],
            'statistical_comparison': dataset_results['statistical_comparison'],
            'minority_analysis': dataset_results['minority_analysis'],
            'baseline_architecture': dataset_results['baseline_architecture'],
            'incremental_architecture': dataset_results['incremental_architecture'],
            'avg_baseline_time': dataset_results['avg_baseline_time'],
            'avg_incremental_time': dataset_results['avg_incremental_time'],
            'avg_total_stages': dataset_results['avg_total_stages']
        }

    with open(results_file, 'w') as f:
        json.dump(save_results, f, indent=2, cls=NumpyEncoder)

    print(f"\nsaved")

if __name__ == "__main__":
    main()