"""Plot results from the specified joint-search run; do not load models."""
from pathlib import Path
from .engine import load_json


def make_report(run_dir):
    import pandas as pd
    import matplotlib.pyplot as plt
    from .training_report import plot_method_comparison, plot_search_curves
    directory = Path(run_dir).expanduser().resolve()
    manifest = load_json(directory / "run_manifest.json")
    selection = load_json(directory / "search/selection_frozen_before_test.json")
    records = load_json(directory / "search/search_records.json")
    metrics = pd.read_csv(directory / "metrics.csv")
    expected = {(method, phase) for method in ("Baseline", "Prompting", "LoRA")
                for phase in ("train", "validation", "test")}
    if len(metrics) != 9 or set(zip(metrics.method, metrics.phase)) != expected:
        raise ValueError("Complete metrics are required for all three methods and splits")
    for row in metrics.to_dict("records"):
        if row["n"] != manifest["active_counts"][row["phase"]]:
            raise ValueError("Metric sample counts differ from the run manifest")
    from .hpo import select_best
    if selection != select_best(records, expected_seeds=tuple(selection["winner"]["seeds"])):
        raise ValueError("Search records differ from the frozen selection")
    for fig in (plot_method_comparison(metrics, directory / "figures/method_comparison.png"),
                plot_search_curves(records, directory / "figures/search_curves.png")):
        plt.close(fig)
    print(metrics[["method", "phase", "n", "EM (%)", "F1 (%)"]].round(3).to_string(index=False), flush=True)
    print("Results: ", directory, flush=True)
    return metrics
