"""
Does picking the best of many models on a small validation set fool us?

For each dataset and each random split:
  1. Train 100 random models.
  2. Score every model on a validation set (100, 300 or 1,000 rows).
  3. Pick the model with the best validation score.
  4. Score the picked model on a large test set, which tells us how good it really is.
  5. Record how much the validation score overstated the real score.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.datasets import fetch_openml, make_classification
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

DATASETS = {1590: "adult", 1461: "bank-marketing", 151: "electricity"}
TRAIN_ROWS = 2000
VALIDATION_POOL_ROWS = 1000
VALIDATION_SIZES = (100, 300, 1000)
HOW_MANY_MODELS_TO_TRY = (1, 5, 10, 25, 50, 100)
MODEL_TYPES = ("logistic", "random_forest", "extra_trees", "hist_gb")


def load_dataset(openml_id):
    data = fetch_openml(data_id=openml_id, as_frame=True)
    labels = LabelEncoder().fit_transform(data.target.astype(str))
    return data.data.reset_index(drop=True), labels, DATASETS[openml_id]


def make_fake_dataset():
    features, labels = make_classification(n_samples=8000, n_features=20, n_informative=6,
                                           flip_y=0.1, random_state=0)
    return pd.DataFrame(features).add_prefix("x"), labels, "synthetic"


def random_settings(rng):
    model_type = str(rng.choice(MODEL_TYPES))
    if model_type == "logistic":
        return {"family": model_type, "log_alpha": rng.uniform(-2, 3)}
    if model_type == "hist_gb":
        return {"family": model_type, "log_lr": rng.uniform(-2.5, -0.5), "leaves": rng.integers(4, 64),
                "log_l2": rng.uniform(-3, 1)}
    return {"family": model_type, "depth": rng.integers(2, 20), "min_leaf": rng.integers(1, 50),
            "max_features": rng.uniform(0.1, 1.0)}


def build_model(settings, seed):
    if settings["family"] == "logistic":
        model = LogisticRegression(alpha=10 ** settings["log_alpha"], max_iter=2000)
    elif settings["family"] == "hist_gb":
        model = HistGradientBoostingClassifier(learning_rate=10 ** settings["log_lr"],
                                               max_leaf_nodes=int(settings["leaves"]),
                                               l2_regularization=10 ** settings["log_l2"], random_state=seed)
    else:
        forest = RandomForestClassifier if settings["family"] == "random_forest" else ExtraTreesClassifier
        model = forest(n_estimators=100, max_depth=int(settings["depth"]),
                       min_samples_leaf=int(settings["min_leaf"]),
                       max_features=settings["max_features"], n_jobs=-1, random_state=seed)

    numbers = make_pipeline(SimpleImputer(), StandardScaler())
    categories = make_pipeline(SimpleImputer(strategy="most_frequent"),
                               OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False))
    prepare = ColumnTransformer([("numbers", numbers, make_column_selector(dtype_include="number")),
                                 ("categories", categories, make_column_selector(dtype_exclude="number"))])
    return make_pipeline(prepare, model)


def settings_as_numbers(all_settings):
    names = sorted({name for s in all_settings for name in s if name != "family"})
    model_type = np.array([[3.0 * (s["family"] == t) for t in MODEL_TYPES] for s in all_settings])
    values = np.array([[float(s.get(name, 0)) for name in names] for s in all_settings])
    values = (values - values.mean(0)) / (values.std(0) + 1e-9)
    return np.hstack([model_type, values])


def mix_with_neighbours(scores, distances, n_neighbours):
    """Half of each model's own score, half the average score of its closest models."""
    distances = distances.copy()
    np.fill_diagonal(distances, np.inf)
    closest = np.argsort(distances, axis=1)[:, :n_neighbours]
    return 0.5 * scores + 0.5 * scores[closest].mean(axis=1)


def run_one_split(features, labels, dataset_name, split_number, n_models):
    rng = np.random.default_rng(split_number)
    shuffled = rng.permutation(len(labels))
    train = shuffled[:TRAIN_ROWS]
    validation_pool = shuffled[TRAIN_ROWS:TRAIN_ROWS + VALIDATION_POOL_ROWS]
    test = shuffled[TRAIN_ROWS + VALIDATION_POOL_ROWS:]

    # Train every model once and keep its predictions.
    all_settings = [random_settings(rng) for _ in range(n_models)]
    pool_predictions, real_score = [], []
    for settings in all_settings:
        model = build_model(settings, split_number).fit(features.iloc[train], labels[train])
        pool_predictions.append(model.predict_proba(features.iloc[validation_pool])[:, 1])
        test_predictions = model.predict_proba(features.iloc[test])[:, 1]
        real_score.append(roc_auc_score(labels[test], test_predictions))
    pool_predictions, real_score = np.array(pool_predictions), np.array(real_score)
    settings_vectors = settings_as_numbers(all_settings)

    rows = []
    for validation_size in VALIDATION_SIZES:
        validation = rng.permutation(VALIDATION_POOL_ROWS)[:validation_size]
        validation_labels = labels[validation_pool][validation]
        validation_score = np.array([roc_auc_score(validation_labels, p[validation])
                                     for p in pool_predictions])

        for how_many in HOW_MANY_MODELS_TO_TRY:
            tried = np.arange(min(how_many, n_models))
            n_neighbours = max(2, round(np.sqrt(len(tried))))

            # Two ways to say two models are similar: their settings, or the order in which they rank rows.
            settings_distance = np.linalg.norm(settings_vectors[tried, None] - settings_vectors[None, tried], axis=2)
            ranks = pool_predictions[tried][:, validation].argsort(axis=1).argsort(axis=1)
            prediction_distance = 1 - np.nan_to_num(np.atleast_2d(np.corrcoef(ranks)))

            ways_to_pick = {
                "raw": validation_score[tried],
                "smooth_config": mix_with_neighbours(validation_score[tried], settings_distance, n_neighbours),
                "smooth_pred": mix_with_neighbours(validation_score[tried], prediction_distance, n_neighbours),
            }
            for rule, scores in ways_to_pick.items():
                picked = tried[np.argmax(scores)]
                rows.append({
                    "dataset": dataset_name,
                    "rep": split_number,
                    "n_val": validation_size,
                    "val_pos": int(validation_labels.sum()),
                    "K": len(tried),
                    "rule": rule,
                    "val_auc": validation_score[picked],
                    "test_auc": real_score[picked],
                    "optimism": validation_score[picked] - real_score[picked],
                    "regret": real_score[tried].max() - real_score[picked],
                })
    return rows


def plot_optimism(results, path):
    plain = results[results.rule == "raw"]
    names = plain.dataset.unique()
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4), squeeze=False)
    for ax, name in zip(axes[0], names):
        for validation_size, group in plain[plain.dataset == name].groupby("n_val"):
            mean = group.groupby("K").optimism.agg(["mean", "sem"])
            ax.errorbar(mean.index, mean["mean"], yerr=mean["sem"], marker="o", capsize=3,
                        label=f"{validation_size} validation rows")
        ax.axhline(0, color="grey", lw=0.8)
        ax.set(xscale="log", xlabel="models tried", ylabel="validation AUC minus test AUC", title=name)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-ids", type=int, nargs="+", default=list(DATASETS))
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--candidates", type=int, default=100)
    parser.add_argument("--smoke-test", action="store_true", help="quick check on fake data")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    if args.smoke_test:
        datasets, repeats, n_models = [make_fake_dataset()], 2, 20
    else:
        datasets, repeats, n_models = [load_dataset(i) for i in args.data_ids], args.repeats, args.candidates

    rows = []
    for features, labels, name in datasets:
        for split_number in range(repeats):
            print(f"{name} split {split_number + 1}/{repeats}", flush=True)
            rows += run_one_split(features, labels, name, split_number, n_models)

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(out / "results.csv", index=False)

    summary = results.groupby(["dataset", "n_val", "K", "rule"])[["optimism", "regret", "test_auc"]]
    summary = summary.agg(["mean", "sem"])
    summary.to_csv(out / "summary.csv")
    print(summary.round(4).to_string())

    side_by_side = results.pivot_table(index=["dataset", "n_val", "K", "rep"], columns="rule", values="test_auc")
    gain = pd.concat({rule: side_by_side[rule] - side_by_side["raw"] for rule in ("smooth_config", "smooth_pred")},
                     axis=1)
    gain = gain.groupby(["dataset", "n_val", "K"]).agg(["mean", "sem"])
    gain.to_csv(out / "paired_vs_raw.csv")
    print("\nTest AUC gained by mixing with neighbours, compared split by split")
    print(gain.round(4).to_string())

    print("\nAverage number of positive rows in the validation set")
    print(results.groupby(["dataset", "n_val"]).val_pos.mean().round(1).to_string())

    plot_optimism(results, out / "optimism.png")


if __name__ == "__main__":
    main()
