"""Part 4: Model Evaluation and Analaysis. 

The saved final random forest is LOADED, not retrained or replaced. The best
logistic-regression configuration and majority baseline are refitted on the
same development rows, using choices already recorded in Part 3. No model
settings, thresholds, feature choices, or saved winner are changed after
examining the test results.
"""

from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score,
                             confusion_matrix, roc_curve, precision_recall_curve,
                             brier_score_loss)
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

# Import functions without executing the training script's main().
from main import (find_dataset, load_survey, clean_by_codebook,
    unexpected_codes, build_model_pipeline, PREDICTORS, OUTPUT_FOLDER, LABELS)


def divide(numerator, denominator):
    """Return None for undefined rates rather than inventing a zero."""
    return float(numerator / denominator) if denominator else None


def predictions(model, X):
    """Get labels at the existing default threshold and class-1 model scores."""
    positive_column = list(model.classes_).index(1)
    return model.predict(X), model.predict_proba(X)[:, positive_column]


def metrics(y, predicted, probability, weights=None):
    """Calculate classification, ranking, and probability-error metrics.

    The positive class is current BMI-defined obesity (1). False positives
    are respondents with target 0 whom the model labels 1. A false negative
    is the reverse. Weights are used only for a separately labeled analysis.
    """
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1], sample_weight=weights).ravel()
    sensitivity = divide(tp, tp + fn)
    specificity = divide(tn, tn + fp)
    both_classes = len(np.unique(y)) == 2
    return {
        "n": int(len(y)), "positive_n": int(np.asarray(y).sum()),
        "accuracy": float(accuracy_score(y, predicted, sample_weight=weights)),
        "precision": float(precision_score(y, predicted, zero_division=0, sample_weight=weights)),
        "recall": sensitivity, "specificity": specificity,
        "false_positive_rate": divide(fp, fp + tn),
        "false_negative_rate": divide(fn, fn + tp),
        "f1": float(f1_score(y, predicted, zero_division=0, sample_weight=weights)),
        "balanced_accuracy": ((sensitivity + specificity) / 2 if both_classes else None),
        "roc_auc": float(roc_auc_score(y, probability, sample_weight=weights)) if both_classes else None,
        # Average precision summarizes the precision-recall relationship. It is
        # not trapezoidal PR area and is labeled by its correct name throughout.
        "average_precision": float(average_precision_score(y, probability, sample_weight=weights)) if both_classes else None,
        "brier_score": float(brier_score_loss(y, probability, sample_weight=weights)),
        "tn": float(tn), "fp": float(fp), "fn": float(fn), "tp": float(tp),
    }


def subgroup_rows(clean, y, predicted, probability):
    """Inspect predetermined groups; never use these test results to tune a model."""
    frame = clean.loc[y.index].copy()
    masks = []
    # Keep all age and income categories, including unknown responses.
    for column, dimension in [("_AGEG5YR", "Age"), ("_INCOMG1", "Income"),
                              ("EXERANY2", "Activity")]:
        for code, label in LABELS[column].items():
            masks.append((dimension, label, frame[column].eq(code)))
        masks.append((dimension, "Unknown", frame[column].isna()))
    for code, label in {1: "Below high school", 2: "High school",
                        3: "Some college/technical", 4: "College/technical graduate"}.items():
        masks.append(("Education", label, frame["_EDUCAG"].eq(code)))
    masks.append(("Education", "Unknown", frame["_EDUCAG"].isna()))

    strength = frame["STRFREQ_"]
    for label, mask in [
        ("0/week", strength.eq(0)), (">0 to <2/week", strength.gt(0) & strength.lt(2)),
        ("2 to 7/week", strength.between(2, 7)), (">7/week", strength.gt(7)),
        ("Unknown", strength.isna())]:
        masks.append(("Strength activity", label, mask))
    missing = frame[PREDICTORS].isna().any(axis=1)
    masks += [("Missing predictors", "All observed", ~missing),
              ("Missing predictors", "At least one unknown", missing)]

    # True BMI category is used ONLY to analyze errors, never as a predictor.
    for code, label in {1: "Underweight", 2: "Healthy weight", 3: "Overweight", 4: "Obesity"}.items():
        masks.append(("True BMI category", label, frame["_BMI5CAT"].eq(code)))

    rows = []
    for dimension, group, mask in masks:
        selected = mask.to_numpy()
        if not selected.any():
            continue
        score = metrics(y.loc[mask], predicted[selected], probability[selected])
        score.update({"dimension": dimension, "group": group,
                      "predicted_positive_rate": float(predicted[selected].mean()),
                      "observed_positive_rate": float(y.loc[mask].mean())})
        # For all-negative groups, positive-class F1 is not a useful statistic.
        if score["positive_n"] == 0:
            score["f1"] = None
        rows.append(score)
    return rows


def calibration_table(y, probability):
    """Compare predicted scores with observed frequencies in quantile bins."""
    frame = pd.DataFrame({"target": np.asarray(y), "probability": probability})
    frame["bin"] = pd.qcut(frame["probability"], q=10, duplicates="drop")
    table = frame.groupby("bin", observed=True).agg(
        n=("target", "size"), mean_probability=("probability", "mean"),
        observed_obesity_rate=("target", "mean"))
    return table.reset_index(drop=True).to_dict(orient="records")


def save_figure(fig, folder, name, note):
    """Save a legible PNG that can be opened in VS Code or used in slides."""
    fig.text(.08, .025, note, fontsize=9, color="#536071")
    fig.tight_layout(rect=(0, .08, 1, 1))
    fig.savefig(folder / name, dpi=170, facecolor="white")
    plt.close(fig)


def figures(folder, test_metrics, train_metrics, y_test, cached, groups, diagnostics, calibration):
    """Create six evaluation figures using the already computed predictions."""
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold"})
    names = list(test_metrics)
    colors = {"Majority baseline": "#667085", "Logistic regression": "#28688A",
              "Selected random forest": "#D6913C"}
    note = "Reserved test sample: 77,006 respondents • Unweighted • Fixed configurations and threshold"

    fig, ax = plt.subplots(figsize=(10, 5.5))
    measures = ["precision", "recall", "f1", "balanced_accuracy"]
    x = np.arange(len(measures))
    for i, name in enumerate(names):
        values = [test_metrics[name][key] for key in measures]
        bars = ax.bar(x + (i - 1) * .24, values, .24, label=name, color=colors[name])
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in values], padding=3, fontsize=8)
    ax.set(xticks=x, xticklabels=["Precision", "Recall", "F1", "Balanced accuracy"],
           ylabel="Score", ylim=(0, 1), title="Held-out test performance across models")
    ax.legend(loc="upper left")
    save_figure(fig, folder, "08_test_comparison.png", note)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    for ax, name in zip(axes, names):
        m = test_metrics[name]
        counts = np.array([[m['tn'], m['fp']], [m['fn'], m['tp']]])
        normalized = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
        for row in range(2):
            for col in range(2):
                ax.text(col, row, f"{int(counts[row, col]):,}\n{normalized[row, col]*100:.1f}% of row",
                        ha="center", va="center", fontsize=10,
                        color="white" if normalized[row, col] > .6 else "#182230")
        ax.set(title=name, xticks=[0, 1], yticks=[0, 1],
               xticklabels=["No obesity", "Obesity"], yticklabels=["No obesity", "Obesity"],
               xlabel="Predicted category", ylabel="Actual BMI-defined category")
    save_figure(fig, folder, "09_confusion_matrices.png", note + "\nCell colors show within-row proportions; text shows sample counts")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for name in names[1:]:
        predicted, probability = cached[name]
        fpr, tpr, _ = roc_curve(y_test, probability)
        precision, recall, _ = precision_recall_curve(y_test, probability)
        axes[0].plot(fpr, tpr, color=colors[name], label=f"{name}: AUC={test_metrics[name]['roc_auc']:.3f}")
        axes[1].plot(recall, precision, color=colors[name], label=f"{name}: AP={test_metrics[name]['average_precision']:.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="#667085", label="No ranking signal: AUC=0.5")
    axes[1].axhline(y_test.mean(), linestyle="--", color="#667085", label=f"Positive-class share: {y_test.mean():.3f}")
    axes[0].set(xlabel="False-positive rate", ylabel="True-positive rate / recall", title="ROC curves")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves")
    for ax in axes:
        ax.set(xlim=(0, 1), ylim=(0, 1)); ax.legend(fontsize=8, loc="lower right" if ax is axes[0] else "upper right")
    save_figure(fig, folder, "10_ranking_curves.png", note + "\nAverage precision (AP) summarizes the precision-recall relationship")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    real_models = names[1:]
    for i, name in enumerate(real_models):
        axes[0].bar(i-.18, train_metrics[name]["f1"], .36, color="#28688A", label="Training" if i == 0 else None)
        axes[0].bar(i+.18, test_metrics[name]["f1"], .36, color="#D6913C", label="Test" if i == 0 else None)
    axes[0].set(xticks=[0, 1], xticklabels=["Logistic regression", "Selected forest"],
                ylabel="F1 for class 1", ylim=(0, 1), title="Final-model training versus test")
    axes[0].legend()
    for i, (name, values) in enumerate(diagnostics.items()):
        axes[1].bar(i-.18, values["fitting"]["f1"], .36, color="#28688A", label="Candidate fitting" if i == 0 else None)
        axes[1].bar(i+.18, values["validation"]["f1"], .36, color="#D6913C", label="Validation" if i == 0 else None)
    axes[1].set(xticks=[0, 1], xticklabels=["Original unrestricted forest", "Selected forest settings"],
                ylabel="F1 for class 1", ylim=(0, 1), title="Overfitting diagnostic from development data")
    axes[1].legend()
    save_figure(fig, folder, "11_generalization_gaps.png",
        "Left: 308,022 training vs 77,006 test rows • Right: 246,417 candidate-fitting vs 61,605 validation rows\n"
        "Diagnostic settings were fixed in Part 3; no further tuning is performed")

    # Predetermined age and income groups reveal different error patterns.
    fig, axes = plt.subplots(1, 2, figsize=(13, 8))
    for ax, dimension in zip(axes, ["Age", "Income"]):
        subset = [r for r in groups if r["dimension"] == dimension]
        y = np.arange(len(subset))
        ax.barh(y-.17, [r["recall"] for r in subset], .34, color="#28688A", label="Recall among class 1")
        ax.barh(y+.17, [r["false_positive_rate"] for r in subset], .34, color="#D6913C", label="False-positive rate among class 0")
        ax.set(yticks=y, yticklabels=[f"{r['group']} (n={r['n']:,})" for r in subset],
               xlim=(0, 1), xlabel="Rate", title=dimension + " group errors — selected forest")
        ax.invert_yaxis(); ax.legend(loc="lower right", fontsize=8)
    save_figure(fig, folder, "12_subgroup_errors.png",
        note + "\nDescriptive, unadjusted subgroup comparisons; n is total group size, not the positive/negative denominator")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for name in names[1:]:
        table = calibration[name]
        axes[0].plot([r["mean_probability"] for r in table], [r["observed_obesity_rate"] for r in table],
                     marker="o", color=colors[name], label=name)
    axes[0].plot([0, 1], [0, 1], "--", color="#667085", label="Perfect calibration")
    axes[0].set(xlabel="Mean predicted probability", ylabel="Observed fraction with target 1",
                xlim=(0, 1), ylim=(0, 1), title="Do the probabilities match observed frequencies?")
    axes[0].legend(fontsize=8)
    axes[1].hist(cached["Selected random forest"][1], bins=20, color="#D6913C", edgecolor="white")
    axes[1].axvline(.5, color="#182230", linestyle="--", label="Fixed decision threshold: 0.5")
    axes[1].set(xlabel="Selected-forest predicted probability", ylabel="Test respondents", title="Distribution of model scores")
    axes[1].legend(fontsize=8)
    save_figure(fig, folder, "13_probability_calibration.png", note + "\nCalibration curves use quantile bins; no recalibration is fitted on these test rows")


def clean_json(value):
    """Use standard JSON nulls for undefined subgroup statistics."""
    if isinstance(value, dict): return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, list): return [clean_json(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value): return None
    if isinstance(value, np.integer): return int(value)
    return value


def update_overview(output_folder, result):
    """Record that evaluation is now complete without rewriting Part 3 history."""
    path = output_folder / "Results.json"
    if path.is_file():
        overview = json.loads(path.read_text())
        overview["test_set_evaluated"] = True
        overview["part4"] = {
            "test_rows": result["test_rows"],
            "results_file": "part4_evaluation/Evaluation_Results.json",
            "unweighted_test_metrics": result["unweighted_test_metrics"],
            "saved_final_model_changed": False,
        }
        path.write_text(json.dumps(overview, indent=2), encoding="utf-8")
    text_path = output_folder / "Results.txt"
    if text_path.is_file():
        text = text_path.read_text(encoding="utf-8").split("\n\nPART 4 EVALUATION COMPLETED")[0]
        text += ("\n\nPART 4 EVALUATION COMPLETED\nThe earlier Part 3 statements describe the "
                 "pre-evaluation stage. Frozen models have now been evaluated on the reserved test rows. "
                 "See part4_evaluation/Evaluation_Tables.txt and Evaluation_Results.json. "
                 "The saved final model was not changed.\n")
        text_path.write_text(text, encoding="utf-8")


def evaluate_part4(raw, clean, output_folder):
    """Evaluate fixed Part 3 choices and preserve the existing saved final model."""
    folder = output_folder / "part4_evaluation"
    folder.mkdir(exist_ok=True)
    model_folder = output_folder / "part3_models"
    model_path = model_folder / "final_obesity_model.joblib"
    before_hash = hashlib.file_digest(model_path.open("rb"), "sha256").hexdigest()
    artifact = joblib.load(model_path)
    metadata = artifact["metadata"]
    if metadata["sklearn_version"] != sklearn.__version__:
        raise ValueError("Use the saved model's recorded scikit-learn version or retrain Part 3 before evaluation.")
    experiments = json.loads((model_folder / "Parameter_Experiments.json").read_text())
    # Freeze these choices from VALIDATION scores before inspecting any test score.
    best_lr = max([r for r in experiments if r["family"] == "Logistic regression"],
                  key=lambda r: (r["validation_f1"], r["validation_average_precision"]))
    forest_configuration = metadata["selected_configuration"]

    target = clean["_BMI5CAT"].map({1: 0, 2: 0, 3: 0, 4: 1})
    labeled = target.notna()
    X, y = clean.loc[labeled, PREDICTORS], target.loc[labeled].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.20, stratify=y, random_state=42)
    X_fit, X_validation, y_fit, y_validation = train_test_split(
        X_train, y_train, test_size=.20, stratify=y_train, random_state=42)
    if (len(y_train), len(y_test)) != (metadata["development_rows"], metadata["reserved_test_rows"]):
        raise ValueError("The dataset does not reproduce the saved model's split sizes.")
    assert X_train.index.intersection(X_test.index).empty
    print(f"\nPART 4 — fixed test sample: {len(y_test):,} respondents", flush=True)
    print("Part 3 winner and default decision thresholds remain fixed.")

    models = {
        "Majority baseline": build_model_pipeline("Baseline", {}, 100),
        "Logistic regression": build_model_pipeline(best_lr["family"], best_lr["parameters"], best_lr["percentile"]),
        "Selected random forest": artifact["pipeline"],
    }
    for name in ["Majority baseline", "Logistic regression"]:
        print(f"Refitting fixed {name} on the development rows...", flush=True)
        with threadpool_limits(limits=2): models[name].fit(X_train, y_train)

    test_scores, train_scores, weighted_scores, cached, reports, calibration = {}, {}, {}, {}, {}, {}
    weights = raw.loc[y_test.index, "_LLCPWT"]
    valid_weight = weights.notna() & weights.gt(0)
    for name, model in models.items():
        print(f"Evaluating {name}...", flush=True)
        predicted, probability = predictions(model, X_test)
        cached[name] = (predicted, probability)
        test_scores[name] = metrics(y_test, predicted, probability)
        train_predicted, train_probability = predictions(model, X_train)
        train_scores[name] = metrics(y_train, train_predicted, train_probability)
        mask = valid_weight.to_numpy()
        weighted_scores[name] = metrics(y_test.loc[valid_weight], predicted[mask], probability[mask],
                                       weights=weights.loc[valid_weight])
        if name != "Majority baseline": calibration[name] = calibration_table(y_test, probability)

    # Compare candidate fitting/validation gaps for two FOREST settings chosen
    # before this stage. This is a diagnostic, not a new search or model choice.
    original = next(r for r in experiments if r["family"] == "Random forest"
                    and r["parameters"]["max_depth"] is None)
    diagnostic_settings = {"Original unrestricted forest": original,
                           "Selected forest settings": forest_configuration}
    diagnostics = {}
    for name, configuration in diagnostic_settings.items():
        print(f"Development-only overfitting diagnostic: {name}...", flush=True)
        model = build_model_pipeline(configuration["family"], configuration["parameters"], configuration["percentile"])
        with threadpool_limits(limits=2): model.fit(X_fit, y_fit)
        fit_predictions, fit_probabilities = predictions(model, X_fit)
        val_predictions, val_probabilities = predictions(model, X_validation)
        diagnostics[name] = {"fitting": metrics(y_fit, fit_predictions, fit_probabilities),
                             "validation": metrics(y_validation, val_predictions, val_probabilities)}
        # This also checks that the Part 3 reference scores can be reproduced.
        np.testing.assert_allclose(diagnostics[name]["validation"]["f1"],
            configuration.get("validation_f1", metadata["validation_score_before_refit"]), atol=1e-10)
        del model

    selected_predictions, selected_probabilities = cached["Selected random forest"]
    groups = subgroup_rows(clean, y_test, selected_predictions, selected_probabilities)
    figures(folder, test_scores, train_scores, y_test, cached, groups, diagnostics, calibration)
    after_hash = hashlib.file_digest(model_path.open("rb"), "sha256").hexdigest()
    assert before_hash == after_hash, "The final Part 3 model must remain unchanged."
    fingerprint = hashlib.sha256(pd.util.hash_pandas_object(
        clean.loc[y_test.index], index=True).to_numpy().tobytes()).hexdigest()
    result = clean_json({
        "test_rows": len(y_test), "training_rows": len(y_train),
        "positive_test_rows": int(y_test.sum()), "test_positive_fraction": float(y_test.mean()),
        "selection_protocol": "Part 3 validation-selected configurations and default thresholds fixed before testing; no reselection.",
        "frozen_logistic_configuration": best_lr,
        "frozen_forest_configuration": forest_configuration,
        "saved_final_model_sha256": before_hash,
        "test_rows_fingerprint": fingerprint,
        "unweighted_test_metrics": test_scores, "unweighted_training_metrics": train_scores,
        "survey_weighted_test_point_metrics": weighted_scores,
        "weighted_test_rows": int(valid_weight.sum()),
        "overfitting_diagnostics_development_only": diagnostics,
        "selected_forest_subgroups": groups, "calibration_quantile_bins": calibration,
        "constant_training_prevalence_brier_reference": float(brier_score_loss(y_test, np.repeat(y_train.mean(), len(y_test)))),
        "test_set_evaluated": True, "saved_final_model_changed": False,
    })
    (folder / "Evaluation_Results.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")

    # Save readable tables as well as JSON, so a terminal or text editor suffices.
    display_columns = ["accuracy", "precision", "recall", "specificity", "f1", "balanced_accuracy", "roc_auc", "average_precision"]
    text = ["PART 4 — MODEL EVALUATION", "All primary scores below use the same 77,006 held-out respondents.",
            "Frozen configurations; no test-based tuning, threshold changes, or winner replacement.",
            "\nUNWEIGHTED TEST RESULTS", pd.DataFrame(test_scores).T[display_columns].round(5).to_string(),
            "\nUNWEIGHTED TRAINING RESULTS", pd.DataFrame(train_scores).T[display_columns].round(5).to_string(),
            "\nCONFUSION COUNTS (tn, fp, fn, tp)",
            json.dumps({n:{k:int(v[k]) for k in ['tn','fp','fn','tp']} for n,v in test_scores.items()}, indent=2),
            "\nSURVEY-WEIGHTED TEST POINT METRICS (no survey-design-based confidence intervals)",
            pd.DataFrame(weighted_scores).T[display_columns].round(5).to_string(),
            "\nSELECTED-FOREST SUBGROUPS (unweighted; rates are not adjusted for other factors)",
            pd.DataFrame(groups)[["dimension", "group", "n", "positive_n", "accuracy", "precision", "recall", "false_positive_rate", "f1"]].round(4).to_string(index=False),
            "\nDEVELOPMENT-ONLY OVERFITTING DIAGNOSTICS", json.dumps(diagnostics, indent=2),
            "Saved Part 3 artifact was not modified."]
    (folder / "Evaluation_Tables.txt").write_text("\n\n".join(text), encoding="utf-8")
    update_overview(output_folder, result)
    print(pd.DataFrame(test_scores).T[display_columns].round(4).to_string())
    print(f"\nPart 4 outputs saved in: {folder}", flush=True)
    return result


def main():
    path = find_dataset()
    print(f"Loading dataset to reproduce the reserved split: {path}", flush=True)
    all_raw, _ = load_survey(path)
    scope = all_raw["_STATE"].between(1, 56)
    raw = all_raw.loc[scope].copy()
    clean = clean_by_codebook(raw)
    invalid = unexpected_codes(raw)
    if any(invalid.values()): raise ValueError(f"Review unexpected response codes: {invalid}")
    evaluate_part4(raw, clean, OUTPUT_FOLDER)


if __name__ == "__main__":
    main()
