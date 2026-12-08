# Erick A. Pagan Rivera
# V00734979

from contextlib import contextmanager
from pathlib import Path
import platform
import time
import joblib
import sklearn
import json
import sys
import zipfile

import numpy as np
import pandas as pd
import matplotlib

# Save figures without requiring a notebook or opening blocking plot windows.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import sparse
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             average_precision_score, roc_auc_score)
from threadpoolctl import threadpool_limits
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted


# Settings and the variables used in this project.
SCRIPT_FOLDER = Path(__file__).resolve().parent
DATA_FILENAME = "LLCP2023.XPT"  # Optional: replace with your exact filename.
OUTPUT_FOLDER = SCRIPT_FOLDER / "brfss_outputs"
SELECTED = ["EXERANY2", "STRFREQ_", "_AGEG5YR", "_EDUCAG", "_INCOMG1", "_BMI5CAT"]
PREDICTORS = SELECTED[:-1]  # The final selected column is the target, not an input.
SUPPORT = ["_STATE", "SEQNO", "STRENGTH", "_LLCPWT", "_STSTR", "_PSU"]

# Each variable has its own special codes. Never replace 9 in every column:
# age group 9 is a genuine age category, while income group 9 means unknown.
SPECIAL_CODES = {
    "EXERANY2": [7, 9],
    "STRFREQ_": [99000],
    "_AGEG5YR": [14],
    "_EDUCAG": [9],
    "_INCOMG1": [9],
    "_BMI5CAT": [],
}
VALID_CODES = {
    "EXERANY2": [1, 2],
    "_AGEG5YR": list(range(1, 14)),
    "_EDUCAG": list(range(1, 5)),
    "_INCOMG1": list(range(1, 8)),
    "_BMI5CAT": [1, 2, 3, 4],
}
LABELS = {
    "EXERANY2": {1: "Reported activity", 2: "No reported activity"},
    "_AGEG5YR": dict(enumerate(
        ["18–24", "25–29", "30–34", "35–39", "40–44", "45–49", "50–54",
         "55–59", "60–64", "65–69", "70–74", "75–79", "80+"], start=1)),
    "_INCOMG1": {
        1: "<$15,000", 2: "$15,000–24,999", 3: "$25,000–34,999",
        4: "$35,000–49,999", 5: "$50,000–99,999",
        6: "$100,000–199,999", 7: "$200,000+",
    },
}
NAMES = {
    "EXERANY2": "Physical activity", "STRFREQ_": "Strength frequency",
    "_AGEG5YR": "Age group", "_EDUCAG": "Education",
    "_INCOMG1": "Income", "_BMI5CAT": "BMI category",
}
SOURCE_URL = "https://www.cdc.gov/brfss/annual_data/2023/files/LLCP2023XPT.zip"


def find_dataset():
    """Find a dataset beside the script; do not depend on the terminal folder."""
    requested = Path(sys.argv[1] if len(sys.argv) > 1 else DATA_FILENAME).expanduser()
    if not requested.is_absolute():
        requested = SCRIPT_FOLDER / requested
    if requested.is_file():
        return requested
    if len(sys.argv) > 1:
        raise FileNotFoundError(f"Dataset not found: {requested}")

    # Some downloads have lowercase extensions or a trailing space in the name.
    choices = [p for p in SCRIPT_FOLDER.iterdir()
               if p.is_file() and p.name.strip().lower().endswith(".xpt")]
    if len(choices) == 1:
        return choices[0]
    if len(choices) > 1:
        raise ValueError("Multiple XPT files found. Set DATA_FILENAME to the one you want.")
    archive = SCRIPT_FOLDER / "LLCP2023XPT.zip"
    if archive.is_file():
        return archive
    raise FileNotFoundError("Put your .XPT beside this script, or set DATA_FILENAME.")


@contextmanager
def open_xpt(path):
    """Allow the same loader to read either an extracted XPT or the CDC ZIP."""
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            members = [n for n in archive.namelist() if n.strip().lower().endswith(".xpt")]
            if len(members) != 1:
                raise ValueError("Expected exactly one XPT file in the ZIP.")
            with archive.open(members[0]) as stream:
                yield stream
    else:
        with path.open("rb") as stream:
            yield stream


def load_survey(path):
    """Read manageable chunks and retain only project/supporting columns."""
    parts, hashes, n = [], [], 0
    with open_xpt(path) as stream:
        for chunk in pd.read_sas(stream, format="xport", encoding="latin-1", chunksize=20000):
            absent = set(SELECTED + SUPPORT) - set(chunk.columns)
            if absent:
                raise ValueError(f"Required columns are absent: {sorted(absent)}")
            # Hash every ORIGINAL column to screen for exact duplicate records.
            hashes.append(pd.util.hash_pandas_object(chunk, index=False))
            parts.append(chunk[SELECTED + SUPPORT].copy())
            n += len(chunk)
            if n % 100000 == 0:
                print(f"Loaded {n:,} records...", flush=True)
    return pd.concat(parts, ignore_index=True), pd.concat(hashes, ignore_index=True)


# Examine quality before using the variables for analysis.
def clean_by_codebook(raw):
    """Make a separate analysis copy; leave the original response codes intact."""
    clean = raw[SELECTED].copy()
    for column, codes in SPECIAL_CODES.items():
        clean[column] = clean[column].mask(clean[column].isin(codes))

    # XPT zero values can decode as extremely small positive floating-point values.
    # Check against the original 'never' response before normalizing them to zero.
    near_zero = clean["STRFREQ_"].between(0, 1e-10)
    if (near_zero & ~raw["STRENGTH"].eq(888)).any():
        raise ValueError("Unexpected near-zero activity value: inspect raw STRENGTH.")
    clean.loc[near_zero, "STRFREQ_"] = 0

    # The codebook stores three implied decimal places: 3000 means 3/week.
    clean["STRFREQ_"] = clean["STRFREQ_"] / 1000
    return clean


def missing_table(raw, clean):
    """Count both ordinary blanks and coded nonresponses, using all rows as denominator."""
    rows = []
    for column in SELECTED:
        rows.append({
            "Variable": column,
            "Blank n": int(raw[column].isna().sum()),
            "Blank %": round(raw[column].isna().mean() * 100, 4),
            "Special-code n": int(raw[column].isin(SPECIAL_CODES[column]).sum()),
            "Total missing n": int(clean[column].isna().sum()),
            "Missing %": round(clean[column].isna().mean() * 100, 2),
        })
    return pd.DataFrame(rows).set_index("Variable")


def duplicate_table(raw, hashes, path):
    """Distinguish repeated respondent identifiers from people with matching answers."""
    keys = ["_STATE", "SEQNO"]  # All records are from the same survey year.
    complete = raw[keys].notna().all(axis=1)
    complete &= raw["SEQNO"].fillna("").astype(str).str.strip().ne("")
    candidates = hashes.duplicated(keep=False)
    exact_duplicates = 0
    if candidates.any():
        # A positive hash match is only a candidate: verify the original full rows.
        matches, offset = [], 0
        with open_xpt(path) as stream:
            for chunk in pd.read_sas(stream, format="xport", encoding="latin-1", chunksize=20000):
                mask = candidates.iloc[offset:offset + len(chunk)].to_numpy()
                if mask.any():
                    matches.append(chunk.loc[mask])
                offset += len(chunk)
        exact_duplicates = int(pd.concat(matches).duplicated().sum())
    return {
        "Missing respondent keys": int((~complete).sum()),
        "Extra repeated respondent keys": int(raw.loc[complete].duplicated(keys).sum()),
        "Extra exact full-row duplicates": exact_duplicates,
        "Extra rows matching selected answers only": int(raw.duplicated(SELECTED).sum()),
    }


def unexpected_codes(raw):
    """Check allowed categories and the documented numeric range for strength frequency."""
    result = {}
    for column, allowed in VALID_CODES.items():
        invalid = raw[column].notna() & ~raw[column].isin(allowed + SPECIAL_CODES[column])
        result[column] = int(invalid.sum())
    result["STRFREQ_"] = int((raw["STRFREQ_"].notna()
        & ~raw["STRFREQ_"].between(0, 98999)
        & ~raw["STRFREQ_"].eq(99000)).sum())
    return result


# Statistics and figures explain the data before modeling.
def group_rates(raw, clean, target, column):
    """Report sample rates and survey-weighted descriptive rates for one feature.

    Each group excludes missing target/feature values. Weighted rates also
    require a positive survey weight. These are crude (not age-adjusted) rates;
    no confidence intervals or causal effects are estimated here.
    """
    rows = []
    for code, label in LABELS[column].items():
        mask = clean[column].eq(code) & target.notna()
        weighted_mask = mask & raw["_LLCPWT"].notna() & raw["_LLCPWT"].gt(0)
        weights = raw.loc[weighted_mask, "_LLCPWT"]
        weighted_rate = (np.average(target.loc[weighted_mask], weights=weights) * 100
                         if len(weights) else np.nan)
        rows.append({
            "Group": label,
            "Labeled sample n": int(mask.sum()),
            "Sample obesity %": float(target.loc[mask].mean() * 100),
            "Weighted obesity %": float(weighted_rate),
            "Weighted analysis sample n": int(weighted_mask.sum()),
        })
    return pd.DataFrame(rows).set_index("Group")


def finish_figure(fig, filename, footer):
    """Save a readable, presentation-sized PNG and release its memory."""
    fig.text(.09, .025, footer, fontsize=9, color="#536071")
    fig.tight_layout(rect=(0, .08, 1, 1))
    fig.savefig(OUTPUT_FOLDER / filename, dpi=180, facecolor="white")
    plt.close(fig)


def create_figures(quality, counts, strength, rates):
    """Create six charts; all bar-chart axes start at zero."""
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold"})
    sample_note = "2023 BRFSS • 48 participating states + D.C. • Unweighted sample"

    # 1. Missingness makes the largest data-quality issue easy to identify.
    fig, ax = plt.subplots(figsize=(10, 5.5))
    names = [NAMES[x] for x in quality.index]
    bars = ax.barh(names, quality["Missing %"], color="#28688A")
    ax.invert_yaxis()
    ax.set(xlabel="Missing or unknown responses (%)", xlim=(0, 25),
           title="Income has the most missing responses")
    ax.bar_label(bars, labels=[f"{x:.2f}%" for x in quality["Missing %"]], padding=4)
    finish_figure(fig, "01_missing_values.png", sample_note + " • Blanks and special codes included")

    # 2. The two target classes are not equally common in this sample.
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.bar(["No BMI-defined obesity", "BMI-defined obesity"], counts.to_numpy(),
                  color=["#28688A", "#D6913C"], width=.55)
    ax.set(ylabel="Respondents with known BMI category", ylim=(0, counts.max() * 1.2),
           title="About one-third of labeled respondents are in the obesity category")
    ax.bar_label(bars, labels=[f"{n:,}\n({n / counts.sum() * 100:.2f}%)" for n in counts], padding=5)
    finish_figure(fig, "02_target_balance.png", sample_note + " • Missing BMI excluded")

    # 3. A histogram shows the common strength frequencies without hiding the tail.
    # The main panel zooms to 0–14; the inset includes ALL valid values through 97.
    valid = strength.dropna()
    fig, ax = plt.subplots(figsize=(10, 5.7))
    ax.hist(valid, bins=np.arange(-.5, 15.5, 1), color="#28688A", edgecolor="white")
    ax.set(xlabel="Strength activity (times per week)", ylabel="Respondents",
           title="Strength activity is concentrated at low frequencies", xlim=(-.5, 14.5))
    inset = ax.inset_axes([.58, .47, .38, .43])
    inset.hist(valid, bins=np.arange(-.5, 100.5, 1), color="#28688A")
    inset.set_yscale("log")
    inset.set(title="Full distribution (log count)", xlabel="Times/week", xlim=(-.5, 100))
    inset.tick_params(labelsize=8)
    inset.title.set_fontsize(9)
    high = valid.gt(14).sum()
    finish_figure(fig, "03_strength_distribution.png",
                  sample_note + f" • Main panel: 0–14/week; inset: all values • {high:,} above 14/week")

    # 4–6. Compare weighted rates rather than raw group counts: group sizes differ.
    settings = [
        ("EXERANY2", "04_activity_and_obesity.png", "Obesity rates differ by reported physical activity", False),
        ("_AGEG5YR", "05_age_and_obesity.png", "Obesity rates vary across age groups", True),
        ("_INCOMG1", "06_income_and_obesity.png", "Obesity rates vary across reported income groups", True),
    ]
    for column, filename, title, horizontal in settings:
        table = rates[column]
        fig, ax = plt.subplots(figsize=(10, 6.5 if column == "_AGEG5YR" else 5.5))
        values = table["Weighted obesity %"]
        if horizontal:
            bars = ax.barh(table.index, values, color="#28688A")
            ax.invert_yaxis()
            ax.set(xlabel="Survey-weighted obesity rate (%)", xlim=(0, 50), title=title)
        else:
            bars = ax.bar(table.index, values, color=["#28688A", "#D6913C"], width=.5)
            ax.set(ylabel="Survey-weighted obesity rate (%)", ylim=(0, 50), title=title)
        ax.bar_label(bars, labels=[f"{v:.1f}%" for v in values], padding=4)
        finish_figure(fig, filename,
            "2023 BRFSS • Participating states + D.C. • Known BMI/group and positive weight required\n"
            "Crude weighted estimates; no confidence intervals • Association does not establish causation")


# Complete model development, validation experiments, and saving.
def build_model_pipeline(family, parameters, percentile=100):
    """Keep every learned preprocessing/selection step with the classifier.

    Each candidate gets a NEW pipeline, so it cannot reuse preprocessing
    fitted on validation or test rows. The saved pipeline contains all of
    these fitted steps and accepts the five cleaned project predictors.
    """
    categorical = ["EXERANY2", "_AGEG5YR", "_EDUCAG", "_INCOMG1"]
    category_steps = Pipeline([
        ("unknown_category", SimpleImputer(strategy="constant", fill_value=0)),
        ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    strength_steps = Pipeline([
        ("median_and_flag", SimpleImputer(strategy="median", add_indicator=True)),
        ("standardize", StandardScaler()),
    ])
    preprocessing = ColumnTransformer([
        ("categories", category_steps, categorical),
        ("strength", strength_steps, ["STRFREQ_"]),
    ], sparse_threshold=0)

    # Dense output is practical here: there are only about 32 encoded columns.
    # It also avoids slow sparse-tree splitting in the random forest.
    if family == "Logistic regression":
        classifier = LogisticRegression(max_iter=1000, **parameters)
    elif family == "Random forest":
        classifier = RandomForestClassifier(random_state=42, n_jobs=2, **parameters)
    else:
        classifier = DummyClassifier(strategy="most_frequent")

    # This supervised filter ranks encoded columns by their univariate
    # association with the target, using fitting rows only. It does NOT measure
    # causation or prove that excluded columns are unimportant in interactions.
    # 100% retains all columns; 75% lets validation test a smaller input set.
    return Pipeline([
        ("preprocess", preprocessing),
        ("select", SelectPercentile(score_func=f_classif, percentile=percentile)),
        ("classifier", classifier),
    ])


def experiment_configurations():
    """Specify a small, reproducible search before examining validation scores."""
    configurations = [{"name": "Majority baseline", "family": "Baseline",
                       "parameters": {}, "percentile": 100}]
    # The original logistic-regression settings are included as a reference.
    # C controls regularization: smaller C means stronger regularization.
    # class_weight='balanced' gives the less common class greater training weight.
    for c in [1.0, 0.1, 10.0]:
        for class_weight in [None, "balanced"]:
            for percentile in [100, 75]:
                weight_label = "ordinary" if class_weight is None else "balanced"
                configurations.append({
                    "name": f"LR C={c:g}, {weight_label}, keep={percentile}%",
                    "family": "Logistic regression",
                    "parameters": {"C": c, "class_weight": class_weight},
                    "percentile": percentile,
                })

    # Include the initial forest and test restrictions that may reduce
    # overfitting: tree depth and the minimum number of rows in each leaf.
    forest_options = [
        (None, 1, None, 100),
        (8, 20, None, 100),
        (14, 20, None, 100),
        (14, 100, None, 100),
        (14, 20, "balanced", 100),
        (14, 20, "balanced", 75),
    ]
    for depth, leaf, class_weight, percentile in forest_options:
        weight_label = "ordinary" if class_weight is None else "balanced"
        configurations.append({
            "name": f"RF depth={depth}, leaf={leaf}, {weight_label}, keep={percentile}%",
            "family": "Random forest",
            "parameters": {"n_estimators": 100, "max_depth": depth,
                           "min_samples_leaf": leaf, "class_weight": class_weight},
            "percentile": percentile,
        })
    return configurations


def validation_scores(pipeline, X_validation, y_validation):
    """Measure candidates on validation data; this function never receives test data."""
    predicted = pipeline.predict(X_validation)  # Uses the usual 0.5 decision threshold.
    positive_column = list(pipeline.classes_).index(1)
    probabilities = pipeline.predict_proba(X_validation)[:, positive_column]
    return {
        "validation_accuracy": float(accuracy_score(y_validation, predicted)),
        "validation_precision": float(precision_score(y_validation, predicted, zero_division=0)),
        "validation_recall": float(recall_score(y_validation, predicted, zero_division=0)),
        "validation_f1": float(f1_score(y_validation, predicted, zero_division=0)),
        "validation_average_precision": float(average_precision_score(y_validation, probabilities)),
        "validation_roc_auc": float(roc_auc_score(y_validation, probabilities)),
    }


def clean_prediction_records(records):
    """Validate new CDC-coded inputs and apply the same deterministic recoding.

    Accept the FIVE original project predictor codes. STRFREQ_ must use CDC's
    stored units (3000 = 3/week). Numeric JSON null becomes unknown. No BMI,
    weight, height, identifiers, or target values are needed for prediction.
    """
    frame = pd.DataFrame(records)
    absent = set(PREDICTORS) - set(frame.columns)
    if absent:
        raise ValueError(f"Missing predictor fields: {sorted(absent)}")
    frame = frame[PREDICTORS].copy()
    for column in PREDICTORS:
        # XPT training columns are floats. JSON may supply integers, so enforce
        # the same numeric dtype before applying the fitted sklearn imputer.
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
        observed = frame[column].dropna()
        if not np.isfinite(observed).all():
            raise ValueError(f"Infinite values are not allowed in {column}.")
        if column in VALID_CODES:
            allowed = VALID_CODES[column] + SPECIAL_CODES[column]
            if not observed.isin(allowed).all():
                raise ValueError(f"Invalid CDC response code in {column}.")
        elif not (observed.between(0, 98999) | observed.eq(99000)).all():
            raise ValueError("STRFREQ_ must be a valid CDC-coded strength frequency.")
        frame[column] = frame[column].mask(frame[column].isin(SPECIAL_CODES[column]))
    # Tiny decoded XPT zeros and genuine numeric zeros both become zero.
    zero = frame["STRFREQ_"].between(0, 1e-10)
    frame.loc[zero, "STRFREQ_"] = 0
    frame["STRFREQ_"] /= 1000
    return frame


def predict_saved_model(model_path, records):
    """Reuse the fitted pipeline without retraining or requiring the dataset."""
    artifact = joblib.load(model_path)
    if artifact["metadata"]["sklearn_version"] != sklearn.__version__:
        raise ValueError(
            "This model was saved with scikit-learn "
            + artifact["metadata"]["sklearn_version"]
            + ". Use that version or retrain the model in your environment.")
    cleaned = clean_prediction_records(records)
    pipeline = artifact["pipeline"]
    predicted = pipeline.predict(cleaned)
    column = list(pipeline.classes_).index(1)
    probabilities = pipeline.predict_proba(cleaned)[:, column]
    return pd.DataFrame({
        "predicted_class": predicted,
        "predicted_label": ["BMI-defined obesity" if x == 1 else "No BMI-defined obesity"
                            for x in predicted],
        "estimated_probability_class_1": probabilities,
    })


def complete_part3(clean, output_folder):
    """Run all six requirements and save the validation-selected model.

    The outer 20% TEST set is reserved for later evaluation. Parameter and
    feature-selection experiments use an INNER validation split from the
    80% development/training portion. No test predictions are produced here.
    """
    model_folder = output_folder / "part3_models"
    model_folder.mkdir(exist_ok=True)
    target = clean["_BMI5CAT"].map({1: 0, 2: 0, 3: 0, 4: 1})
    labeled = target.notna()
    X = clean.loc[labeled, PREDICTORS].copy()
    y = target.loc[labeled].astype(int)

    # Preserve the same outer 80/20 split as the earlier work.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.20, stratify=y, random_state=42)
    # Validation is 20% of the 80% development portion (16% of all labeled rows).
    X_fit, X_validation, y_fit, y_validation = train_test_split(
        X_train, y_train, test_size=.20, stratify=y_train, random_state=42)
    assert X_fit.index.intersection(X_validation.index).empty
    assert X_train.index.intersection(X_test.index).empty
    print("\nTraining, validation, and testing", flush=True)
    print(f"Development/training portion: {len(y_train):,} (80%)")
    print(f"  Candidate fitting: {len(y_fit):,}")
    print(f"  Candidate validation: {len(y_validation):,}")
    print(f"Reserved test set: {len(y_test):,} (20%; not scored here)")

    # REQUIREMENTS 2, 4, 5 — two model families, baseline, leak-free pipelines,
    # and a finite list of parameter/feature-selection experiments.
    configurations = experiment_configurations()
    experiments = []
    best_configuration, best_key = None, None
    print("\nFitting candidates and comparing validation scores", flush=True)
    for number, configuration in enumerate(configurations, start=1):
        print(f"Experiment {number}/{len(configurations)}: {configuration['name']}", flush=True)
        candidate = build_model_pipeline(configuration["family"],
                                         configuration["parameters"], configuration["percentile"])
        start = time.perf_counter()
        # Imputation, encoding, scaling, and the supervised filter all fit only
        # X_fit/y_fit. Validation rows are transformed using those existing rules.
        with threadpool_limits(limits=2):
            candidate.fit(X_fit, y_fit)
        scores = validation_scores(candidate, X_validation, y_validation)
        row = {**configuration, **scores,
               "selected_encoded_features": int(candidate.named_steps["select"].get_support().sum()),
               "fit_seconds": float(time.perf_counter() - start)}
        experiments.append(row)
        # Save a checkpoint after every experiment; these are scores, not models.
        (model_folder / "Parameter_Experiments.json").write_text(
            json.dumps(experiments, indent=2), encoding="utf-8")
        print(f"  validation F1={scores['validation_f1']:.4f}; "
              f"precision={scores['validation_precision']:.4f}; "
              f"recall={scores['validation_recall']:.4f}", flush=True)
        if configuration["family"] != "Baseline":
            # Pick F1 first, then average precision if F1 ties. Never use test
            # outcomes to choose the algorithm, settings, features, or threshold.
            key = (scores["validation_f1"], scores["validation_average_precision"])
            if best_key is None or key > best_key:
                best_key, best_configuration = key, configuration.copy()
        del candidate  # Release each fitted forest before building the next one.

    # REQUIREMENT 3 — record the algorithm rationale with the saved results.
    reasons = {
        "Logistic regression": "Interpretable, additive binary-classification starting point for tabular survey data.",
        "Random forest": "Captures nonlinear relationships and interactions among the five predictors.",
        "Majority baseline": "Tests whether a useful model does more than select the larger class.",
    }
    print("\nAlgorithm choices")
    for family, reason in reasons.items():
        print(f"{family}: {reason}")

    # Refit the VALIDATION-SELECTED configuration on all 308,022 development
    # rows, including the rows formerly used for validation. Test rows stay out.
    print("\nSelected by validation F1:", best_configuration["name"], flush=True)
    print("Refitting that pipeline on the full development/training portion...", flush=True)
    final_pipeline = build_model_pipeline(best_configuration["family"],
        best_configuration["parameters"], best_configuration["percentile"])
    with threadpool_limits(limits=2):
        final_pipeline.fit(X_train, y_train)
    check_is_fitted(final_pipeline.named_steps["classifier"])
    encoded_names = final_pipeline.named_steps["preprocess"].get_feature_names_out()
    feature_mask = final_pipeline.named_steps["select"].get_support()
    selected_names = encoded_names[feature_mask].tolist()

    # REQUIREMENT 6 — save preprocessing + feature selection + fitted estimator.
    # This artifact uses standard sklearn classes; it has no __main__-defined
    # custom transformers that would prevent loading in a new Python process.
    metadata = {
        "target": "Current BMI-defined obesity: category 4=1; categories 1-3=0",
        "raw_predictor_fields": PREDICTORS,
        "raw_input_contract": "CDC response codes; STRFREQ_=3000 means 3/week. Use predict_saved_model() to recode raw inputs.",
        "pipeline_input_contract": "Five cleaned numeric columns; unknown codes are NaN and STRFREQ_ is times/week.",
        "selected_configuration": best_configuration,
        "selection_metric": "Validation F1 for class 1 at the default 0.5 decision threshold",
        "validation_score_before_refit": best_key[0],
        "development_rows": len(y_train), "fitting_rows": len(y_fit),
        "validation_rows": len(y_validation), "reserved_test_rows": len(y_test),
        "selected_encoded_features": selected_names,
        "encoded_features_before_selection": int(len(encoded_names)),
        "sklearn_version": sklearn.__version__, "numpy_version": np.__version__,
        "pandas_version": pd.__version__, "python_version": platform.python_version(),
        "survey_weights_used_for_training": False,
        "test_set_evaluated": False,
        "limitations": "Sample-based current-status classification, not diagnosis, causation, or future risk. Earlier EDA viewed the full sample; strict confirmatory evaluation requires new independent data.",
    }
    artifact = {"pipeline": final_pipeline, "metadata": metadata}
    model_path = model_folder / "final_obesity_model.joblib"
    joblib.dump(artifact, model_path, compress=3)

    # Verify the saved file actually works after reload. Compare predictions
    # on DEVELOPMENT rows only; do not use the reserved test set for this check.
    reloaded = joblib.load(model_path)
    example = X_train.head(20)
    np.testing.assert_array_equal(final_pipeline.predict(example), reloaded["pipeline"].predict(example))
    np.testing.assert_allclose(final_pipeline.predict_proba(example),
                               reloaded["pipeline"].predict_proba(example))
    (model_folder / "Model_Metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (model_folder / "Selected_Features.json").write_text(json.dumps(selected_names, indent=2), encoding="utf-8")
    (model_folder / "Model_Environment.txt").write_text(
        f"Python {platform.python_version()}\nscikit-learn=={sklearn.__version__}\n"
        f"numpy=={np.__version__}\npandas=={pd.__version__}\njoblib=={joblib.__version__}\n",
        encoding="utf-8")

    # Visualize experiments for the presentation. Scores shown are VALIDATION
    # scores from candidates BEFORE refitting, not final-model test results.
    table = pd.DataFrame(experiments)
    fig, ax = plt.subplots(figsize=(13, 10))
    colors = ["#667085" if x == "Baseline" else "#28688A" if x == "Logistic regression"
              else "#D6913C" for x in table["family"]]
    bars = ax.barh(table["name"], table["validation_f1"], color=colors)
    ax.invert_yaxis()
    ax.set(xlabel="Validation F1 for the obesity class", xlim=(0, 1),
           title="Parameter and feature-selection experiments")
    ax.tick_params(axis="y", labelsize=9)
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in table["validation_f1"]], padding=3, fontsize=9)
    finish_figure(fig, "07_parameter_experiments.png",
                  "Same internal validation rows for every candidate • Test set not scored • Threshold = 0.5")

    columns = ["name", "validation_accuracy", "validation_precision", "validation_recall", "validation_f1"]
    lines = ["COMPLETE MODEL DEVELOPMENT", "\nSplit counts", json.dumps({
        "development": len(y_train), "fit": len(y_fit), "validation": len(y_validation), "test": len(y_test)}, indent=2),
        "\nWhy these algorithms", json.dumps(reasons, indent=2),
        "\nPreprocessing: per-variable response recoding; unknown categorical level; training median and missing indicator for strength; one-hot encoding; numeric scaling.",
        "Feature selection: domain-based five predictors, excluding BMI/height/weight and identifiers; training-only SelectPercentile at 75% vs 100%.",
        "\nExperiments (all scores are validation scores)", table[columns].round(4).to_string(index=False),
        "\nSelected configuration", json.dumps(best_configuration, indent=2),
        "\nSelected encoded feature names", json.dumps(selected_names, indent=2),
        f"\nSaved model: {model_path.name}",
        "Refitted on the full development portion after validation selection. Reload predictions verified.",
        "The test set has not been scored and was not used to select parameters or features.",
        "Single stratified validation split, not cross-validation. Model performance on new data is not yet established.",
        "All candidate training and validation metrics are unweighted; EDA weighted rates are a separate analysis.",
        metadata["limitations"]]
    (model_folder / "Part3_Summary.txt").write_text("\n\n".join(lines), encoding="utf-8")
    print("Saved model and verified reload:", model_path, flush=True)
    result = {"split": {"train_rows": len(y_train), "test_rows": len(y_test),
              "fit_rows": len(y_fit), "validation_rows": len(y_validation)},
              "encoded_features": len(encoded_names), "selected_features": len(selected_names),
              "selected_configuration": best_configuration, "validation_f1": best_key[0],
              "trained_models": ["Majority baseline", "Logistic regression", "Random forest"],
              "algorithm_reasons": reasons, "test_set_evaluated": False,
              "parameter_search_performed": True, "trained_models_saved": True,
              "saved_model": str(model_path.relative_to(output_folder))}
    return result


def main():
    OUTPUT_FOLDER.mkdir(exist_ok=True)
    path = find_dataset()
    print(f"STEP 0 — Loading {path}", flush=True)
    all_raw, all_hashes = load_survey(path)
    all_clean = clean_by_codebook(all_raw)
    duplicates = duplicate_table(all_raw, all_hashes, path)

    # Align the project scope with participating U.S. states and Washington, D.C.
    # Territory codes exceed 56. Kentucky and Pennsylvania are absent in 2023.
    scope = all_raw["_STATE"].between(1, 56)
    raw = all_raw.loc[scope].copy()
    clean = all_clean.loc[scope].copy()
    quality = missing_table(raw, clean)
    invalid = unexpected_codes(raw)
    if any(invalid.values()):
        raise ValueError(f"Unexpected codes found; review before continuing: {invalid}")
    if duplicates["Missing respondent keys"] or duplicates["Extra repeated respondent keys"] or duplicates["Extra exact full-row duplicates"]:
        raise ValueError(f"Respondent identity issues require review: {duplicates}")

    print("\nQuality (states and D.C.)")
    print(quality.to_string())
    print("Full-release duplicate checks:", duplicates)

    target = clean["_BMI5CAT"].map({1: 0, 2: 0, 3: 0, 4: 1})
    counts = target.value_counts().reindex([0, 1], fill_value=0).astype(int)
    strength = clean["STRFREQ_"]
    strength_stats = strength.describe(percentiles=[.25, .5, .75, .95, .99])
    categorical_counts = {col: clean[col].value_counts(dropna=False).sort_index().to_string()
                          for col in ["EXERANY2", "_AGEG5YR", "_EDUCAG", "_INCOMG1"]}
    rates = {col: group_rates(raw, clean, target, col) for col in LABELS}
    print("\nExploratory statistics")
    print(strength_stats.to_string())
    for col, table in rates.items():
        print(f"\n{NAMES[col]}:\n{table.round(2).to_string()}")
    create_figures(quality, counts, strength, rates)

    print("\nSTEP 3 — Complete model development and training", flush=True)
    part3_result = complete_part3(clean, OUTPUT_FOLDER)
    dimensions = {**part3_result["split"],
                  "encoded_features": part3_result["encoded_features"],
                  "selected_features": part3_result["selected_features"]}
    algorithm_reasons = part3_result["algorithm_reasons"]

    # Save readable text and JSON summaries for the presentation. No respondent
    # data or training matrices are exported. Charts remain in this output folder.
    lines = ["BRFSS 2023 — STEP-BY-STEP RESULTS", "=" * 40,
        f"Original respondents: {len(all_raw):,}", f"States + D.C.: {len(raw):,}",
        f"Territories excluded: {(~scope).sum():,}",
        "48 participating states + D.C.; Kentucky and Pennsylvania are absent.",
        "QUALITY — states + D.C.", quality.to_string(),
        "QUALITY — full release (for comparison with earlier audit)",
        missing_table(all_raw, all_clean).to_string(),
        "DUPLICATES — full original release", json.dumps(duplicates, indent=2),
        "UNEXPECTED CODES", json.dumps(invalid, indent=2),
        "VALID STRENGTH FREQUENCY — times/week, unweighted", strength_stats.to_string(),
        f"Above 14/week (review flag only): {strength.gt(14).sum():,}",
        f"Observed zero strength activity: {strength.eq(0).sum():,}",
        "TARGET CLASSES — unweighted labeled sample", counts.to_string(),
        f"Percent class 1: {counts.loc[1] / counts.sum() * 100:.2f}%",
        f"Unknown target: {target.isna().sum():,}",
        f"Complete on all six selected variables: {clean.notna().all(axis=1).sum():,}",
        f"Labeled rows with missing predictor(s): {(target.notna() & clean[PREDICTORS].isna().any(axis=1)).sum():,}",
        "CATEGORICAL FREQUENCIES (NaN = missing)"]
    for col, text in categorical_counts.items():
        lines += [col, text]
    for col, table in rates.items():
        lines += [NAMES[col] + " — known group/BMI only", table.round(3).to_string()]
    lines += ["PREPARATION", json.dumps(dimensions, indent=2),
        "Validation-selected model refitted on the full development portion",
        json.dumps(algorithm_reasons, indent=2),
        "Test-set performance has not been measured. Parameter experiments and model saving are complete; see part3_models/.",
        "Weights were used only for descriptive rates, not for preprocessing or fitting the initial classifiers.",
        "Keep design variables and weights separately for later population-weighted evaluation.",
        "Weighted rates are crude, not age-adjusted; no confidence intervals are calculated.",
        "Associations are not causal effects and do not predict future obesity.",
        "Source: " + SOURCE_URL]
    (OUTPUT_FOLDER / "Results.txt").write_text("\n\n".join(lines), encoding="utf-8")
    measured = {
        "original_n": len(all_raw), "states_dc_n": len(raw),
        "target_counts": {str(k): int(v) for k, v in counts.items()},
        "target_missing_n": int(target.isna().sum()),
        "quality": quality.reset_index().to_dict(orient="records"),
        "strength_stats": strength_stats.to_dict(),
        "strength_high_n": int(strength.gt(14).sum()),
        "duplicates_full_release": duplicates,
        "rates": {k: v.reset_index().to_dict(orient="records") for k, v in rates.items()},
        "preparation": dimensions,
        "trained_models": part3_result["trained_models"],
        "part3": part3_result,
        "algorithm_reasons": algorithm_reasons,
        "test_set_evaluated": False,
        "parameter_search_performed": True,
        "trained_models_saved": True,
    }
    (OUTPUT_FOLDER / "Results.json").write_text(json.dumps(measured, indent=2), encoding="utf-8")
    print(f"\nFinished. Open the figures and Results.txt in: {OUTPUT_FOLDER}")
    return part3_result


if __name__ == "__main__":
    try:
        # Demo mode loads the saved model and does not need the XPT dataset.
        if len(sys.argv) > 1 and sys.argv[1] == "--demo":
            from Demo_Prediction import run_demo
            run_demo(sys.argv[2:])
        else:
            main()
    except (FileNotFoundError, ValueError, zipfile.BadZipFile) as error:
        print(f"\nStopped: {error}", file=sys.stderr)
        sys.exit(1)
