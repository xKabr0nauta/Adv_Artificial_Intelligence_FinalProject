import argparse
import json
import math
from pathlib import Path

from main import LABELS, predict_saved_model


# Menu numbers match the CDC categories expected by the existing model.
EDUCATION = {
    1: "Did not graduate high school",
    2: "Graduated high school",
    3: "Attended college or technical school",
    4: "Graduated college or technical school",
}
ACTIVITY = {1: "Yes", 2: "No"}
EXAMPLE = {
    "EXERANY2": 1, "STRFREQ_": 3000, "_AGEG5YR": 5,
    "_EDUCAG": 4, "_INCOMG1": 5,
}


def ask_choice(prompt, choices):
    """Explain the categories, allow unknowns, and re-prompt invalid answers."""
    print("\n" + prompt)
    for code, label in choices.items():
        print(f"  {code}: {label}")
    while True:
        answer = input("Enter a number, or press Enter for unknown: ").strip()
        if not answer:
            return None
        if answer.isdigit() and int(answer) in choices:
            return int(answer)
        print("Please choose one of the displayed numbers.")


def ask_strength():
    """Accept weekly frequency in familiar units, then convert it only once."""
    while True:
        answer = input("\nStrength activity times per week (0 for none, Enter for unknown): ").strip()
        if not answer:
            return None
        try:
            value = float(answer)
        except ValueError:
            print("Enter a number such as 0, 2, or 3.5.")
            continue
        # Reject implausible weekly counts for this classroom input interface.
        # This UI range is not an additional rule used to train the model.
        if math.isfinite(value) and 0 <= value <= 21:
            # The raw input helper expects CDC's stored thousandths of times/week.
            return round(value * 1000)
        print("For this demo, enter between 0 and 21 times/week.")


def interactive_record():
    """Ask only for predictors; BMI, height, and weight are never requested."""
    print("Enter a hypothetical adult profile. Avoid personal identifiers.")
    return {
        "EXERANY2": ask_choice("Any leisure-time physical activity in the past month?", ACTIVITY),
        "STRFREQ_": ask_strength(),
        "_AGEG5YR": ask_choice("Adult age group", LABELS["_AGEG5YR"]),
        "_EDUCAG": ask_choice("Education category", EDUCATION),
        "_INCOMG1": ask_choice("Annual household income", LABELS["_INCOMG1"]),
    }


def display_profile(record):
    """Translate raw codes back into readable labels for the audience."""
    def label(field, choices):
        return choices.get(record[field], "Unknown / not provided")

    strength = record["STRFREQ_"]
    strength_label = "Unknown / not provided" if strength in (None, 99000) else f"{strength / 1000:g} times/week"
    print(f"  Leisure-time activity: {label('EXERANY2', ACTIVITY)}")
    print(f"  Strength activity: {strength_label}")
    print(f"  Age group: {label('_AGEG5YR', LABELS['_AGEG5YR'])}")
    print(f"  Education: {label('_EDUCAG', EDUCATION)}")
    print(f"  Income: {label('_INCOMG1', LABELS['_INCOMG1'])}")


def run_demo(argv=None):
    """Load the fitted pipeline, predict, and explain the output clearly."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--example", action="store_true", help="Use one fixed hypothetical profile")
    mode.add_argument("--input", type=Path, help="JSON file using the five original CDC predictor codes")
    args = parser.parse_args(argv)
    folder = Path(__file__).resolve().parent
    model_path = folder / "brfss_outputs/part3_models/final_obesity_model.joblib"
    if not model_path.is_file():
        raise FileNotFoundError("Extract the complete project package so the saved model is available.")

    print("PART 5: SAVED-MODEL PREDICTION DEMO")
    print("Target: current BMI-defined obesity status in adults.")
    print("The dataset is not loaded and the model is not retrained.")
    if args.input:
        path = args.input.expanduser()
        if not path.is_absolute():
            path = folder / path
        records = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(records, dict):
            records = [records]
    elif args.example:
        records = [EXAMPLE.copy()]
    else:
        records = [interactive_record()]
    if not isinstance(records, list) or not records:
        raise ValueError("Input JSON must contain a record or a nonempty list of records.")

    # The same helper applies the original recoding and the SAVED preprocessing,
    # feature selection, and classifier. No .fit() call occurs during prediction.
    results = predict_saved_model(model_path, records)
    for number, (record, result) in enumerate(zip(records, results.to_dict('records')), 1):
        print(f"\nHypothetical profile {number}")
        display_profile(record)
        print(f"\n  Model classification: {result['predicted_label']}")
        score = result["estimated_probability_class_1"]
        print(f"  Score for the obesity class: {score:.1%} (uncalibrated)")
        print("  Classification uses the saved model's default 0.50 threshold.")

    print("\nINTERPRETATION")
    print("This is an estimate of CURRENT status, not a diagnosis or future risk.")
    print("The score is not a calibrated personal health probability.")
    print("Use: research into associations and comparison of model performance.")
    print("Substantial errors and group differences limit individual screening use.")
    print("Changing an input does not establish that the change causes a health outcome.")
    return results


if __name__ == "__main__":
    try:
        run_demo()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Demo stopped: {error}")
