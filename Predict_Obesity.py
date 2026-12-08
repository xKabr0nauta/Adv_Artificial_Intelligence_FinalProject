# Load the saved model and predict without training again.


from pathlib import Path
import json
import sys

# Importing the training file loads its functions, but its main() does not run.
from main import predict_saved_model


def main():
    folder = Path(__file__).resolve().parent
    model_path = folder / "brfss_outputs" / "part3_models" / "final_obesity_model.joblib"
    if not model_path.is_file():
        raise FileNotFoundError("Saved model not found. Extract the complete package or run the training script first.")

    # Each input uses original CDC codes, including STRFREQ_ stored * 1,000.
    # This is an illustrative record, not a real respondent or medical assessment.
    records = [{
        "EXERANY2": 1,    # Reported leisure-time activity.
        "STRFREQ_": 3000, # 3 strength sessions/week.
        "_AGEG5YR": 5,    # Age 40-44.
        "_EDUCAG": 4,     # Graduated college/technical school.
        "_INCOMG1": 5,    # Income $50,000 to under $100,000.
    }]
    if len(sys.argv) > 1:
        input_path = Path(sys.argv[1]).expanduser()
        if not input_path.is_absolute():
            input_path = folder / input_path
        records = json.loads(input_path.read_text(encoding="utf-8"))
        if isinstance(records, dict):
            records = [records]
    if not isinstance(records, list) or not records:
        raise ValueError("Input JSON must contain a nonempty record or list of records.")

    # The helper recodes special values, corrects units, and applies the SAVED
    # preprocessing, selection, and classifier. It never calls fit().
    predictions = predict_saved_model(model_path, records)
    print("Saved-model predictions (no retraining):")
    print(predictions.to_string(index=False))
    print("Estimated probabilities are uncalibrated research-model outputs, not a diagnosis.")


if __name__ == "__main__":
    main()
