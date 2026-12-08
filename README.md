# Adult Obesity Classification Using Machine Learning

## Project overview

This project uses CDC BRFSS 2023 survey data to classify **current BMI-defined obesity status** from physical activity and demographic variables. It compares logistic regression and random forest with a majority-class baseline.

The target is `1` for BMI category 4 and `0` for BMI categories 1–3. The predictors are leisure-time physical activity, strength activity frequency, age group, education, and household income.

The instructions below explain how to test the saved model and reproduce the analysis. Run commands from the repository folder containing `main.py`.

## 1. Download and open the project

Clone this repository, or select **Code → Download ZIP** on GitHub and extract it. Open the extracted project folder in VS Code or a terminal. Extract the actual project files if they are supplied inside an additional project ZIP.

Keep the supplied folder structure intact. Important files are:

| File or folder | Purpose |
| --- | --- |
| `main.py` | Data quality checks, exploration, model training, and demo entry point |
| `Demo_Prediction.py` | Interactive and example prediction demonstration |
| `Predict_Obesity.py` | Additional prediction interface using original CDC codes |
| `Evaluate_Models.py` | Model comparison and evaluation diagnostics |
| `requirements_saved_model.txt` | Dependency versions for the supplied model |
| `Example_Prediction_Input.json` | Example input for prediction |
| `brfss_outputs/part3_models/` | Saved model, metadata, and parameter experiment records |
| `brfss_outputs/part4_evaluation/` | Evaluation results, tables, and figures |

## 2. Set up Python and install dependencies

Use **Python 3.12**, matching the Python version used for development. A GPU is not required.

Create a virtual environment using the instructions for your operating system.

**Windows PowerShell:**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell prevents activation, open Command Prompt in the project folder and run:

```bat
.venv\Scripts\activate.bat
```

**macOS or Linux:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**After activating the environment, install dependencies:**

```bash
python -m pip install -r requirements_saved_model.txt
```

In VS Code, use **Python: Select Interpreter** to select the interpreter inside `.venv`. The supplied model requires **scikit-learn 1.8.0**. Keep the recorded dependency versions when testing it.

## 3. Quick test: predict with the saved model

This test does **not** require the original BRFSS dataset or retraining. Ensure this file is present:

`brfss_outputs/part3_models/final_obesity_model.joblib`

Run:

```bash
python main.py --demo --example
```

The program loads the saved preprocessing pipeline and classifier, displays a hypothetical adult profile, and prints a prediction.

For the originally supplied model, the example produces:

```text
Model classification: No BMI-defined obesity
Score for the obesity class: 40.3% (uncalibrated)
Classification uses the saved model's default 0.50 threshold.
```

Successful execution verifies that the model can accept inputs and produce predictions. The held-out evaluation, rather than this unlabeled example, measures prediction performance. If the submitted model has been retrained or changed, its example output may differ.

## 4. Test a new input interactively

```bash
python main.py --demo
```

Follow the menus for activity, strength frequency, age group, education, and household income. Enter strength activity in **times per week**, such as `3`. Press Enter to mark a value unknown.

To reproduce the supplied example, enter `1`, `3`, `5`, `4`, and `5` at the five successive prompts.

The interface converts these answers into the original CDC codes. It re-prompts invalid responses and accepts strength frequency from 0 to 21 times/week for the demonstration.

## 5. Test prediction from a JSON file

```bash
python main.py --demo --input Example_Prediction_Input.json
```

To test another profile, copy the example JSON, edit its values, and supply the new filename after `--input`.

The raw-code JSON format is:

```json
[
  {
    "EXERANY2": 1,
    "STRFREQ_": 3000,
    "_AGEG5YR": 5,
    "_EDUCAG": 4,
    "_INCOMG1": 5
  }
]
```

In JSON mode, `STRFREQ_=3000` represents **3 times/week**. This differs from the interactive interface, where the user enters `3`. Use `null` for an unknown value, and include all five fields. Category meanings appear in the interactive menus and CDC codebook.

## 6. Download the dataset for full reproduction

The dataset is required to rerun data exploration, training, and evaluation. It is unnecessary for the saved-model demonstration.

- [CDC BRFSS 2023 data and documentation](https://www.cdc.gov/brfss/annual_data/annual_2023.html)
- [Direct download: BRFSS 2023 SAS Transport ZIP](https://www.cdc.gov/brfss/annual_data/2023/files/LLCP2023XPT.zip)

Download the **SAS Transport Format** release, extract `LLCP2023.XPT`, and place it beside `main.py`. If the download is already an `.XPT` file, use it directly without extracting it. Use the 2023 release for compatibility with this project.

## 7. Reproduce data checks, visualizations, and training

```bash
python main.py
```

For a dataset stored elsewhere, provide its path:

```bash
python main.py "/full/path/to/LLCP2023.XPT"
```

This command checks data quality, generates exploratory figures, splits the data, compares model configurations, and saves the selected fitted pipeline.

It prints progress in the terminal. Open `brfss_outputs/` to view `Results.txt`, `Results.json`, and the generated PNG figures. Training artifacts appear in `brfss_outputs/part3_models/`.

The full workflow takes longer than prediction. It overwrites model-development outputs, including the saved model. Use a separate project copy if you want to preserve the submitted artifacts unchanged.

## 8. Reproduce model evaluation

With the dataset and model-development artifacts available, run:

```bash
python Evaluate_Models.py
```

An explicit dataset path is also supported:

```bash
python Evaluate_Models.py "/full/path/to/LLCP2023.XPT"
```

Evaluation loads the saved final model and reproduces the data split. It refits the fixed comparator models and runs development diagnostics. It prints comparison metrics and saves evaluation tables and figures in `brfss_outputs/part4_evaluation/`.

Review `Evaluation_Results.json`, `Evaluation_Tables.txt`, and the PNG figures for performance metrics, confusion matrices, subgroup errors, and overfitting/calibration diagnostics. `Part4_Evaluation_Analysis.md` explains the results. After rerunning training, rerun evaluation so the outputs correspond to the newly saved model.


## Interpretation and limitations

This is an educational research prototype. Its target is current BMI-defined status, and its scores are uncalibrated. Predictions do not establish a diagnosis, future disease risk, or causal effects of physical activity. The evaluation report discusses substantial errors, subgroup differences, and survey-data limitations.
