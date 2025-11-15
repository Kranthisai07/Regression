# Regression and Classification Pipelines

End-to-end homework solution that trains PyTorch models for one regression and one classification tabular problem, evaluates them, exports the best networks to ONNX, and deploys everything on a lightweight ONNX Runtime Web page.

## Quick start

```bash
pip install torch pandas scikit-learn onnx
python train_models.py
# open index.html in a static server (e.g. python -m http.server) to test the web UI
```

`train_models.py`:

- fetches **California Housing** (regression) and **Iris** (classification) from `scikit-learn`,
- performs an 80/20 split (stratified for classification), feature standardization, and PyTorch `DataLoader` creation,
- trains three architectures per task (linear/logistic baseline, shallow MLP, deep MLP with dropout),
- tracks train/validation loss, evaluates on the hold-out set (regression: MSE/MAE/R², classification: accuracy and F-measures, confusion matrix, classification report),
- exports the top-scoring model of each task as `regression_model.onnx` and `classification_model.onnx`,
- stores detailed metrics/correlation matrices under `reports/`, and
- writes `metadata.json` so the browser UI knows feature names, ranges, and the comparison table.

## Regression (California Housing)

- Dataset source: `sklearn.datasets.fetch_california_housing` (Pace & Barry, 1997).
- Features: Median income, house age, averaged rooms/bedrooms/occupancy, population, latitude, longitude.
- Target: Median house value (x100k USD).
- Metrics (test split):

| Model             | MSE  | MAE  | R^2 |
|-------------------|------|------|-----|
| LinearBaseline    | 0.557 | 0.533 | 0.575 |
| WideMLP           | 0.273 | 0.356 | 0.792 |
| **DeepDropoutMLP** | **0.265** | **0.346** | **0.798** |

- Artifacts:
  - `regression_model.onnx` – DeepDropoutMLP with built-in standardization.
  - `reports/regression_metrics.json` – full metrics and training loss per model.
  - `reports/regression_feature_correlation.csv` – Pearson correlation matrix (feature engineering insight).

## Classification (Iris)

- Dataset source: `sklearn.datasets.load_iris`.
- Features: Sepal length/width, petal length/width (cm).
- Target: Iris species (setosa, versicolor, virginica).
- Metrics (test split):

| Model            | Accuracy | F1 macro | F1 weighted |
|------------------|----------|----------|-------------|
| LogisticRegression | 0.833 | 0.829 | 0.829 |
| **CompactMLP**     | **0.967** | **0.967** | **0.967** |
| DeepClassifier     | 0.967 | 0.967 | 0.967 |

- Artifacts:
  - `classification_model.onnx` – CompactMLP with embedded standardization.
  - `reports/classification_metrics.json` – includes accuracy/F1 plus train vs. val loss.
  - `reports/classification_confusion_matrix.csv` – labeled confusion matrix.
  - `reports/classification_feature_correlation.csv` – feature correlations across sepal/petal measurements.

## Deployment & ONNX Runtime Web page

- `index.html`, `app.js`, and `metadata.json` form a standalone client-side predictor that loads ONNX models with `onnxruntime-web`.
- The UI lets you switch between tasks, enter feature values (with hints/min/max), view predictions, and inspect the metric comparison table.
- For regression, the output is reported in $100k units and converted to USD. For classification, probabilities are shown for each species.
- Deploy by pushing the repo (or the `/Regression` folder) to GitHub Pages or any static host; no server code is needed.

## Reports & further analysis

- All evaluation artifacts live in the `reports/` folder for easy inclusion in write-ups.
- `metadata.json` captures everything the front-end needs, including feature descriptions and the per-model metrics.
- If you extend the pipelines (e.g., add new models or datasets), rerun `python train_models.py` to refresh the ONNX and metadata files automatically.

## Verification checklist

1. `python train_models.py` (re)generates ONNX files and `reports/` data without errors.
2. Run a static server (`python -m http.server`) and open `http://localhost:8000` to test browser inference.
3. Optional: validate ONNX with `onnx.checker.check_model('regression_model.onnx')` and similar for classification if making manual changes.

Feel free to adapt the scripts to new datasets or extend the model zoo; just keep the metadata schema in sync so the deployment stays plug-and-play.
