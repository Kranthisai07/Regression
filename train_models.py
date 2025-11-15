import json
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.datasets import fetch_california_housing, load_iris
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, mean_absolute_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SEED = 42
ROOT = Path(__file__).parent
REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)

REGRESSION_FEATURE_INFO = [
    {
        "id": "MedInc",
        "label": "Median Income (x$10k)",
        "description": "Median income of block group in tens of thousands of USD.",
        "placeholder": "3.5",
    },
    {
        "id": "HouseAge",
        "label": "Median House Age",
        "description": "Median age of houses in the block group.",
        "placeholder": "28",
    },
    {
        "id": "AveRooms",
        "label": "Average Rooms",
        "description": "Average number of rooms per household.",
        "placeholder": "6.5",
    },
    {
        "id": "AveBedrms",
        "label": "Average Bedrooms",
        "description": "Average number of bedrooms per household.",
        "placeholder": "1.0",
    },
    {
        "id": "Population",
        "label": "Population",
        "description": "Block group population.",
        "placeholder": "1500",
    },
    {
        "id": "AveOccup",
        "label": "Average Occupancy",
        "description": "Average household occupancy.",
        "placeholder": "3.0",
    },
    {
        "id": "Latitude",
        "label": "Latitude",
        "description": "Block group latitude.",
        "placeholder": "34.2",
    },
    {
        "id": "Longitude",
        "label": "Longitude",
        "description": "Block group longitude.",
        "placeholder": "-118.4",
    },
]

CLASSIFICATION_FEATURE_INFO = [
    {
        "id": "sepal_length_cm",
        "label": "Sepal Length (cm)",
        "description": "Length of sepals.",
        "placeholder": "5.8",
    },
    {
        "id": "sepal_width_cm",
        "label": "Sepal Width (cm)",
        "description": "Width of sepals.",
        "placeholder": "3.0",
    },
    {
        "id": "petal_length_cm",
        "label": "Petal Length (cm)",
        "description": "Length of petals.",
        "placeholder": "4.2",
    },
    {
        "id": "petal_width_cm",
        "label": "Petal Width (cm)",
        "description": "Width of petals.",
        "placeholder": "1.3",
    },
]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class StandardizedMLP(nn.Module):
    """Applies standardization before a configurable MLP block."""

    def __init__(
        self,
        input_dim: int,
        hidden_layers: Sequence[int],
        normalizer_stats: Tuple[np.ndarray, np.ndarray],
        output_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        mean, std = normalizer_stats
        safe_std = np.where(std == 0, 1.0, std)
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(safe_std, dtype=torch.float32))

        layers: List[nn.Module] = []
        prev_dim = input_dim
        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std
        return self.network(x)


def build_regression_models(
    input_dim: int, normalizer_stats: Tuple[np.ndarray, np.ndarray]
) -> Dict[str, StandardizedMLP]:
    return {
        "LinearBaseline": StandardizedMLP(
            input_dim=input_dim, hidden_layers=(), normalizer_stats=normalizer_stats, output_dim=1
        ),
        "WideMLP": StandardizedMLP(
            input_dim=input_dim,
            hidden_layers=(64, 32),
            normalizer_stats=normalizer_stats,
            output_dim=1,
            dropout=0.1,
        ),
        "DeepDropoutMLP": StandardizedMLP(
            input_dim=input_dim,
            hidden_layers=(128, 64, 32),
            normalizer_stats=normalizer_stats,
            output_dim=1,
            dropout=0.2,
        ),
    }


def build_classification_models(
    input_dim: int,
    normalizer_stats: Tuple[np.ndarray, np.ndarray],
    num_classes: int,
) -> Dict[str, StandardizedMLP]:
    return {
        "LogisticRegression": StandardizedMLP(
            input_dim=input_dim,
            hidden_layers=(),
            normalizer_stats=normalizer_stats,
            output_dim=num_classes,
        ),
        "CompactMLP": StandardizedMLP(
            input_dim=input_dim,
            hidden_layers=(32,),
            normalizer_stats=normalizer_stats,
            output_dim=num_classes,
            dropout=0.1,
        ),
        "DeepClassifier": StandardizedMLP(
            input_dim=input_dim,
            hidden_layers=(64, 32),
            normalizer_stats=normalizer_stats,
            output_dim=num_classes,
            dropout=0.2,
        ),
    }


def train_regression_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 200,
    lr: float = 1e-3,
) -> Dict[str, List[float]]:
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for features, target in train_loader:
            optimizer.zero_grad()
            pred = model(features)
            loss = criterion(pred, target)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * features.size(0)
        avg_train_loss = running_loss / len(train_loader.dataset)
        history["train_loss"].append(avg_train_loss)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for features, target in val_loader:
                pred = model(features)
                loss = criterion(pred, target)
                val_loss += loss.item() * features.size(0)
        avg_val_loss = val_loss / len(val_loader.dataset)
        history["val_loss"].append(avg_val_loss)

    return history


def train_classifier_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 300,
    lr: float = 1e-3,
) -> Dict[str, List[float]]:
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for features, target in train_loader:
            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, target)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * features.size(0)
        avg_train_loss = running_loss / len(train_loader.dataset)
        history["train_loss"].append(avg_train_loss)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for features, target in val_loader:
                logits = model(features)
                loss = criterion(logits, target)
                val_loss += loss.item() * features.size(0)
        avg_val_loss = val_loss / len(val_loader.dataset)
        history["val_loss"].append(avg_val_loss)

    return history


def evaluate_regression(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> Dict[str, float]:
    model.eval()
    with torch.no_grad():
        predictions = model(X).squeeze(-1).numpy()
    y_true = y.squeeze(-1).numpy()
    return {
        "mse": float(mean_squared_error(y_true, predictions)),
        "mae": float(mean_absolute_error(y_true, predictions)),
        "r2": float(r2_score(y_true, predictions)),
    }


def evaluate_classification(
    model: nn.Module, X: torch.Tensor, y: torch.Tensor
) -> Dict[str, object]:
    model.eval()
    with torch.no_grad():
        logits = model(X).numpy()
    preds = np.argmax(logits, axis=1)
    y_true = y.numpy()
    return {
        "accuracy": float((preds == y_true).mean()),
        "f1_macro": float(f1_score(y_true, preds, average="macro")),
        "f1_weighted": float(f1_score(y_true, preds, average="weighted")),
        "f1_micro": float(f1_score(y_true, preds, average="micro")),
        "confusion_matrix": confusion_matrix(y_true, preds).tolist(),
        "classification_report": classification_report(y_true, preds, output_dict=False),
    }


def export_onnx(model: nn.Module, input_dim: int, path: Path) -> None:
    model.eval()
    dummy_input = torch.randn(1, input_dim, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy_input,
        str(path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )


def regression_pipeline() -> Dict[str, object]:
    dataset = fetch_california_housing()
    feature_names = dataset.feature_names
    X = dataset.data.astype(np.float32)
    y = dataset.target.astype(np.float32).reshape(-1, 1)

    df = pd.DataFrame(X, columns=feature_names)
    df["target"] = y
    corr = df.corr(numeric_only=True)
    corr.to_csv(REPORT_DIR / "regression_feature_correlation.csv", index=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )

    train_mean = X_train.mean(axis=0)
    train_std = X_train.std(axis=0)
    normalizer_stats = (train_mean, train_std)

    X_train_tensor = torch.from_numpy(X_train)
    y_train_tensor = torch.from_numpy(y_train)
    X_test_tensor = torch.from_numpy(X_test)
    y_test_tensor = torch.from_numpy(y_test)

    train_loader = DataLoader(
        TensorDataset(X_train_tensor, y_train_tensor), batch_size=512, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(X_test_tensor, y_test_tensor), batch_size=1024, shuffle=False
    )

    models = build_regression_models(X.shape[1], normalizer_stats)
    model_summaries = []
    best_model_name = None
    best_model = None
    best_r2 = float("-inf")

    for name, model in models.items():
        history = train_regression_model(model, train_loader, val_loader)
        metrics = evaluate_regression(model, X_test_tensor, y_test_tensor)
        model_summaries.append(
            {
                "model": name,
                "metrics": metrics,
                "final_train_loss": history["train_loss"][-1],
                "final_val_loss": history["val_loss"][-1],
            }
        )
        if metrics["r2"] > best_r2:
            best_r2 = metrics["r2"]
            best_model_name = name
            best_model = model

    export_onnx(best_model, input_dim=X.shape[1], path=ROOT / "regression_model.onnx")

    metrics_path = REPORT_DIR / "regression_metrics.json"
    metrics_payload = {
        "dataset": "California Housing",
        "target": "Median house value (x100k USD)",
        "results": model_summaries,
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2))

    feature_min = X_train.min(axis=0)
    feature_max = X_train.max(axis=0)

    feature_metadata = []
    for idx, info in enumerate(REGRESSION_FEATURE_INFO):
        feature_metadata.append(
            {
                **info,
                "index": idx,
                "min": float(feature_min[idx]),
                "max": float(feature_max[idx]),
            }
        )

    return {
        "task": "regression",
        "dataset": "California Housing",
        "target": "Median house value (x100k USD)",
        "modelPath": "regression_model.onnx",
        "bestModel": best_model_name,
        "featureMetadata": feature_metadata,
        "metrics": metrics_payload["results"],
    }


def classification_pipeline() -> Dict[str, object]:
    dataset = load_iris()
    X = dataset.data.astype(np.float32)
    y = dataset.target.astype(np.int64)
    feature_names = dataset.feature_names

    df = pd.DataFrame(X, columns=feature_names)
    corr = df.corr(numeric_only=True)
    corr.to_csv(REPORT_DIR / "classification_feature_correlation.csv", index=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    train_mean = X_train.mean(axis=0)
    train_std = X_train.std(axis=0)
    normalizer_stats = (train_mean, train_std)

    X_train_tensor = torch.from_numpy(X_train)
    y_train_tensor = torch.from_numpy(y_train)
    X_test_tensor = torch.from_numpy(X_test)
    y_test_tensor = torch.from_numpy(y_test)

    train_loader = DataLoader(
        TensorDataset(X_train_tensor, y_train_tensor), batch_size=32, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(X_test_tensor, y_test_tensor), batch_size=64, shuffle=False
    )

    models = build_classification_models(
        input_dim=X.shape[1],
        normalizer_stats=normalizer_stats,
        num_classes=len(dataset.target_names),
    )

    model_summaries = []
    best_model_name = None
    best_model = None
    best_macro_f1 = float("-inf")

    for name, model in models.items():
        history = train_classifier_model(model, train_loader, val_loader)
        metrics = evaluate_classification(model, X_test_tensor, y_test_tensor)
        metrics_with_history = {
            "model": name,
            "metrics": metrics,
            "final_train_loss": history["train_loss"][-1],
            "final_val_loss": history["val_loss"][-1],
        }
        model_summaries.append(metrics_with_history)
        if metrics["f1_macro"] > best_macro_f1:
            best_macro_f1 = metrics["f1_macro"]
            best_model_name = name
            best_model = model

    export_onnx(best_model, input_dim=X.shape[1], path=ROOT / "classification_model.onnx")

    metrics_path = REPORT_DIR / "classification_metrics.json"
    metrics_payload = {
        "dataset": "Iris",
        "target": "Species",
        "results": model_summaries,
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2))

    best_metrics_entry = next(
        (entry for entry in model_summaries if entry["model"] == best_model_name),
        None,
    )
    if best_metrics_entry:
        confusion = best_metrics_entry["metrics"]["confusion_matrix"]
        confusion_df = pd.DataFrame(confusion, columns=dataset.target_names, index=dataset.target_names)
        confusion_df.to_csv(REPORT_DIR / "classification_confusion_matrix.csv")

    feature_min = X_train.min(axis=0)
    feature_max = X_train.max(axis=0)
    feature_metadata = []
    for idx, info in enumerate(CLASSIFICATION_FEATURE_INFO):
        feature_metadata.append(
            {
                **info,
                "index": idx,
                "min": float(feature_min[idx]),
                "max": float(feature_max[idx]),
            }
        )

    return {
        "task": "classification",
        "dataset": "Iris Flowers",
        "target": "Species",
        "modelPath": "classification_model.onnx",
        "bestModel": best_model_name,
        "featureMetadata": feature_metadata,
        "classLabels": dataset.target_names.tolist(),
        "metrics": metrics_payload["results"],
    }


def main() -> None:
    set_seed()
    regression_meta = regression_pipeline()
    classification_meta = classification_pipeline()
    metadata = {"regression": regression_meta, "classification": classification_meta}
    (ROOT / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print("Pipelines completed. ONNX models and metadata generated.")


if __name__ == "__main__":
    main()
