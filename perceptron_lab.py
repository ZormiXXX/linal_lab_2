#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


plt.style.use("seaborn-v0_8-whitegrid")

EPS = 1e-9
BASE_EPOCHS = 100
BASE_LR = 0.1
BASE_BATCH_SIZE = 32


@dataclass
class ExperimentResult:
    label: str
    history: dict[str, list[float]]
    train_accuracy: float
    val_accuracy: float
    test_accuracy: float
    final_train_loss: float
    final_val_loss: float
    model: "SingleLayerPerceptron"


def generate_dataset(n_samples: int = 500, random_state: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)

    try:
        from sklearn.datasets import make_classification

        X, y = make_classification(
            n_samples=n_samples,
            n_features=2,
            n_redundant=0,
            n_informative=2,
            random_state=random_state,
            n_clusters_per_class=1,
        )
    except ModuleNotFoundError:
        half = n_samples // 2
        cov = np.array([[1.1, 0.25], [0.25, 1.0]], dtype=np.float64)
        class_0 = rng.multivariate_normal(mean=[-1.8, -1.5], cov=cov, size=half)
        class_1 = rng.multivariate_normal(mean=[1.8, 1.6], cov=cov, size=n_samples - half)
        X = np.vstack([class_0, class_1])
        y = np.concatenate([np.zeros(half), np.ones(n_samples - half)])
        permutation = rng.permutation(n_samples)
        X = X[permutation]
        y = y[permutation]

    return X.astype(np.float64), y.astype(np.float64)


def stratified_train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.3,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)
    train_indices: list[np.ndarray] = []
    test_indices: list[np.ndarray] = []

    for label in np.unique(y):
        class_indices = np.flatnonzero(y == label)
        shuffled = rng.permutation(class_indices)
        test_count = max(1, int(round(len(shuffled) * test_size)))
        test_indices.append(shuffled[:test_count])
        train_indices.append(shuffled[test_count:])

    train_idx = rng.permutation(np.concatenate(train_indices))
    test_idx = rng.permutation(np.concatenate(test_indices))

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def split_train_val_test(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.3,
    val_size_from_train: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    try:
        from sklearn.model_selection import train_test_split

        X_train_full, X_test, y_train_full, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            stratify=y,
            random_state=random_state,
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_full,
            y_train_full,
            test_size=val_size_from_train,
            stratify=y_train_full,
            random_state=random_state,
        )
        return X_train, X_val, X_test, y_train, y_val, y_test
    except ModuleNotFoundError:
        X_train_full, X_test, y_train_full, y_test = stratified_train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
        )
        X_train, X_val, y_train, y_val = stratified_train_test_split(
            X_train_full,
            y_train_full,
            test_size=val_size_from_train,
            random_state=random_state,
        )
        return X_train, X_val, X_test, y_train, y_val, y_test


def standardize_features(
    X_train: np.ndarray,
    X_other: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    return (X_train - mean) / std, (X_other - mean) / std, mean, std


def apply_standardization(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (X - mean) / std


def compute_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))


class SingleLayerPerceptron:
    def __init__(self, n_features: int, init_mode: str = "small_random", random_state: int = 42) -> None:
        self.rng = np.random.default_rng(random_state)

        if init_mode == "zero":
            self.weights = np.zeros(n_features, dtype=np.float64)
        elif init_mode == "small_random":
            self.weights = self.rng.normal(loc=0.0, scale=0.05, size=n_features)
        elif init_mode == "large_random":
            self.weights = self.rng.normal(loc=0.0, scale=10.0, size=n_features)
        else:
            raise ValueError(f"Unknown init mode: {init_mode}")

        self.bias = 0.0

    @staticmethod
    def sigmoid(z: np.ndarray) -> np.ndarray:
        z = np.clip(z, -50.0, 50.0)
        return 1.0 / (1.0 + np.exp(-z))

    def forward(self, X: np.ndarray) -> np.ndarray:
        return self.sigmoid(X @ self.weights + self.bias)

    @staticmethod
    def compute_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        y_pred = np.clip(y_pred, EPS, 1.0 - EPS)
        loss = -(y_true * np.log(y_pred) + (1.0 - y_true) * np.log(1.0 - y_pred))
        return float(np.mean(loss))

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int,
        lr: float,
        batch_size: int,
    ) -> dict[str, list[float]]:
        history = {"train_loss": [], "val_loss": []}
        sample_count = X_train.shape[0]

        for _ in range(epochs):
            permutation = self.rng.permutation(sample_count)
            X_shuffled = X_train[permutation]
            y_shuffled = y_train[permutation]

            for start in range(0, sample_count, batch_size):
                stop = start + batch_size
                X_batch = X_shuffled[start:stop]
                y_batch = y_shuffled[start:stop]

                predictions = self.forward(X_batch)
                errors = predictions - y_batch

                grad_w = (X_batch.T @ errors) / len(X_batch)
                grad_b = float(np.mean(errors))

                self.weights -= lr * grad_w
                self.bias -= lr * grad_b

            train_predictions = self.forward(X_train)
            val_predictions = self.forward(X_val)
            history["train_loss"].append(self.compute_loss(y_train, train_predictions))
            history["val_loss"].append(self.compute_loss(y_val, val_predictions))

        return history

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(np.int64)


def train_experiment(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    label: str,
    lr: float = BASE_LR,
    epochs: int = BASE_EPOCHS,
    batch_size: int = BASE_BATCH_SIZE,
    init_mode: str = "small_random",
    seed: int = 42,
) -> ExperimentResult:
    model = SingleLayerPerceptron(
        n_features=X_train.shape[1],
        init_mode=init_mode,
        random_state=seed,
    )
    history = model.fit(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
    )

    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)

    return ExperimentResult(
        label=label,
        history=history,
        train_accuracy=compute_accuracy(y_train.astype(np.int64), train_pred),
        val_accuracy=compute_accuracy(y_val.astype(np.int64), val_pred),
        test_accuracy=compute_accuracy(y_test.astype(np.int64), test_pred),
        final_train_loss=history["train_loss"][-1],
        final_val_loss=history["val_loss"][-1],
        model=model,
    )


def plot_loss_curves(history: dict[str, list[float]], title: str, output_path: Path) -> None:
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history["train_loss"], label="Train loss", linewidth=2.2)
    ax.plot(epochs, history["val_loss"], label="Validation loss", linewidth=2.2)
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Binary cross-entropy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_experiment_histories(results: list[ExperimentResult], title: str, output_path: Path) -> None:
    epochs = np.arange(1, len(results[0].history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)

    for result in results:
        axes[0].plot(epochs, result.history["train_loss"], linewidth=2, label=result.label)
        axes[1].plot(epochs, result.history["val_loss"], linewidth=2, label=result.label)

    axes[0].set_title("Train loss")
    axes[1].set_title("Validation loss")

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Binary cross-entropy")

    handles, labels = axes[1].get_legend_handles_labels()
    fig.suptitle(title, fontsize=14)
    fig.legend(handles, labels, loc="upper center", ncol=min(4, len(labels)), frameon=False)
    fig.subplots_adjust(top=0.8, wspace=0.22)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_decision_boundary(
    model: SingleLayerPerceptron,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    output_path: Path,
) -> None:
    X_all = np.vstack([X_train, X_test])
    x_min, x_max = X_all[:, 0].min() - 1.0, X_all[:, 0].max() + 1.0
    y_min, y_max = X_all[:, 1].min() - 1.0, X_all[:, 1].max() + 1.0

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 350),
        np.linspace(y_min, y_max, 350),
    )
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    probs = model.predict_proba(grid).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(8, 6))
    contour = ax.contourf(xx, yy, probs, levels=np.linspace(0.0, 1.0, 11), cmap="coolwarm", alpha=0.28)
    ax.contour(xx, yy, probs, levels=[0.5], colors="black", linewidths=2)

    ax.scatter(
        X_train[:, 0],
        X_train[:, 1],
        c=y_train,
        cmap="coolwarm",
        marker="o",
        s=48,
        alpha=0.78,
        edgecolors="white",
        linewidths=0.7,
    )
    ax.scatter(
        X_test[:, 0],
        X_test[:, 1],
        c=y_test,
        cmap="coolwarm",
        marker="^",
        s=68,
        alpha=0.95,
        edgecolors="black",
        linewidths=0.7,
    )

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Train points", markerfacecolor="gray", markersize=9),
        Line2D(
            [0],
            [0],
            marker="^",
            color="w",
            label="Test points",
            markerfacecolor="gray",
            markeredgecolor="black",
            markersize=9,
        ),
    ]

    ax.legend(handles=legend_handles, loc="upper right")
    ax.set_title("Decision boundary after training")
    ax.set_xlabel("Feature 1 (standardized)")
    ax.set_ylabel("Feature 2 (standardized)")
    fig.colorbar(contour, ax=ax, label="P(class = 1)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_metrics_csv(results: list[ExperimentResult], output_path: Path, setting_name: str) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                setting_name,
                "train_accuracy",
                "val_accuracy",
                "test_accuracy",
                "final_train_loss",
                "final_val_loss",
            ],
        )
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    setting_name: result.label,
                    "train_accuracy": f"{result.train_accuracy:.4f}",
                    "val_accuracy": f"{result.val_accuracy:.4f}",
                    "test_accuracy": f"{result.test_accuracy:.4f}",
                    "final_train_loss": f"{result.final_train_loss:.6f}",
                    "final_val_loss": f"{result.final_val_loss:.6f}",
                }
            )


def markdown_table(results: list[ExperimentResult], first_column: str) -> str:
    lines = [
        f"| {first_column} | Train accuracy | Val accuracy | Test accuracy | Final train loss | Final val loss |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for result in results:
        lines.append(
            f"| {result.label} | {result.train_accuracy:.4f} | {result.val_accuracy:.4f} | {result.test_accuracy:.4f} | "
            f"{result.final_train_loss:.6f} | {result.final_val_loss:.6f} |"
        )

    return "\n".join(lines)


def build_summary(
    base_result: ExperimentResult,
    lr_results: list[ExperimentResult],
    batch_results: list[ExperimentResult],
    init_results: list[ExperimentResult],
    output_dir: Path,
) -> str:
    best_lr = min(lr_results, key=lambda item: item.final_val_loss)
    slow_lr = max(lr_results, key=lambda item: item.final_val_loss)
    best_batch = max(batch_results, key=lambda item: (item.test_accuracy, -item.final_val_loss))
    worst_init = max(init_results, key=lambda item: item.final_val_loss)
    best_init = min(init_results, key=lambda item: item.final_val_loss)

    init_note = (
        "Инициализация большими весами ожидаемо даёт более тяжёлый старт: сигмоида быстрее насыщается,"
        " а градиенты становятся менее информативными."
        if worst_init.label == "large_random"
        else "Нулевая и малая случайная инициализация в этой однонейронной задаче работают близко, "
        "потому что оптимизация остаётся простой и выпуклой."
    )

    lines = [
        "# Результаты лабораторной работы",
        "",
        "## Что сохранено",
        "- `base_loss.png` — loss на обучающей и валидационной выборках для базового запуска.",
        "- `decision_boundary.png` — разделяющая граница перцептрона.",
        "- `learning_rate_experiment.png`, `batch_size_experiment.png`, `init_experiment.png` — графики экспериментов.",
        "- CSV-файлы с итоговыми метриками для обязательной части и каждого эксперимента.",
        "",
        "## Обязательная часть",
        f"- Accuracy на обучающей выборке: **{base_result.train_accuracy:.4f}**",
        f"- Accuracy на валидационной выборке: **{base_result.val_accuracy:.4f}**",
        f"- Accuracy на тестовой выборке: **{base_result.test_accuracy:.4f}**",
        "",
        markdown_table([base_result], "Run"),
        "",
        "## Эксперимент: скорость обучения",
        markdown_table(lr_results, "Learning rate"),
        "",
        "## Эксперимент: размер батча",
        markdown_table(batch_results, "Batch size"),
        "",
        "## Эксперимент: инициализация",
        markdown_table(init_results, "Initialization"),
        "",
        "## Краткие выводы",
        f"- Среди скоростей обучения лучший final val loss показал `{best_lr.label}`, а самая медленная сходимость наблюдается у `{slow_lr.label}`.",
        f"- По тестовой точности среди batch size лучше всего отработал `{best_batch.label}`.",
        f"- Среди схем инициализации лучший final val loss у `{best_init.label}`. {init_note}",
        "",
        "## Замечание",
        "- Обучение идёт на `train`, кривые loss строятся по `train/val`, а итоговое качество отдельно считается на независимом `test`.",
        "",
        f"Все материалы находятся в папке `{output_dir}`.",
    ]

    return "\n".join(lines)


def save_text_file(output_path: Path, content: str) -> None:
    output_path.write_text(content, encoding="utf-8")


def save_final_report(
    output_path: Path,
    *,
    seed: int,
    epochs: int,
    mean: np.ndarray,
    std: np.ndarray,
    base_result: ExperimentResult,
    lr_results: list[ExperimentResult],
    batch_results: list[ExperimentResult],
    init_results: list[ExperimentResult],
) -> None:
    report = {
        "seed": seed,
        "epochs": epochs,
        "normalization": {
            "mean": mean.tolist(),
            "std": std.tolist(),
        },
        "baseline": {
            "train_accuracy": base_result.train_accuracy,
            "val_accuracy": base_result.val_accuracy,
            "test_accuracy": base_result.test_accuracy,
            "final_train_loss": base_result.final_train_loss,
            "final_val_loss": base_result.final_val_loss,
            "weights": base_result.model.weights.tolist(),
            "bias": float(base_result.model.bias),
        },
        "learning_rate_experiment": [
            {
                "label": result.label,
                "train_accuracy": result.train_accuracy,
                "val_accuracy": result.val_accuracy,
                "test_accuracy": result.test_accuracy,
                "final_train_loss": result.final_train_loss,
                "final_val_loss": result.final_val_loss,
            }
            for result in lr_results
        ],
        "batch_size_experiment": [
            {
                "label": result.label,
                "train_accuracy": result.train_accuracy,
                "val_accuracy": result.val_accuracy,
                "test_accuracy": result.test_accuracy,
                "final_train_loss": result.final_train_loss,
                "final_val_loss": result.final_val_loss,
            }
            for result in batch_results
        ],
        "initialization_experiment": [
            {
                "label": result.label,
                "train_accuracy": result.train_accuracy,
                "val_accuracy": result.val_accuracy,
                "test_accuracy": result.test_accuracy,
                "final_train_loss": result.final_train_loss,
                "final_val_loss": result.final_val_loss,
            }
            for result in init_results
        ],
    }
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Лабораторная работа: однослойный перцептрон")
    parser.add_argument("--output-dir", default="outputs", help="Папка для графиков, таблиц и краткого отчёта.")
    parser.add_argument("--seed", type=int, default=42, help="Начальное зерно генератора случайных чисел.")
    parser.add_argument("--epochs", type=int, default=BASE_EPOCHS, help="Число эпох для базового запуска и экспериментов.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    X, y = generate_dataset(n_samples=500, random_state=args.seed)
    X_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(
        X,
        y,
        random_state=args.seed,
    )
    X_train, X_val, mean, std = standardize_features(X_train, X_val)
    X_test = apply_standardization(X_test, mean, std)

    base_result = train_experiment(
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        label="baseline",
        lr=BASE_LR,
        epochs=args.epochs,
        batch_size=BASE_BATCH_SIZE,
        init_mode="small_random",
        seed=args.seed,
    )

    plot_loss_curves(
        base_result.history,
        title=f"Base training run (lr=0.1, epochs={args.epochs}, batch_size=32)",
        output_path=output_dir / "base_loss.png",
    )
    plot_decision_boundary(
        base_result.model,
        X_train,
        y_train,
        X_test,
        y_test,
        output_path=output_dir / "decision_boundary.png",
    )
    write_metrics_csv([base_result], output_dir / "mandatory_metrics.csv", "run")

    learning_rates = [0.001, 0.01, 0.5, 1.0]
    lr_results = [
        train_experiment(
            X_train,
            y_train,
            X_val,
            y_val,
            X_test,
            y_test,
            label=f"eta={lr}",
            lr=lr,
            epochs=args.epochs,
            batch_size=BASE_BATCH_SIZE,
            init_mode="small_random",
            seed=args.seed,
        )
        for lr in learning_rates
    ]
    plot_experiment_histories(
        lr_results,
        title="Learning rate experiment",
        output_path=output_dir / "learning_rate_experiment.png",
    )
    write_metrics_csv(lr_results, output_dir / "learning_rate_metrics.csv", "learning_rate")

    batch_sizes = [1, 16, 64, 256]
    batch_results = [
        train_experiment(
            X_train,
            y_train,
            X_val,
            y_val,
            X_test,
            y_test,
            label=f"batch={batch_size}",
            lr=BASE_LR,
            epochs=args.epochs,
            batch_size=batch_size,
            init_mode="small_random",
            seed=args.seed,
        )
        for batch_size in batch_sizes
    ]
    plot_experiment_histories(
        batch_results,
        title="Batch size experiment",
        output_path=output_dir / "batch_size_experiment.png",
    )
    write_metrics_csv(batch_results, output_dir / "batch_size_metrics.csv", "batch_size")

    init_modes = ["zero", "small_random", "large_random"]
    init_results = [
        train_experiment(
            X_train,
            y_train,
            X_val,
            y_val,
            X_test,
            y_test,
            label=init_mode,
            lr=BASE_LR,
            epochs=args.epochs,
            batch_size=BASE_BATCH_SIZE,
            init_mode=init_mode,
            seed=args.seed,
        )
        for init_mode in init_modes
    ]
    plot_experiment_histories(
        init_results,
        title="Initialization experiment",
        output_path=output_dir / "init_experiment.png",
    )
    write_metrics_csv(init_results, output_dir / "init_metrics.csv", "initialization")

    summary = build_summary(base_result, lr_results, batch_results, init_results, output_dir)
    save_text_file(output_dir / "report_summary.md", summary)
    save_text_file(
        output_dir / "normalization_stats.txt",
        "Mean: " + np.array2string(mean, precision=6) + "\nStd: " + np.array2string(std, precision=6) + "\n",
    )
    save_final_report(
        output_dir / "final_report.json",
        seed=args.seed,
        epochs=args.epochs,
        mean=mean,
        std=std,
        base_result=base_result,
        lr_results=lr_results,
        batch_results=batch_results,
        init_results=init_results,
    )

    print(f"Artifacts saved to: {output_dir.resolve()}")
    print(f"Data split sizes -> train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}")
    print(
        "Base accuracies -> "
        f"train: {base_result.train_accuracy:.4f}, "
        f"val: {base_result.val_accuracy:.4f}, "
        f"test: {base_result.test_accuracy:.4f}"
    )


if __name__ == "__main__":
    main()
