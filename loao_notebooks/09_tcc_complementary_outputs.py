# ============================================================
# NOTEBOOK 09 - SAIDAS COMPLEMENTARES PARA O TCC
# Nao retreina modelos e nao recalcula valores SHAP.
# ============================================================

import json
import os
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy.stats import wilcoxon


# ============================================================
# CAMINHOS
# ============================================================

_PROJECT_ROOT_ENV = os.environ.get("RAT_EXERCISE_PROJECT_ROOT")
PROJECT_ROOT = (
    Path(_PROJECT_ROOT_ENV).expanduser().resolve()
    if _PROJECT_ROOT_ENV
    else Path.cwd().resolve()
)
for _candidate in [PROJECT_ROOT, PROJECT_ROOT.parent]:
    if (_candidate / "outputs" / "loao").exists():
        PROJECT_ROOT = _candidate
        break

LOAO_ROOT = PROJECT_ROOT / "outputs" / "loao"
ROBUSTNESS_DIR = LOAO_ROOT / "robustness"
MODELS_DIR = LOAO_ROOT / "models"
PYTORCH_DIR = LOAO_ROOT / "pytorch"
SHAP_ROOT = LOAO_ROOT / "shap_images"
OUTPUT_DIR = LOAO_ROOT / "tcc_complementary"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FOLD_METRICS_PATH = ROBUSTNESS_DIR / "corrected_fold_metrics.csv"
CLASSIC_PREDICTIONS_PATH = MODELS_DIR / "outer_fold_predictions.csv"
MLP_PREDICTIONS_PATH = PYTORCH_DIR / "mlp_predictions.csv"

for path, description in [
    (FOLD_METRICS_PATH, "metricas corrigidas do Notebook 07"),
    (CLASSIC_PREDICTIONS_PATH, "predicoes classicas do Notebook 03"),
    (MLP_PREDICTIONS_PATH, "predicoes da MLP do Notebook 05"),
]:
    if not path.exists():
        raise FileNotFoundError(f"Nao foi encontrado {description}: {path}")

print("=" * 70)
print("NOTEBOOK 09 - SAIDAS COMPLEMENTARES PARA O TCC")
print("=" * 70)
print("Raiz do projeto:", PROJECT_ROOT)
print("Este notebook nao realiza treinamento nem recalcula o SHAP.")


# ============================================================
# 1. RESULTADOS POR CAMUNDONGO DOS MODELOS DESTACADOS
# ============================================================

fold_metrics = pd.read_csv(
    FOLD_METRICS_PATH, dtype={"test_mice_id": str}
)

per_animal = fold_metrics[
    (fold_metrics["source"] == "sklearn")
    & (fold_metrics["algorithm"] == "RF")
    & fold_metrics["configuration"].isin([
        "4classes_oversampled", "merge23_oversampled"
    ])
].copy()

per_animal["task"] = per_animal["configuration"].map({
    "4classes_oversampled": "4 classes",
    "merge23_oversampled": "3 classes",
})
per_animal = per_animal[[
    "outer_fold", "test_mice_id", "task", "accuracy",
    "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro"
]].sort_values(["outer_fold", "task"])
per_animal.to_csv(OUTPUT_DIR / "rf_oversampled_metrics_by_animal.csv", index=False)

animal_table = per_animal.pivot(
    index=["outer_fold", "test_mice_id"],
    columns="task",
    values="balanced_accuracy",
).reset_index()
animal_table.columns.name = None
animal_table = animal_table.rename(columns={
    "4 classes": "balanced_accuracy_4classes",
    "3 classes": "balanced_accuracy_3classes",
})
animal_table.to_csv(
    OUTPUT_DIR / "rf_oversampled_balanced_accuracy_by_animal.csv", index=False
)

print("\n" + "=" * 70)
print("RF COM SOBREAMOSTRAGEM - BALANCED ACCURACY POR CAMUNDONGO")
print("=" * 70)
print(animal_table.round(4).to_string(index=False))


# ============================================================
# 2. METRICAS COMPLETAS POR CAMUNDONGO E CLASSES PRESENTES
# ============================================================

classic = pd.read_csv(
    CLASSIC_PREDICTIONS_PATH, dtype={"test_mice_id": str}
)


def detailed_metrics_by_animal(predictions):
    scenario_info = {
        "4classes_oversampled": {
            "task": "4 classes",
            "labels": [0, 1, 2, 3],
            "names": ["warm-up", "moderate", "heavy", "severe"],
        },
        "merge23_oversampled": {
            "task": "3 classes",
            "labels": [0, 1, 2],
            "names": ["warm-up", "moderate", "heavy+severe"],
        },
    }
    rows = []
    selected = predictions[
        (predictions["model"] == "RF")
        & predictions["scenario"].isin(scenario_info)
    ]
    for (fold, mouse, scenario), group in selected.groupby(
        ["outer_fold", "test_mice_id", "scenario"], sort=True
    ):
        info = scenario_info[scenario]
        y_true = group["y_true"].to_numpy(dtype=int)
        y_pred = group["y_pred"].to_numpy(dtype=int)
        present = sorted(np.unique(y_true).tolist())
        recalls = {}
        for label, name in zip(info["labels"], info["names"]):
            support = int(np.sum(y_true == label))
            recalls[f"recall_{name}"] = (
                float(np.sum((y_true == label) & (y_pred == label)) / support)
                if support else np.nan
            )
        present_recalls = [
            recalls[f"recall_{info['names'][label]}"] for label in present
        ]
        precisions, class_f1 = [], []
        for label in present:
            tp = np.sum((y_true == label) & (y_pred == label))
            predicted = np.sum(y_pred == label)
            support = np.sum(y_true == label)
            precision = tp / predicted if predicted else 0.0
            recall = tp / support
            precisions.append(precision)
            class_f1.append(
                2 * precision * recall / (precision + recall)
                if precision + recall else 0.0
            )
        rows.append({
            "outer_fold": int(fold),
            "test_mice_id": str(mouse),
            "task": info["task"],
            "classes_present": ", ".join(info["names"][label] for label in present),
            "balanced_accuracy": float(np.mean(present_recalls)),
            "f1_macro": float(np.mean(class_f1)),
            **recalls,
        })
    return pd.DataFrame(rows).sort_values(["task", "outer_fold"])


detailed_animals = detailed_metrics_by_animal(classic)
detailed_animals.to_csv(
    OUTPUT_DIR / "rf_oversampled_detailed_metrics_by_animal.csv", index=False
)

four_class_animals = detailed_animals[
    detailed_animals["task"] == "4 classes"
].copy()
four_class_animals["severe_present"] = four_class_animals[
    "recall_severe"
].notna()
severe_presence_summary = (
    four_class_animals
    .groupby("severe_present", as_index=False)
    .agg(
        n_animals=("test_mice_id", "nunique"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_std=("balanced_accuracy", "std"),
        f1_macro_mean=("f1_macro", "mean"),
        f1_macro_std=("f1_macro", "std"),
    )
)
severe_presence_summary.to_csv(
    OUTPUT_DIR / "severe_presence_descriptive_summary.csv", index=False
)

print("\n" + "=" * 70)
print("RF COM SOBREAMOSTRAGEM - METRICAS COMPLETAS POR CAMUNDONGO")
print("=" * 70)
print(detailed_animals.round(4).to_string(index=False))
print("\nRESUMO DESCRITIVO - PRESENCA DE SEVERE")
print(severe_presence_summary.round(4).to_string(index=False))


# ============================================================
# 3. PRECISAO E RECALL DAS CLASSES CRITICAS EM TODOS OS MODELOS
# ============================================================

mlp = pd.read_csv(
    MLP_PREDICTIONS_PATH, dtype={"test_mice_id": str}
)


def critical_rows(data, group_columns, source):
    rows = []
    for keys, group in data.groupby(group_columns, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        if source == "sklearn":
            fold, mouse, configuration, algorithm = keys
        else:
            fold, mouse, configuration = keys
            algorithm = "MLP_PyTorch"

        if "merge23" in configuration:
            target_label, class_name = 2, "heavy+severe"
        elif "4classes" in configuration:
            target_label, class_name = 3, "severe"
        else:
            continue

        y_true = group["y_true"].to_numpy(dtype=int)
        y_pred = group["y_pred"].to_numpy(dtype=int)
        support = int(np.sum(y_true == target_label))
        if support == 0:
            continue
        predicted = int(np.sum(y_pred == target_label))
        correct = int(np.sum((y_true == target_label) & (y_pred == target_label)))
        precision = correct / predicted if predicted else 0.0
        recall = correct / support
        f1_value = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
        rows.append({
            "outer_fold": int(fold),
            "test_mice_id": str(mouse),
            "configuration": configuration,
            "algorithm": algorithm,
            "class_name": class_name,
            "precision": precision,
            "recall": recall,
            "f1": f1_value,
            "support": support,
        })
    return pd.DataFrame(rows)


classic_critical = critical_rows(
    classic,
    ["outer_fold", "test_mice_id", "scenario", "model"],
    "sklearn",
)
mlp_critical = critical_rows(
    mlp,
    ["outer_fold", "test_mice_id", "experiment"],
    "pytorch",
)
critical_by_animal = pd.concat(
    [classic_critical, mlp_critical], ignore_index=True
)
critical_by_animal.to_csv(
    OUTPUT_DIR / "critical_class_metrics_by_animal.csv", index=False
)

critical_summary = (
    critical_by_animal
    .groupby(["configuration", "algorithm", "class_name"], as_index=False)
    .agg(
        n_animals=("test_mice_id", "nunique"),
        precision_mean=("precision", "mean"),
        precision_std=("precision", "std"),
        recall_mean=("recall", "mean"),
        recall_std=("recall", "std"),
        f1_mean=("f1", "mean"),
        total_support=("support", "sum"),
    )
    .sort_values(["class_name", "recall_mean"], ascending=[True, False])
)
critical_summary.to_csv(
    OUTPUT_DIR / "critical_class_metrics_all_models.csv", index=False
)

print("\n" + "=" * 70)
print("CLASSES CRITICAS - TODOS OS MODELOS")
print("=" * 70)
print(critical_summary.round(4).to_string(index=False))


# ============================================================
# 4. TESTES PAREADOS DE WILCOXON
# ============================================================


def paired_wilcoxon(frame, configuration_a, algorithm_a,
                    configuration_b, algorithm_b, description):
    left = frame[
        (frame["configuration"] == configuration_a)
        & (frame["algorithm"] == algorithm_a)
    ][["test_mice_id", "balanced_accuracy"]].rename(
        columns={"balanced_accuracy": "metric_a"}
    )
    right = frame[
        (frame["configuration"] == configuration_b)
        & (frame["algorithm"] == algorithm_b)
    ][["test_mice_id", "balanced_accuracy"]].rename(
        columns={"balanced_accuracy": "metric_b"}
    )
    paired = left.merge(right, on="test_mice_id", how="inner")
    differences = paired["metric_a"] - paired["metric_b"]
    if len(paired) < 2 or np.allclose(differences, 0):
        statistic, p_value = np.nan, 1.0
    else:
        statistic, p_value = wilcoxon(
            paired["metric_a"], paired["metric_b"],
            alternative="two-sided", method="auto"
        )
    return {
        "comparison": description,
        "n_animals": len(paired),
        "mean_a": paired["metric_a"].mean(),
        "mean_b": paired["metric_b"].mean(),
        "mean_difference_a_minus_b": differences.mean(),
        "wilcoxon_statistic": statistic,
        "p_value": p_value,
    }


classic_folds = fold_metrics[fold_metrics["source"] == "sklearn"].copy()
tests = []
for configuration in [
    "4classes", "4classes_oversampled", "merge23", "merge23_oversampled"
]:
    for comparison_model in ["LR", "SVM"]:
        tests.append(paired_wilcoxon(
            classic_folds, configuration, "RF",
            configuration, comparison_model,
            f"{configuration}: RF vs {comparison_model}",
        ))

for task in ["4classes", "merge23"]:
    for algorithm in ["LR", "SVM", "RF"]:
        tests.append(paired_wilcoxon(
            classic_folds, f"{task}_oversampled", algorithm,
            task, algorithm,
            f"{task}: {algorithm} oversampled vs original",
        ))

wilcoxon_results = pd.DataFrame(tests)
# Correcao de Holm para as comparacoes multiplas.
order = np.argsort(wilcoxon_results["p_value"].to_numpy())
adjusted = np.empty(len(wilcoxon_results), dtype=float)
running_max = 0.0
for rank, index in enumerate(order):
    value = min(1.0, (len(order) - rank) * wilcoxon_results.loc[index, "p_value"])
    running_max = max(running_max, value)
    adjusted[index] = running_max
wilcoxon_results["p_value_holm"] = adjusted
wilcoxon_results["significant_0_05"] = adjusted < 0.05
wilcoxon_results.to_csv(
    OUTPUT_DIR / "wilcoxon_paired_balanced_accuracy.csv", index=False
)

print("\n" + "=" * 70)
print("WILCOXON PAREADO - BALANCED ACCURACY")
print("=" * 70)
print(wilcoxon_results.round(4).to_string(index=False))


# ============================================================
# 5. NOVAS FIGURAS SHAP COM TODAS AS CLASSES DE SAIDA
# ============================================================


def find_shap_fold():
    candidates = []
    for fold_dir in SHAP_ROOT.glob("fold_*"):
        required = [
            fold_dir / scenario / "shap_values.pkl"
            for scenario in ["4classes", "merge23"]
        ]
        if all(path.exists() for path in required):
            candidates.append(fold_dir)
    if not candidates:
        raise FileNotFoundError(
            "Nao foram encontrados valores SHAP completos. "
            "Execute o Notebook 06 para 4classes e merge23."
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)


def plot_all_outputs(scenario_dir, scenario):
    names = (
        ["warm-up", "moderate", "heavy", "severe"]
        if scenario == "4classes"
        else ["warm-up", "moderate", "heavy+severe"]
    )
    with open(scenario_dir / "shap_values.pkl", "rb") as file:
        explanation = pickle.load(file)
    config_path = scenario_dir / "shap_config.json"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as file:
            shap_config = json.load(file)
        max_evals = int(shap_config.get("max_evals", 0))
        print(f"{scenario}: SHAP existente calculado com max_evals={max_evals}")
        if max_evals < 8000:
            print(
                "AVISO: os valores SHAP foram calculados com menos de 8000 "
                "avaliacoes. Para obter regioes menores de verdade, recalcule "
                "o Notebook 06 com MAX_EVALS=8000 e SKIP_IF_EXISTS=False."
            )
    selected = pd.read_csv(scenario_dir / "selected_correct_incorrect.csv")
    values = np.asarray(explanation.values)
    images = np.asarray(explanation.data)
    if values.ndim != 5 or values.shape[-1] != len(names):
        raise ValueError(f"Formato SHAP inesperado: {values.shape}")
    if len(selected) != len(images):
        raise ValueError("Numero de imagens diferente do arquivo de selecao.")

    heatmaps = values.sum(axis=3)
    limit = float(np.percentile(np.abs(heatmaps), 99))
    if not np.isfinite(limit) or limit == 0:
        limit = 1.0

    rows, columns = len(images), len(names) + 1
    fig, axes = plt.subplots(
        rows, columns,
        figsize=(2.35 * columns, 2.35 * rows),
        constrained_layout=True,
    )
    axes = np.asarray(axes).reshape(rows, columns)
    for row_index in range(rows):
        row = selected.iloc[row_index]
        true_label = int(row["label"])
        pred_label = int(row["pred_label"])
        correct_value = row["correct"]
        is_correct = (
            bool(correct_value)
            if isinstance(correct_value, (bool, np.bool_))
            else str(correct_value).strip().lower() == "true"
        )
        result = "ACERTO" if is_correct else "ERRO"

        axes[row_index, 0].imshow(images[row_index])
        axes[row_index, 0].set_title(
            f"{result}\nreal: {names[true_label]}\npredita: {names[pred_label]}",
            fontsize=9,
        )
        axes[row_index, 0].axis("off")

        for output_index, output_name in enumerate(names):
            axis = axes[row_index, output_index + 1]
            axis.imshow(images[row_index], alpha=0.28)
            axis.imshow(
                heatmaps[row_index, :, :, output_index],
                cmap="bwr", vmin=-limit, vmax=limit,
                alpha=0.78, interpolation="bilinear",
            )
            axis.set_title(f"SHAP: {output_name}", fontsize=9)
            axis.axis("off")

    colorbar = fig.colorbar(
        ScalarMappable(norm=Normalize(-limit, limit), cmap="bwr"),
        ax=axes, orientation="horizontal", fraction=0.018, pad=0.015,
    )
    colorbar.set_label(
        "Valor SHAP (vermelho aumenta; azul reduz a probabilidade)"
    )
    fig.suptitle(
        f"SHAP da LR - {len(names)} classes - mapas para todas as saidas",
        fontsize=13,
    )
    output_path = OUTPUT_DIR / f"shap_{len(names)}classes_all_outputs_tcc.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    return output_path


shap_fold = find_shap_fold()
print("\nValores SHAP carregados de:", shap_fold)
shap_outputs = []
for scenario in ["merge23", "4classes"]:
    shap_outputs.append(plot_all_outputs(shap_fold / scenario, scenario))

print("\n" + "=" * 70)
print("NOTEBOOK 09 FINALIZADO")
print("=" * 70)
print("Arquivos salvos em:", OUTPUT_DIR)
for path in shap_outputs:
    print("-", path.name)
print("- rf_oversampled_metrics_by_animal.csv")
print("- rf_oversampled_balanced_accuracy_by_animal.csv")
print("- rf_oversampled_detailed_metrics_by_animal.csv")
print("- severe_presence_descriptive_summary.csv")
print("- critical_class_metrics_by_animal.csv")
print("- critical_class_metrics_all_models.csv")
print("- wilcoxon_paired_balanced_accuracy.csv")
