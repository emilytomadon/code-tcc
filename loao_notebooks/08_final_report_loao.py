# ============================================================
# NOTEBOOK 08 - RELATORIO FINAL LOAO
# Consolida resultados; nao treina nenhum modelo.
# ============================================================

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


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
    if (_candidate / "data").exists() or (_candidate / "outputs").exists():
        PROJECT_ROOT = _candidate
        break


def project_path(*parts):
    return str(PROJECT_ROOT.joinpath(*parts))


def ensure_exists(path, description):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{description} nao encontrado: {path}\n"
            "Execute primeiro os Notebooks 03, 04, 05 e 07 LOAO."
        )


LOAO_ROOT = project_path("outputs", "loao")
CLASSIC_DIR = os.path.join(LOAO_ROOT, "models")
MLP_DIR = os.path.join(LOAO_ROOT, "pytorch")
ROBUSTNESS_DIR = os.path.join(LOAO_ROOT, "robustness")
SHAP_DIR = os.path.join(LOAO_ROOT, "shap_images")

CLASSIC_PREDICTIONS_PATH = os.path.join(
    CLASSIC_DIR, "outer_fold_predictions.csv"
)
CLASSIC_CLASS_METRICS_PATH = os.path.join(
    CLASSIC_DIR, "outer_fold_class_metrics.csv"
)
MLP_PREDICTIONS_PATH = os.path.join(MLP_DIR, "mlp_predictions.csv")
MLP_CLASS_METRICS_PATH = os.path.join(MLP_DIR, "mlp_class_metrics.csv")
BOOTSTRAP_CI_PATH = os.path.join(
    ROBUSTNESS_DIR, "bootstrap_animal_ci.csv"
)
CORRECTED_RESULTS_PATH = os.path.join(
    ROBUSTNESS_DIR, "corrected_fold_metrics.csv"
)

OUTPUT_DIR = os.path.join(LOAO_ROOT, "report")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures_for_tcc")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

for path, description in [
    (CLASSIC_PREDICTIONS_PATH, "Predicoes classicas LOAO"),
    (CLASSIC_CLASS_METRICS_PATH, "Metricas classicas por classe"),
    (MLP_PREDICTIONS_PATH, "Predicoes MLP LOAO"),
    (MLP_CLASS_METRICS_PATH, "Metricas MLP por classe"),
    (BOOTSTRAP_CI_PATH, "Intervalos de confianca do Notebook 07"),
    (CORRECTED_RESULTS_PATH, "Metricas corrigidas do Notebook 07"),
]:
    ensure_exists(path, description)

SHOW_PLOTS = False
EXPECTED_ANIMALS = 11
METRICS = [
    "accuracy",
    "balanced_accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
]
TASK_INFO = {
    "4classes": {
        "title": "Quatro classes",
        "labels": [0, 1, 2, 3],
        "class_names": ["warm-up", "moderate", "heavy", "severe"],
    },
    "3classes": {
        "title": "Tres classes",
        "labels": [0, 1, 2],
        "class_names": ["warm-up", "moderate", "heavy+severe"],
    },
}


# ============================================================
# CARREGAMENTO E VALIDACAO
# ============================================================

print("=" * 70)
print("NOTEBOOK 08 - RELATORIO FINAL LOAO")
print("=" * 70)
print("Raiz do projeto:", PROJECT_ROOT)

classic_predictions = pd.read_csv(
    CLASSIC_PREDICTIONS_PATH, dtype={"test_mice_id": str}
)
classic_classes = pd.read_csv(
    CLASSIC_CLASS_METRICS_PATH, dtype={"test_mice_id": str}
)
mlp_predictions = pd.read_csv(
    MLP_PREDICTIONS_PATH, dtype={"test_mice_id": str}
)
mlp_classes = pd.read_csv(
    MLP_CLASS_METRICS_PATH, dtype={"test_mice_id": str}
)
bootstrap_ci = pd.read_csv(BOOTSTRAP_CI_PATH)
all_results = pd.read_csv(
    CORRECTED_RESULTS_PATH, dtype={"test_mice_id": str}
)
all_results["task"] = np.where(
    all_results["configuration"].str.contains("merge23"),
    "3classes",
    "4classes",
)

completion = all_results.groupby(
    ["source", "configuration", "algorithm"]
).agg(
    folds=("outer_fold", "nunique"),
    animals=("test_mice_id", "nunique"),
)
if not (
    (completion["folds"] == EXPECTED_ANIMALS)
    & (completion["animals"] == EXPECTED_ANIMALS)
).all():
    print(completion.to_string())
    raise RuntimeError("Existem configuracoes com menos de 11 ratos.")

print(f"Ratos avaliados em cada configuracao: {EXPECTED_ANIMALS}")
print(f"Configuracoes consolidadas: {len(completion)}")
print("Metricas corrigidas para as classes presentes em cada rato.")


# ============================================================
# RANKING SEPARADO POR PROBLEMA
# ============================================================

metric_aggregations = {}
for metric in METRICS:
    metric_aggregations[f"{metric}_mean"] = (metric, "mean")
    metric_aggregations[f"{metric}_std"] = (metric, "std")

ranking = (
    all_results.groupby(
        ["task", "source", "configuration", "algorithm"],
        as_index=False,
    )
    .agg(**metric_aggregations)
)

balanced_ci = bootstrap_ci[
    bootstrap_ci["metric"] == "balanced_accuracy"
][[
    "source",
    "configuration",
    "algorithm",
    "ci95_low",
    "ci95_high",
]]
ranking = ranking.merge(
    balanced_ci,
    on=["source", "configuration", "algorithm"],
    how="left",
    validate="1:1",
)
ranking = ranking.sort_values(
    ["task", "balanced_accuracy_mean"],
    ascending=[True, False],
).reset_index(drop=True)
ranking.to_csv(os.path.join(OUTPUT_DIR, "final_ranking_loao.csv"), index=False)

best_by_task = (
    ranking.sort_values("balanced_accuracy_mean", ascending=False)
    .groupby("task", as_index=False)
    .head(1)
    .sort_values("task", ascending=False)
    .reset_index(drop=True)
)
best_by_task.to_csv(
    os.path.join(OUTPUT_DIR, "best_configuration_by_task.csv"), index=False
)

print("\n" + "=" * 70)
print("RANKING LOAO - PROBLEMAS DE 4 E 3 CLASSES SEPARADOS")
print("=" * 70)
display_columns = [
    "task",
    "configuration",
    "algorithm",
    "balanced_accuracy_mean",
    "balanced_accuracy_std",
    "ci95_low",
    "ci95_high",
    "precision_macro_mean",
    "recall_macro_mean",
    "f1_macro_mean",
]
for task in ["4classes", "3classes"]:
    print(f"\n{TASK_INFO[task]['title']}:")
    print(
        ranking[ranking["task"] == task][display_columns]
        .round(4)
        .to_string(index=False)
    )


# ============================================================
# PREDICOES E MATRIZES DOS MELHORES RESULTADOS
# ============================================================

def predictions_for_result(row):
    if row.source == "sklearn":
        return classic_predictions[
            (classic_predictions["scenario"] == row.configuration)
            & (classic_predictions["model"] == row.algorithm)
        ].copy()
    return mlp_predictions[
        mlp_predictions["experiment"] == row.configuration
    ].copy()


def normalize_rows(matrix):
    totals = matrix.sum(axis=1, keepdims=True)
    return np.divide(
        matrix,
        totals,
        out=np.full_like(matrix, np.nan, dtype=float),
        where=totals != 0,
    )


confusion_rows = []
matrix_data = {}
for row in best_by_task.itertuples(index=False):
    task_cfg = TASK_INFO[row.task]
    labels = task_cfg["labels"]
    predictions = predictions_for_result(row)
    if predictions["outer_fold"].nunique() != EXPECTED_ANIMALS:
        raise RuntimeError(
            f"Predicoes incompletas para {row.configuration} | {row.algorithm}."
        )

    pooled = confusion_matrix(
        predictions["y_true"], predictions["y_pred"], labels=labels
    )
    matrices_by_animal = []
    for _, animal_predictions in predictions.groupby("outer_fold"):
        animal_matrix = confusion_matrix(
            animal_predictions["y_true"],
            animal_predictions["y_pred"],
            labels=labels,
        )
        matrices_by_animal.append(normalize_rows(animal_matrix))
    # Classes ausentes em um rato nao entram como zeros na media.
    mean_animal_normalized = np.nanmean(matrices_by_animal, axis=0)
    matrix_data[row.task] = {
        "row": row,
        "pooled": pooled,
        "mean_animal_normalized": mean_animal_normalized,
    }

    for true_index, true_name in enumerate(task_cfg["class_names"]):
        for predicted_index, predicted_name in enumerate(
            task_cfg["class_names"]
        ):
            confusion_rows.append({
                "task": row.task,
                "configuration": row.configuration,
                "algorithm": row.algorithm,
                "true_class": true_name,
                "predicted_class": predicted_name,
                "pooled_count": int(pooled[true_index, predicted_index]),
                "mean_animal_proportion": float(
                    mean_animal_normalized[true_index, predicted_index]
                ),
            })

pd.DataFrame(confusion_rows).to_csv(
    os.path.join(OUTPUT_DIR, "best_models_confusion_values.csv"),
    index=False,
)

fig, axes = plt.subplots(2, 2, figsize=(14, 12))
for row_index, task in enumerate(["4classes", "3classes"]):
    data = matrix_data[task]
    selected = data["row"]
    class_names = TASK_INFO[task]["class_names"]
    short_title = f"{selected.algorithm} | {selected.configuration}"

    ConfusionMatrixDisplay(
        data["mean_animal_normalized"], display_labels=class_names
    ).plot(
        ax=axes[row_index, 0],
        cmap="Blues",
        colorbar=False,
        values_format=".2f",
    )
    axes[row_index, 0].set_title(
        f"{TASK_INFO[task]['title']} - {short_title}\n"
        "Media normalizada entre ratos"
    )

    ConfusionMatrixDisplay(
        data["pooled"], display_labels=class_names
    ).plot(
        ax=axes[row_index, 1],
        cmap="Blues",
        colorbar=False,
        values_format="d",
    )
    axes[row_index, 1].set_title(
        f"{TASK_INFO[task]['title']} - {short_title}\n"
        "Valores absolutos agrupados"
    )
    for ax in axes[row_index]:
        ax.tick_params(axis="x", rotation=25)

fig.suptitle("Matrizes de confusao dos melhores resultados LOAO")
fig.tight_layout()
confusion_figure_path = os.path.join(
    FIGURES_DIR, "best_models_confusion_matrices.png"
)
fig.savefig(confusion_figure_path, dpi=300, bbox_inches="tight")
if SHOW_PLOTS:
    plt.show()
else:
    plt.close(fig)


# ============================================================
# METRICAS POR CLASSE DOS MELHORES RESULTADOS
# ============================================================

classic_class_standard = classic_classes.copy()
classic_class_standard["source"] = "sklearn"
classic_class_standard["configuration"] = classic_class_standard["scenario"]
classic_class_standard["algorithm"] = classic_class_standard["model"]

mlp_class_standard = mlp_classes.copy()
mlp_class_standard["source"] = "pytorch"
mlp_class_standard["configuration"] = mlp_class_standard["experiment"]
mlp_class_standard["algorithm"] = "MLP_PyTorch"

class_columns = [
    "source",
    "configuration",
    "algorithm",
    "class_id",
    "class_name",
    "precision",
    "recall",
    "f1_score",
    "support",
]
all_class_metrics = pd.concat(
    [
        classic_class_standard[class_columns],
        mlp_class_standard[class_columns],
    ],
    ignore_index=True,
)

selected_class_parts = []
for row in best_by_task.itertuples(index=False):
    subset = all_class_metrics[
        (all_class_metrics["source"] == row.source)
        & (all_class_metrics["configuration"] == row.configuration)
        & (all_class_metrics["algorithm"] == row.algorithm)
    ].copy()
    subset["task"] = row.task
    selected_class_parts.append(subset)

selected_classes = pd.concat(selected_class_parts, ignore_index=True)
# Uma classe sem amostras no rato nao deve reduzir artificialmente a media.
selected_classes = selected_classes[selected_classes["support"] > 0].copy()
class_summary = (
    selected_classes.groupby(
        ["task", "configuration", "algorithm", "class_id", "class_name"],
        as_index=False,
    )
    .agg(
        precision_mean=("precision", "mean"),
        precision_std=("precision", "std"),
        recall_mean=("recall", "mean"),
        recall_std=("recall", "std"),
        f1_mean=("f1_score", "mean"),
        f1_std=("f1_score", "std"),
        support_total=("support", "sum"),
    )
)
class_summary.to_csv(
    os.path.join(OUTPUT_DIR, "best_models_class_metrics.csv"), index=False
)

print("\n" + "=" * 70)
print("METRICAS POR CLASSE DOS MELHORES RESULTADOS")
print("=" * 70)
print(class_summary.round(4).to_string(index=False))


# ============================================================
# GRAFICO DE METRICAS DOS DOIS MELHORES RESULTADOS
# ============================================================

metric_titles = {
    "balanced_accuracy": "Balanced accuracy",
    "precision_macro": "Precisao macro",
    "recall_macro": "Recall macro",
    "f1_macro": "F1 macro",
}
x = np.arange(len(metric_titles))
width = 0.34
fig, ax = plt.subplots(figsize=(10, 6))

for index, row in enumerate(best_by_task.itertuples(index=False)):
    means = [getattr(row, f"{metric}_mean") for metric in metric_titles]
    stds = [getattr(row, f"{metric}_std") for metric in metric_titles]
    positions = x + (index - 0.5) * width
    ax.bar(
        positions,
        means,
        width,
        yerr=stds,
        capsize=4,
        label=f"{TASK_INFO[row.task]['title']}: "
        f"{row.algorithm} | {row.configuration}",
    )

ax.set_xticks(x)
ax.set_xticklabels(metric_titles.values())
ax.set_ylim(0, 1)
ax.set_ylabel("Media entre os 11 ratos")
ax.set_title("Melhores resultados LOAO: media e desvio entre ratos")
ax.grid(axis="y", alpha=0.2)
ax.legend()
fig.tight_layout()
metrics_figure_path = os.path.join(
    FIGURES_DIR, "best_models_metrics.png"
)
fig.savefig(metrics_figure_path, dpi=300, bbox_inches="tight")
if SHOW_PLOTS:
    plt.show()
else:
    plt.close(fig)


# ============================================================
# RESUMO FINAL PARA O TCC
# ============================================================

summary_rows = []
report_lines = [
    "RESUMO FINAL DOS RESULTADOS LOAO",
    "",
    "Validacao:",
    "- 11 folds externos leave-one-animal-out.",
    "- Cada rato foi usado exatamente uma vez como teste.",
    "- As medias principais atribuem o mesmo peso a cada rato.",
    "- Os intervalos de confianca foram obtidos por bootstrap dos ratos.",
    "",
]

for row in best_by_task.itertuples(index=False):
    summary_rows.append({
        "task": row.task,
        "configuration": row.configuration,
        "algorithm": row.algorithm,
        "balanced_accuracy_mean": row.balanced_accuracy_mean,
        "balanced_accuracy_std": row.balanced_accuracy_std,
        "balanced_accuracy_ci95_low": row.ci95_low,
        "balanced_accuracy_ci95_high": row.ci95_high,
        "precision_macro_mean": row.precision_macro_mean,
        "recall_macro_mean": row.recall_macro_mean,
        "f1_macro_mean": row.f1_macro_mean,
    })
    report_lines.extend([
        f"Melhor resultado observado - {TASK_INFO[row.task]['title']}:",
        f"- Modelo/configuracao: {row.algorithm} | {row.configuration}",
        f"- Balanced accuracy: {row.balanced_accuracy_mean:.4f} "
        f"+/- {row.balanced_accuracy_std:.4f}",
        f"- IC 95% bootstrap: [{row.ci95_low:.4f}; {row.ci95_high:.4f}]",
        f"- Precisao macro: {row.precision_macro_mean:.4f}",
        f"- Recall macro: {row.recall_macro_mean:.4f}",
        f"- F1 macro: {row.f1_macro_mean:.4f}",
        "",
    ])

shap_figures = (
    list(Path(SHAP_DIR).rglob("shap_predicted_class.png"))
    if os.path.isdir(SHAP_DIR)
    else []
)
report_lines.extend([
    "Interpretabilidade:",
    f"- Figuras SHAP encontradas: {len(shap_figures)}.",
    "- O SHAP interpreta especificamente o pipeline ResNet-50 + LR.",
    "- As cores representam contribuicao para a probabilidade da classe, "
    "nao temperatura fisica.",
    "",
    "Observacao:",
    "- Os problemas de tres e quatro classes foram analisados separadamente.",
    "- O ranking identifica o melhor resultado observado; os intervalos de "
    "confianca devem ser considerados ao discutir diferencas entre modelos.",
])

final_summary = pd.DataFrame(summary_rows)
final_summary.to_csv(
    os.path.join(OUTPUT_DIR, "final_summary_table.csv"), index=False
)
report_text = "\n".join(report_lines)
with open(
    os.path.join(OUTPUT_DIR, "final_report.txt"),
    "w",
    encoding="utf-8",
) as file:
    file.write(report_text + "\n")

print("\n" + "=" * 70)
print("RESUMO FINAL")
print("=" * 70)
print(final_summary.round(4).to_string(index=False))
print("\n" + report_text)

print("\n" + "=" * 70)
print("NOTEBOOK 08 FINALIZADO")
print("=" * 70)
print("Arquivos salvos em:", OUTPUT_DIR)
print("- final_ranking_loao.csv")
print("- best_configuration_by_task.csv")
print("- best_models_class_metrics.csv")
print("- best_models_confusion_values.csv")
print("- final_summary_table.csv")
print("- final_report.txt")
print("- figures_for_tcc/best_models_confusion_matrices.png")
print("- figures_for_tcc/best_models_metrics.png")
