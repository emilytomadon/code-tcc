# ============================================================
# NOTEBOOK 04 - AVALIACAO QUANTITATIVA LOAO
# Resultados dos 11 ratos com peso igual por animal
# ============================================================

import json
import os
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
)


# ============================================================
# CAMINHOS E CONFIGURACAO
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
            "Aguarde o Notebook 03 LOAO terminar."
        )


MODELS_DIR = project_path("outputs", "loao", "models")
SPLITS_DIR = project_path("outputs", "loao", "splits")
OUTPUT_DIR = project_path("outputs", "loao", "evaluation")
CM_DIR = os.path.join(OUTPUT_DIR, "confusion_matrices")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CM_DIR, exist_ok=True)

FOLD_RESULTS_PATH = os.path.join(MODELS_DIR, "outer_fold_results.csv")
SUMMARY_PATH = os.path.join(MODELS_DIR, "loao_summary.csv")
CLASS_METRICS_PATH = os.path.join(
    MODELS_DIR, "outer_fold_class_metrics.csv"
)
PREDICTIONS_PATH = os.path.join(MODELS_DIR, "outer_fold_predictions.csv")
SEARCH_PATH = os.path.join(MODELS_DIR, "hyperparameters_by_fold.csv")
INNER_FOLDS_PATH = os.path.join(MODELS_DIR, "inner_group_fold_check.csv")
ASSIGNMENTS_PATH = os.path.join(SPLITS_DIR, "loao_fold_assignments.csv")

for path, description in [
    (FOLD_RESULTS_PATH, "Resultados por rato"),
    (SUMMARY_PATH, "Resumo LOAO"),
    (CLASS_METRICS_PATH, "Metricas por classe"),
    (PREDICTIONS_PATH, "Predicoes por imagem"),
    (SEARCH_PATH, "Resultados do Grid Search"),
    (INNER_FOLDS_PATH, "Verificacao dos folds internos"),
    (ASSIGNMENTS_PATH, "Definicao dos folds externos"),
]:
    ensure_exists(path, description)

SHOW_PLOTS = False
MODEL_ORDER = ["LR", "SVM", "RF"]
SCENARIO_CONFIG = {
    "4classes": {
        "labels": [0, 1, 2, 3],
        "names": ["warm-up", "moderate", "heavy", "severe"],
        "title": "4 classes",
    },
    "4classes_oversampled": {
        "labels": [0, 1, 2, 3],
        "names": ["warm-up", "moderate", "heavy", "severe"],
        "title": "4 classes + oversampling",
    },
    "merge23": {
        "labels": [0, 1, 2],
        "names": ["warm-up", "moderate", "heavy+severe"],
        "title": "3 classes (heavy+severe)",
    },
    "merge23_oversampled": {
        "labels": [0, 1, 2],
        "names": ["warm-up", "moderate", "heavy+severe"],
        "title": "3 classes + oversampling",
    },
}


# ============================================================
# CARREGAMENTO E VALIDACAO
# ============================================================

print("=" * 70)
print("NOTEBOOK 04 - AVALIACAO QUANTITATIVA LOAO")
print("=" * 70)
print("Raiz do projeto:", PROJECT_ROOT)

fold_results = pd.read_csv(FOLD_RESULTS_PATH, dtype={"test_mice_id": str})
loao_summary = pd.read_csv(SUMMARY_PATH)
class_metrics = pd.read_csv(
    CLASS_METRICS_PATH, dtype={"test_mice_id": str}
)
predictions = pd.read_csv(
    PREDICTIONS_PATH, dtype={"test_mice_id": str}
)
search_results = pd.read_csv(SEARCH_PATH, dtype={"test_mice_id": str})
inner_folds = pd.read_csv(INNER_FOLDS_PATH)
assignments = pd.read_csv(ASSIGNMENTS_PATH, dtype={"test_mice_id": str})

expected_models = set(MODEL_ORDER)
expected_scenarios = set(SCENARIO_CONFIG)
num_outer_folds = len(assignments)

if set(fold_results["model"]) != expected_models:
    raise RuntimeError("Os resultados nao possuem exatamente LR, SVM e RF.")
if set(fold_results["scenario"]) != expected_scenarios:
    raise RuntimeError("Os quatro cenarios esperados nao foram encontrados.")
if int(inner_folds["mice_overlap"].sum()) != 0:
    raise RuntimeError("Foi detectada sobreposicao de ratos nos folds internos.")

counts = fold_results.groupby(["scenario", "model"])["outer_fold"].nunique()
if not (counts == num_outer_folds).all():
    raise RuntimeError(
        "Alguma combinacao de cenario e modelo nao possui todos os folds."
    )

test_mouse_counts = (
    fold_results[["outer_fold", "test_mice_id"]]
    .drop_duplicates()
    ["test_mice_id"]
    .value_counts()
)
if not (test_mouse_counts == 1).all():
    raise RuntimeError("Algum rato nao foi usado exatamente uma vez como teste.")

print(f"Folds externos completos: {num_outer_folds}")
print("Modelos:", ", ".join(MODEL_ORDER))
print("Cenarios:", ", ".join(SCENARIO_CONFIG))
print("Sobreposicao de ratos nos folds internos: 0")


# ============================================================
# RESUMO PRINCIPAL: MEDIA E DESVIO ENTRE RATOS
# ============================================================

summary_columns = [
    "scenario",
    "model",
    "accuracy_mean",
    "accuracy_std",
    "balanced_accuracy_mean",
    "balanced_accuracy_std",
    "precision_macro_mean",
    "precision_macro_std",
    "recall_macro_mean",
    "recall_macro_std",
    "f1_macro_mean",
    "f1_macro_std",
]
summary_display = loao_summary[summary_columns].copy()
summary_display["model_order"] = summary_display["model"].map(
    {name: index for index, name in enumerate(MODEL_ORDER)}
)
summary_display = summary_display.sort_values(
    ["scenario", "balanced_accuracy_mean"], ascending=[True, False]
).drop(columns="model_order")

print("\n" + "=" * 70)
print("RESULTADOS LOAO - MEDIA +/- DESVIO ENTRE OS 11 RATOS")
print("=" * 70)
print(summary_display.round(4).to_string(index=False))

summary_display.to_csv(
    os.path.join(OUTPUT_DIR, "loao_metrics_summary.csv"), index=False
)

best_by_scenario = (
    summary_display.sort_values(
        "balanced_accuracy_mean", ascending=False
    )
    .groupby("scenario", as_index=False)
    .head(1)
    .sort_values("scenario")
    .reset_index(drop=True)
)
best_by_scenario.to_csv(
    os.path.join(OUTPUT_DIR, "best_model_by_scenario.csv"), index=False
)

print("\n" + "=" * 70)
print("MELHOR MODELO EM CADA CENARIO")
print("=" * 70)
print(
    best_by_scenario[[
        "scenario",
        "model",
        "balanced_accuracy_mean",
        "balanced_accuracy_std",
        "precision_macro_mean",
        "recall_macro_mean",
        "f1_macro_mean",
    ]].round(4).to_string(index=False)
)


# ============================================================
# METRICAS POR CLASSE
# ============================================================

class_summary = (
    class_metrics.groupby(
        ["scenario", "model", "class_id", "class_name"], as_index=False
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
    os.path.join(OUTPUT_DIR, "class_metrics_summary.csv"), index=False
)

intensity_focus = class_summary[
    class_summary["class_name"].isin(["heavy", "severe", "heavy+severe"])
].copy()
intensity_focus.to_csv(
    os.path.join(OUTPUT_DIR, "heavy_severe_metrics_summary.csv"),
    index=False,
)

print("\n" + "=" * 70)
print("HEAVY, SEVERE E HEAVY+SEVERE - MEDIA ENTRE RATOS")
print("=" * 70)
print(intensity_focus.round(4).to_string(index=False))


# ============================================================
# FREQUENCIA DOS HIPERPARAMETROS SELECIONADOS
# ============================================================

def canonical_params(value):
    parsed = json.loads(value)
    return json.dumps(parsed, sort_keys=True, ensure_ascii=False)


search_results["best_params_canonical"] = search_results["best_params"].map(
    canonical_params
)
parameter_frequency = (
    search_results.groupby(
        ["scenario", "model", "best_params_canonical"]
    )
    .size()
    .reset_index(name="selected_folds")
    .sort_values(
        ["scenario", "model", "selected_folds"],
        ascending=[True, True, False],
    )
)
parameter_frequency.to_csv(
    os.path.join(OUTPUT_DIR, "hyperparameter_selection_frequency.csv"),
    index=False,
)


# ============================================================
# GRAFICOS DE METRICAS: MEDIA +/- DESVIO
# ============================================================

metrics_to_plot = [
    ("balanced_accuracy", "Balanced Accuracy"),
    ("precision_macro", "Precisao Macro"),
    ("recall_macro", "Recall Macro"),
    ("f1_macro", "F1 Macro"),
]
colors = {"LR": "#3976a8", "SVM": "#db7c26", "RF": "#4b9560"}

fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharey=True)
x = np.arange(len(SCENARIO_CONFIG))
bar_width = 0.24

for ax, (metric, title) in zip(axes.ravel(), metrics_to_plot):
    for model_index, model_name in enumerate(MODEL_ORDER):
        model_rows = (
            loao_summary[loao_summary["model"] == model_name]
            .set_index("scenario")
            .reindex(SCENARIO_CONFIG.keys())
        )
        positions = x + (model_index - 1) * bar_width
        ax.bar(
            positions,
            model_rows[f"{metric}_mean"],
            width=bar_width,
            yerr=model_rows[f"{metric}_std"],
            capsize=3,
            label=model_name,
            color=colors[model_name],
        )
    ax.set_title(title)
    ax.set_ylim(0, 1)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [SCENARIO_CONFIG[name]["title"] for name in SCENARIO_CONFIG],
        rotation=20,
        ha="right",
    )
    ax.grid(axis="y", alpha=0.2)

axes[0, 0].legend(title="Modelo")
fig.suptitle("Desempenho LOAO: media e desvio-padrao entre animais")
fig.tight_layout()
metrics_plot_path = os.path.join(OUTPUT_DIR, "loao_metrics_comparison.png")
fig.savefig(metrics_plot_path, dpi=300, bbox_inches="tight")
if SHOW_PLOTS:
    plt.show()
else:
    plt.close(fig)


# ============================================================
# MATRIZES DE CONFUSAO
# A principal e a media das matrizes normalizadas de cada rato.
# ============================================================

def normalize_confusion(cm):
    row_totals = cm.sum(axis=1, keepdims=True)
    return np.divide(
        cm,
        row_totals,
        out=np.zeros_like(cm, dtype=float),
        where=row_totals != 0,
    )


def save_confusion_figure(cm, class_names, title, path, values_format):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
        values_format=values_format,
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig)


confusion_data = {}
pooled_reports_path = os.path.join(
    OUTPUT_DIR, "classification_reports_pooled.txt"
)

with open(pooled_reports_path, "w", encoding="utf-8") as report_file:
    for scenario, scenario_cfg in SCENARIO_CONFIG.items():
        labels = scenario_cfg["labels"]
        class_names = scenario_cfg["names"]
        for model_name in MODEL_ORDER:
            subset = predictions[
                (predictions["scenario"] == scenario)
                & (predictions["model"] == model_name)
            ]
            pooled_cm = confusion_matrix(
                subset["y_true"], subset["y_pred"], labels=labels
            )
            pooled_normalized = normalize_confusion(pooled_cm)

            animal_normalized = []
            for _, animal_subset in subset.groupby("outer_fold"):
                animal_cm = confusion_matrix(
                    animal_subset["y_true"],
                    animal_subset["y_pred"],
                    labels=labels,
                )
                animal_normalized.append(normalize_confusion(animal_cm))
            mean_animal_normalized = np.mean(animal_normalized, axis=0)

            key = (scenario, model_name)
            confusion_data[key] = {
                "pooled_absolute": pooled_cm,
                "pooled_normalized": pooled_normalized,
                "mean_animal_normalized": mean_animal_normalized,
            }

            safe_name = f"{scenario}_{model_name}".replace(" ", "_")
            save_confusion_figure(
                mean_animal_normalized,
                class_names,
                f"{model_name} - {scenario}\nMedia normalizada entre os ratos",
                os.path.join(CM_DIR, f"cm_mean_animal_{safe_name}.png"),
                ".2f",
            )
            save_confusion_figure(
                pooled_cm,
                class_names,
                f"{model_name} - {scenario}\nValores absolutos agrupados",
                os.path.join(CM_DIR, f"cm_pooled_absolute_{safe_name}.png"),
                "d",
            )

            report_file.write("\n" + "=" * 70 + "\n")
            report_file.write(f"SCENARIO: {scenario} | MODEL: {model_name}\n")
            report_file.write("Relatorio agrupado por imagens (analise secundaria)\n")
            report_file.write("=" * 70 + "\n")
            report_file.write(
                classification_report(
                    subset["y_true"],
                    subset["y_pred"],
                    labels=labels,
                    target_names=class_names,
                    zero_division=0,
                )
            )

with open(
    os.path.join(OUTPUT_DIR, "confusion_matrices_loao.pkl"), "wb"
) as file:
    pickle.dump(confusion_data, file)


# ============================================================
# RESUMO TEXTUAL
# ============================================================

summary_text_path = os.path.join(OUTPUT_DIR, "evaluation_summary.txt")
with open(summary_text_path, "w", encoding="utf-8") as file:
    file.write("AVALIACAO LOAO\n\n")
    file.write(
        "Os resultados principais representam media e desvio-padrao "
        "entre os animais. Cada rato possui o mesmo peso.\n\n"
    )
    for row in best_by_scenario.itertuples(index=False):
        file.write(
            f"{row.scenario}: {row.model} | "
            f"balanced accuracy = {row.balanced_accuracy_mean:.4f} "
            f"+/- {row.balanced_accuracy_std:.4f} | "
            f"precision macro = {row.precision_macro_mean:.4f} | "
            f"recall macro = {row.recall_macro_mean:.4f} | "
            f"F1 macro = {row.f1_macro_mean:.4f}\n"
        )
    file.write(
        "\nOs cenarios de tres e quatro classes sao problemas distintos "
        "e nao devem ser tratados como um unico ranking.\n"
    )

print("\n" + "=" * 70)
print("NOTEBOOK 04 FINALIZADO")
print("=" * 70)
print("Arquivos gerados em:", OUTPUT_DIR)
print("- loao_metrics_summary.csv")
print("- best_model_by_scenario.csv")
print("- class_metrics_summary.csv")
print("- heavy_severe_metrics_summary.csv")
print("- hyperparameter_selection_frequency.csv")
print("- loao_metrics_comparison.png")
print("- confusion_matrices/ (principal: cm_mean_animal_*)")
print("- classification_reports_pooled.txt")
print("- evaluation_summary.txt")

