# ============================================================
# NOTEBOOK 07 - ROBUSTEZ ESTATISTICA COM BOOTSTRAP POR RATO
# Usa os 11 resultados LOAO; nao retreina nenhum modelo.
# ============================================================

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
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
            "Execute primeiro os Notebooks 03 e 05 LOAO."
        )


LOAO_ROOT = project_path("outputs", "loao")
ASSIGNMENTS_PATH = os.path.join(
    LOAO_ROOT, "splits", "loao_fold_assignments.csv"
)
CLASSIC_PREDICTIONS_PATH = os.path.join(
    LOAO_ROOT, "models", "outer_fold_predictions.csv"
)
MLP_PREDICTIONS_PATH = os.path.join(
    LOAO_ROOT, "pytorch", "mlp_predictions.csv"
)
OUTPUT_DIR = os.path.join(LOAO_ROOT, "robustness")
os.makedirs(OUTPUT_DIR, exist_ok=True)

for path, description in [
    (ASSIGNMENTS_PATH, "Atribuicoes dos folds LOAO"),
    (CLASSIC_PREDICTIONS_PATH, "Predicoes dos modelos classicos"),
    (MLP_PREDICTIONS_PATH, "Predicoes da MLP PyTorch"),
]:
    ensure_exists(path, description)

RANDOM_STATE = 42
N_BOOTSTRAP = 10000
CI_LEVEL = 0.95
SHOW_PLOTS = False

METRICS = [
    "accuracy",
    "balanced_accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "heavy_severe_precision",
    "heavy_severe_recall",
    "heavy_severe_f1",
]


# ============================================================
# CARREGAMENTO E PADRONIZACAO
# ============================================================

print("=" * 70)
print("NOTEBOOK 07 - ROBUSTEZ: BOOTSTRAP DOS 11 RATOS LOAO")
print("=" * 70)
print("Raiz do projeto:", PROJECT_ROOT)
print(f"Reamostragens bootstrap: {N_BOOTSTRAP:,}")

assignments = pd.read_csv(
    ASSIGNMENTS_PATH, dtype={"test_mice_id": str}
)
classic_predictions = pd.read_csv(
    CLASSIC_PREDICTIONS_PATH, dtype={"test_mice_id": str}
)
mlp_predictions = pd.read_csv(
    MLP_PREDICTIONS_PATH, dtype={"test_mice_id": str}
)

expected_animals = assignments["test_mice_id"].astype(str).nunique()
if expected_animals != 11:
    raise RuntimeError(
        f"Esperados 11 ratos no LOAO, mas foram encontrados {expected_animals}."
    )

def metrics_for_present_classes(y_true, y_pred, has_heavy_severe):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    present_labels = np.sort(np.unique(y_true))

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": recall_score(
            y_true,
            y_pred,
            labels=present_labels,
            average="macro",
            zero_division=0,
        ),
        "precision_macro": precision_score(
            y_true,
            y_pred,
            labels=present_labels,
            average="macro",
            zero_division=0,
        ),
        "recall_macro": recall_score(
            y_true,
            y_pred,
            labels=present_labels,
            average="macro",
            zero_division=0,
        ),
        "f1_macro": f1_score(
            y_true,
            y_pred,
            labels=present_labels,
            average="macro",
            zero_division=0,
        ),
    }

    heavy_metrics = [np.nan, np.nan, np.nan]
    if has_heavy_severe and 2 in present_labels:
        precision, recall, f1_value, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=[2],
            zero_division=0,
        )
        heavy_metrics = [precision[0], recall[0], f1_value[0]]

    metrics.update({
        "heavy_severe_precision": float(heavy_metrics[0]),
        "heavy_severe_recall": float(heavy_metrics[1]),
        "heavy_severe_f1": float(heavy_metrics[2]),
    })
    return metrics


def recompute_fold_results(predictions, source):
    rows = []
    if source == "sklearn":
        group_columns = [
            "outer_fold", "test_mice_id", "scenario", "model"
        ]
    else:
        group_columns = [
            "outer_fold", "test_mice_id", "experiment"
        ]

    for keys, group in predictions.groupby(group_columns, sort=True):
        if source == "sklearn":
            fold, test_mouse, configuration, algorithm = keys
        else:
            fold, test_mouse, configuration = keys
            algorithm = "MLP_PyTorch"

        has_heavy_severe = "merge23" in configuration
        rows.append({
            "outer_fold": int(fold),
            "test_mice_id": str(test_mouse),
            "source": source,
            "configuration": configuration,
            "algorithm": algorithm,
            "present_classes": int(group["y_true"].nunique()),
            **metrics_for_present_classes(
                group["y_true"], group["y_pred"], has_heavy_severe
            ),
        })
    return pd.DataFrame(rows)


classic_corrected = recompute_fold_results(
    classic_predictions, "sklearn"
)
mlp_corrected = recompute_fold_results(
    mlp_predictions, "pytorch"
)
all_results = pd.concat(
    [classic_corrected, mlp_corrected], ignore_index=True
)
all_results.to_csv(
    os.path.join(OUTPUT_DIR, "corrected_fold_metrics.csv"), index=False
)

combination_counts = all_results.groupby(
    ["source", "configuration", "algorithm"]
).agg(
    folds=("outer_fold", "nunique"),
    animals=("test_mice_id", "nunique"),
    rows=("outer_fold", "size"),
)

invalid = combination_counts[
    (combination_counts["folds"] != expected_animals)
    | (combination_counts["animals"] != expected_animals)
    | (combination_counts["rows"] != expected_animals)
]
if not invalid.empty:
    print("\nCombinacoes incompletas:")
    print(invalid.to_string())
    raise RuntimeError(
        "O bootstrap so pode ser executado depois que os 11 folds dos "
        "Notebooks 03 e 05 estiverem completos."
    )

print(f"Ratos LOAO completos: {expected_animals}")
print(f"Combinacoes avaliadas: {len(combination_counts)}")
print("Unidade do bootstrap: rato (nao imagem)")
print(
    "Metricas recalculadas somente com as classes presentes em cada rato."
)


# ============================================================
# BOOTSTRAP NA MEDIA ENTRE RATOS
# ============================================================

rng = np.random.default_rng(RANDOM_STATE)
alpha = (1.0 - CI_LEVEL) / 2.0
summary_rows = []

for keys, group in all_results.groupby(
    ["source", "configuration", "algorithm"], sort=True
):
    source, configuration, algorithm = keys
    group = group.sort_values("outer_fold").reset_index(drop=True)
    n_animals = len(group)

    # O mesmo conjunto de indices e usado para todas as metricas da
    # combinacao, preservando a correspondencia entre resultados por rato.
    sampled_indices = rng.integers(
        0, n_animals, size=(N_BOOTSTRAP, n_animals)
    )

    for metric in METRICS:
        values = group[metric].to_numpy(dtype=float)
        valid_values = values[np.isfinite(values)]
        if len(valid_values) == 0:
            continue
        if len(valid_values) != n_animals:
            # Metricas heavy+severe nao existem nos cenarios de 4 classes.
            # Quando parcialmente presentes, usamos apenas ratos validos.
            metric_indices = rng.integers(
                0,
                len(valid_values),
                size=(N_BOOTSTRAP, len(valid_values)),
            )
            bootstrap_means = valid_values[metric_indices].mean(axis=1)
        else:
            bootstrap_means = values[sampled_indices].mean(axis=1)

        summary_rows.append({
            "source": source,
            "configuration": configuration,
            "algorithm": algorithm,
            "metric": metric,
            "n_animals": len(valid_values),
            "mean": float(valid_values.mean()),
            "std_between_animals": float(
                valid_values.std(ddof=1) if len(valid_values) > 1 else 0.0
            ),
            "median": float(np.median(valid_values)),
            "ci95_low": float(np.quantile(bootstrap_means, alpha)),
            "ci95_high": float(
                np.quantile(bootstrap_means, 1.0 - alpha)
            ),
        })

bootstrap_summary = pd.DataFrame(summary_rows)
bootstrap_summary["mean_ci95"] = bootstrap_summary.apply(
    lambda row: (
        f"{row['mean']:.3f} "
        f"[{row['ci95_low']:.3f}; {row['ci95_high']:.3f}]"
    ),
    axis=1,
)

summary_path = os.path.join(OUTPUT_DIR, "bootstrap_animal_ci.csv")
bootstrap_summary.to_csv(summary_path, index=False)

balanced_summary = bootstrap_summary[
    bootstrap_summary["metric"] == "balanced_accuracy"
].sort_values("mean", ascending=False)

print("\n" + "=" * 70)
print("BALANCED ACCURACY - MEDIA E IC 95% POR BOOTSTRAP DE RATOS")
print("=" * 70)
print(
    balanced_summary[[
        "configuration",
        "algorithm",
        "n_animals",
        "mean",
        "std_between_animals",
        "ci95_low",
        "ci95_high",
    ]].round(4).to_string(index=False)
)


# ============================================================
# COMPARACOES PAREADAS ENTRE LR, SVM E RF
# ============================================================

comparison_rows = []
classic_only = all_results[all_results["source"] == "sklearn"]

for configuration, scenario_group in classic_only.groupby("configuration"):
    mean_by_model = scenario_group.groupby("algorithm")[
        "balanced_accuracy"
    ].mean()
    reference_model = mean_by_model.idxmax()
    reference = scenario_group[
        scenario_group["algorithm"] == reference_model
    ][["outer_fold", "balanced_accuracy"]].rename(
        columns={"balanced_accuracy": "reference_value"}
    )

    for comparison_model in sorted(mean_by_model.index):
        if comparison_model == reference_model:
            continue
        comparison = scenario_group[
            scenario_group["algorithm"] == comparison_model
        ][["outer_fold", "balanced_accuracy"]].rename(
            columns={"balanced_accuracy": "comparison_value"}
        )
        paired = reference.merge(comparison, on="outer_fold", validate="1:1")
        differences = (
            paired["reference_value"] - paired["comparison_value"]
        ).to_numpy(dtype=float)
        paired_indices = rng.integers(
            0,
            len(differences),
            size=(N_BOOTSTRAP, len(differences)),
        )
        bootstrap_differences = differences[paired_indices].mean(axis=1)
        comparison_rows.append({
            "configuration": configuration,
            "reference_model": reference_model,
            "comparison_model": comparison_model,
            "n_animals": len(differences),
            "mean_balanced_accuracy_difference": float(differences.mean()),
            "ci95_low": float(np.quantile(bootstrap_differences, alpha)),
            "ci95_high": float(
                np.quantile(bootstrap_differences, 1.0 - alpha)
            ),
            "bootstrap_probability_reference_better": float(
                np.mean(bootstrap_differences > 0)
            ),
        })

paired_comparisons = pd.DataFrame(comparison_rows)
paired_path = os.path.join(
    OUTPUT_DIR, "paired_classic_model_comparisons.csv"
)
paired_comparisons.to_csv(paired_path, index=False)

print("\n" + "=" * 70)
print("COMPARACOES PAREADAS DE BALANCED ACCURACY ENTRE MODELOS CLASSICOS")
print("=" * 70)
print(paired_comparisons.round(4).to_string(index=False))
print(
    "\nInterpretacao: se o IC da diferenca incluir zero, os resultados "
    "nao sustentam uma diferenca clara entre os dois modelos."
)


# ============================================================
# GRAFICO PRINCIPAL
# ============================================================

plot_df = balanced_summary.copy().reset_index(drop=True)
plot_df["label"] = (
    plot_df["configuration"] + " | " + plot_df["algorithm"]
)
y_positions = np.arange(len(plot_df))
source_colors = {"sklearn": "#3976a8", "pytorch": "#b54b4b"}

fig_height = max(7, 0.46 * len(plot_df))
fig, ax = plt.subplots(figsize=(11, fig_height))
for index, row in plot_df.iterrows():
    color = source_colors[row["source"]]
    ax.errorbar(
        row["mean"],
        y_positions[index],
        xerr=[[
            row["mean"] - row["ci95_low"]
        ], [
            row["ci95_high"] - row["mean"]
        ]],
        fmt="o",
        color=color,
        ecolor=color,
        markersize=6,
        elinewidth=1.8,
        capsize=4,
        zorder=2,
    )
ax.set_yticks(y_positions)
ax.set_yticklabels(plot_df["label"])
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("Balanced accuracy media entre ratos (IC 95%)")
ax.set_title("Robustez LOAO: bootstrap dos 11 ratos")
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()

plot_path = os.path.join(
    OUTPUT_DIR, "bootstrap_balanced_accuracy_ci.png"
)
fig.savefig(plot_path, dpi=300, bbox_inches="tight")
if SHOW_PLOTS:
    plt.show()
else:
    plt.close(fig)


# ============================================================
# TABELA CURTA PARA O TCC
# ============================================================

paper_metrics = [
    "balanced_accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
]
paper_table = bootstrap_summary[
    bootstrap_summary["metric"].isin(paper_metrics)
].pivot(
    index=["source", "configuration", "algorithm"],
    columns="metric",
    values="mean_ci95",
).reset_index()
paper_table.columns.name = None
paper_path = os.path.join(OUTPUT_DIR, "bootstrap_table_for_tcc.csv")
paper_table.to_csv(paper_path, index=False)

print("\n" + "=" * 70)
print("NOTEBOOK 07 FINALIZADO")
print("=" * 70)
print("Arquivos salvos em:", OUTPUT_DIR)
print("- corrected_fold_metrics.csv")
print("- bootstrap_animal_ci.csv")
print("- paired_classic_model_comparisons.csv")
print("- bootstrap_table_for_tcc.csv")
print("- bootstrap_balanced_accuracy_ci.png")
print(
    "\nEste bootstrap quantifica a incerteza entre os 11 ratos e nao "
    "substitui nem repete o treinamento LOAO."
)
