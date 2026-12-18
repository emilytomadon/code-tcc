# ============================================================
# NOTEBOOK 01 - PREPARACAO DO DATASET PARA LOAO
# Cada rato sera teste uma vez (leave-one-animal-out)
# ============================================================

import json
import os
from pathlib import Path

import pandas as pd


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
            "Abra o Jupyter na raiz do projeto ou defina "
            "RAT_EXERCISE_PROJECT_ROOT com o caminho correto."
        )


CSV_PATH = project_path("data", "labels.csv")
IMG_DIR = project_path("data", "images")
OUTPUT_DIR = project_path("outputs", "loao", "splits")
os.makedirs(OUTPUT_DIR, exist_ok=True)

ensure_exists(CSV_PATH, "CSV de rotulos")
ensure_exists(IMG_DIR, "Diretorio de imagens")

CLASS_TO_IDX_4 = {
    "warm-up": 0,
    "moderate": 1,
    "heavy": 2,
    "severe": 3,
}
CLASS_TO_IDX_3 = {
    "warm-up": 0,
    "moderate": 1,
    "heavy+severe": 2,
}

DATASET_PATH = os.path.join(OUTPUT_DIR, "dataset_clean.csv")
ASSIGNMENTS_PATH = os.path.join(OUTPUT_DIR, "loao_fold_assignments.csv")
FOLD_SUMMARY_PATH = os.path.join(OUTPUT_DIR, "loao_fold_summary.csv")
MICE_DISTRIBUTION_PATH = os.path.join(
    OUTPUT_DIR, "mice_class_distribution.csv"
)
VALIDATION_PATH = os.path.join(OUTPUT_DIR, "validation_report.txt")
CONFIG_PATH = os.path.join(OUTPUT_DIR, "notebook01_config.json")


# ============================================================
# CARREGAMENTO E LIMPEZA
# ============================================================

print("=" * 70)
print("NOTEBOOK 01 - PREPARACAO DO DATASET PARA LOAO")
print("=" * 70)
print("Raiz do projeto:", PROJECT_ROOT)

df = pd.read_csv(CSV_PATH)
print(f"Dataset carregado: {len(df):,} linhas | {len(df.columns)} colunas")

required_columns = {"filename", "class", "mice_id"}
missing_columns = required_columns.difference(df.columns)
if missing_columns:
    raise ValueError(
        "Colunas obrigatorias ausentes: "
        + ", ".join(sorted(missing_columns))
    )

df = df.copy()
df["filename"] = df["filename"].astype(str).str.strip()
df["class"] = df["class"].astype(str).str.strip()
df["mice_id"] = df["mice_id"].astype(str).str.strip()

if df[["filename", "class", "mice_id"]].isna().any().any():
    raise ValueError("Existem valores ausentes nas colunas obrigatorias.")

if (df[["filename", "class", "mice_id"]] == "").any().any():
    raise ValueError("Existem valores vazios nas colunas obrigatorias.")

duplicated_files = df[df["filename"].duplicated(keep=False)]
if not duplicated_files.empty:
    duplicated_files.to_csv(
        os.path.join(OUTPUT_DIR, "duplicated_filenames.csv"), index=False
    )
    raise ValueError(
        "Existem filenames duplicados. Consulte duplicated_filenames.csv."
    )

unknown_classes = sorted(set(df["class"]) - set(CLASS_TO_IDX_4))
if unknown_classes:
    raise ValueError(f"Classes sem mapeamento: {unknown_classes}")

exists_mask = df["filename"].map(
    lambda name: os.path.exists(os.path.join(IMG_DIR, name))
)
if not exists_mask.all():
    missing_images = df.loc[~exists_mask].copy()
    missing_images.to_csv(
        os.path.join(OUTPUT_DIR, "missing_images.csv"), index=False
    )
    print(f"Imagens inexistentes removidas: {len(missing_images):,}")
    df = df.loc[exists_mask].copy()

df["label_4classes"] = df["class"].map(CLASS_TO_IDX_4).astype(int)
df["class_3classes"] = df["class"].replace(
    {"heavy": "heavy+severe", "severe": "heavy+severe"}
)
df["label_3classes"] = (
    df["class_3classes"].map(CLASS_TO_IDX_3).astype(int)
)

if "split" in df.columns:
    df = df.rename(columns={"split": "original_split"})

keep_columns = [
    "filename",
    "mice_id",
    "class",
    "label_4classes",
    "class_3classes",
    "label_3classes",
]
if "original_split" in df.columns:
    keep_columns.append("original_split")

df = df[keep_columns].sort_values(
    ["mice_id", "filename"]
).reset_index(drop=True)


# ============================================================
# DEFINICAO DOS 11 FOLDS EXTERNOS
# ============================================================

mice_ids = sorted(df["mice_id"].unique().tolist())
if len(mice_ids) < 3:
    raise ValueError("LOAO requer pelo menos tres animais.")

assignments = pd.DataFrame({
    "outer_fold": range(1, len(mice_ids) + 1),
    "test_mice_id": mice_ids,
})

mice_distribution = (
    df.groupby(["mice_id", "class"])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=list(CLASS_TO_IDX_4), fill_value=0)
    .reset_index()
)
mice_distribution["total"] = mice_distribution[
    list(CLASS_TO_IDX_4)
].sum(axis=1)

fold_rows = []
for row in assignments.itertuples(index=False):
    test_mask = df["mice_id"] == row.test_mice_id
    train_df = df.loc[~test_mask]
    test_df = df.loc[test_mask]

    train_mice = set(train_df["mice_id"])
    test_mice = set(test_df["mice_id"])
    overlap = train_mice.intersection(test_mice)
    if overlap:
        raise RuntimeError(
            f"Fold {row.outer_fold} possui leakage: {sorted(overlap)}"
        )

    fold_result = {
        "outer_fold": int(row.outer_fold),
        "test_mice_id": row.test_mice_id,
        "train_mice": len(train_mice),
        "test_mice": len(test_mice),
        "train_samples": len(train_df),
        "test_samples": len(test_df),
        "mice_overlap": len(overlap),
    }
    test_counts = test_df["label_4classes"].value_counts()
    for class_name, class_id in CLASS_TO_IDX_4.items():
        fold_result[f"test_{class_name}"] = int(test_counts.get(class_id, 0))
    fold_rows.append(fold_result)

fold_summary = pd.DataFrame(fold_rows)


# ============================================================
# VALIDACOES GLOBAIS
# ============================================================

test_use_count = {mouse: 0 for mouse in mice_ids}
for mouse in assignments["test_mice_id"]:
    test_use_count[mouse] += 1

if any(count != 1 for count in test_use_count.values()):
    raise RuntimeError("Nem todos os animais aparecem exatamente uma vez no teste.")

missing_classes_by_mouse = []
for _, row in mice_distribution.iterrows():
    missing = [
        class_name
        for class_name in CLASS_TO_IDX_4
        if int(row[class_name]) == 0
    ]
    if missing:
        missing_classes_by_mouse.append((str(row["mice_id"]), missing))

validation_lines = [
    f"Amostras validas: {len(df)}",
    f"Animais: {len(mice_ids)}",
    f"Folds externos: {len(assignments)}",
    f"Filenames duplicados: {df['filename'].duplicated().sum()}",
    f"Cada animal usado uma vez como teste: {all(v == 1 for v in test_use_count.values())}",
    f"Maior overlap de animais: {fold_summary['mice_overlap'].max()}",
]

if missing_classes_by_mouse:
    validation_lines.append(
        "AVISO - animais sem alguma classe: " + str(missing_classes_by_mouse)
    )
else:
    validation_lines.append("Todos os animais possuem as quatro classes.")


# ============================================================
# SALVAMENTO
# ============================================================

df.to_csv(DATASET_PATH, index=False)
assignments.to_csv(ASSIGNMENTS_PATH, index=False)
fold_summary.to_csv(FOLD_SUMMARY_PATH, index=False)
mice_distribution.to_csv(MICE_DISTRIBUTION_PATH, index=False)

with open(VALIDATION_PATH, "w", encoding="utf-8") as file:
    file.write("\n".join(validation_lines) + "\n")

with open(CONFIG_PATH, "w", encoding="utf-8") as file:
    json.dump(
        {
            "protocol": "leave-one-animal-out",
            "num_animals": len(mice_ids),
            "num_outer_folds": len(assignments),
            "four_class_mapping": CLASS_TO_IDX_4,
            "three_class_mapping": CLASS_TO_IDX_3,
            "oversampling_created_here": False,
            "bootstrap_created_here": False,
        },
        file,
        indent=2,
        ensure_ascii=False,
    )

print("\nDistribuicao global por classe:")
print(df["class"].value_counts().reindex(CLASS_TO_IDX_4).to_string())
print("\nDistribuicao por rato e classe:")
print(mice_distribution.to_string(index=False))
print("\nResumo dos folds externos:")
print(fold_summary.to_string(index=False))
print("\nValidacoes:")
print("\n".join(validation_lines))

print("\n" + "=" * 70)
print("NOTEBOOK 01 FINALIZADO")
print("=" * 70)
print("Dataset:", DATASET_PATH)
print("Folds:", ASSIGNMENTS_PATH)
print("Resumo:", FOLD_SUMMARY_PATH)
print("Validacao:", VALIDATION_PATH)
