# ============================================================
# NOTEBOOK 02 - RESNET-50 E FEATURES POR FOLD LOAO
# Uma extratora independente para cada rato de teste
# ============================================================

import copy
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights, resnet50
from tqdm.auto import tqdm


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
            "Execute primeiro o Notebook 01 LOAO."
        )


IMG_DIR = project_path("data", "images")
SPLITS_DIR = project_path("outputs", "loao", "splits")
DATASET_PATH = os.path.join(SPLITS_DIR, "dataset_clean.csv")
ASSIGNMENTS_PATH = os.path.join(SPLITS_DIR, "loao_fold_assignments.csv")
OUTPUT_ROOT = project_path("outputs", "loao")
EXTRACTOR_ROOT = os.path.join(OUTPUT_ROOT, "feature_extractors")
FEATURES_ROOT = os.path.join(OUTPUT_ROOT, "features")

for path, description in [
    (IMG_DIR, "Diretorio de imagens"),
    (DATASET_PATH, "Dataset limpo"),
    (ASSIGNMENTS_PATH, "Folds LOAO"),
]:
    ensure_exists(path, description)

os.makedirs(EXTRACTOR_ROOT, exist_ok=True)
os.makedirs(FEATURES_ROOT, exist_ok=True)

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    else "cpu"
)

RANDOM_STATE = 42
BATCH_SIZE = 32
FINE_TUNE_BATCH_SIZE = 32
# Zero evita os erros de multiprocessing observados no Jupyter/Python 3.13.
NUM_WORKERS = 0
PIN_MEMORY = DEVICE == "cuda"
FINE_TUNE_EPOCHS = 3
FINE_TUNE_PATIENCE = 2
CNN_VALIDATION_FOLDS = 5
BACKBONE_LR = 1e-5
HEAD_LR = 1e-4
WEIGHT_DECAY = 1e-4
RUN_VERSION = "loao_resnet50_v1"

# Use uma lista como [1, 2] para testar poucos folds. None executa todos.
FOLDS_TO_RUN = None
FORCE_FINE_TUNE = False
FORCE_FEATURE_EXTRACTION = False

CLASS_NAMES_4 = {
    0: "warm-up",
    1: "moderate",
    2: "heavy",
    3: "severe",
}

weights = ResNet50_Weights.DEFAULT
preprocess = weights.transforms()


# ============================================================
# REPRODUTIBILIDADE E DATASET
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class RatsDataset(Dataset):
    def __init__(self, dataframe, img_dir, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        image_path = os.path.join(self.img_dir, row["filename"])
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return (
            image,
            int(row["label_4classes"]),
            row["filename"],
            str(row["mice_id"]),
        )


def make_loader(dataframe, batch_size, shuffle):
    return DataLoader(
        RatsDataset(dataframe, IMG_DIR, transform=preprocess),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )


# ============================================================
# VALIDACAO INTERNA DA RESNET POR RATO
# ============================================================

def select_cnn_fit_validation(outer_train_df, seed):
    cv = StratifiedGroupKFold(
        n_splits=CNN_VALIDATION_FOLDS,
        shuffle=True,
        random_state=seed,
    )
    X_dummy = np.zeros((len(outer_train_df), 1), dtype=np.uint8)
    y = outer_train_df["label_4classes"].to_numpy()
    groups = outer_train_df["mice_id"].to_numpy()
    global_prop = (
        outer_train_df["label_4classes"]
        .value_counts(normalize=True)
        .reindex(range(4), fill_value=0)
        .to_numpy()
    )

    candidates = []
    for split_id, (fit_idx, val_idx) in enumerate(
        cv.split(X_dummy, y, groups), start=1
    ):
        fit_df = outer_train_df.iloc[fit_idx].copy()
        val_df = outer_train_df.iloc[val_idx].copy()
        fit_classes = set(fit_df["label_4classes"])
        val_classes = set(val_df["label_4classes"])
        val_prop = (
            val_df["label_4classes"]
            .value_counts(normalize=True)
            .reindex(range(4), fill_value=0)
            .to_numpy()
        )
        distance = float(np.abs(global_prop - val_prop).sum())
        has_all_classes = fit_classes == set(range(4)) and val_classes == set(range(4))
        candidates.append(
            (not has_all_classes, distance, split_id, fit_df, val_df)
        )

    _, _, split_id, fit_df, val_df = min(
        candidates, key=lambda item: (item[0], item[1], item[2])
    )
    overlap = set(fit_df["mice_id"]).intersection(val_df["mice_id"])
    if overlap:
        raise RuntimeError(f"Leakage no fine-tuning: {sorted(overlap)}")
    return fit_df, val_df, split_id


# ============================================================
# FINE-TUNING
# ============================================================

def build_resnet50_classifier(num_classes=4):
    model = resnet50(weights=weights)
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def predict_classifier(model, loader):
    model.eval()
    targets, predictions = [], []
    with torch.no_grad():
        for images, labels, _, _ in tqdm(
            loader, desc="Validando", leave=False
        ):
            images = images.to(DEVICE, non_blocking=PIN_MEMORY)
            logits = model(images)
            predictions.extend(torch.argmax(logits, dim=1).cpu().numpy())
            targets.extend(labels.numpy())
    return np.asarray(targets), np.asarray(predictions)


def atomic_torch_save(value, path):
    temp_path = f"{path}.tmp"
    torch.save(value, temp_path)
    os.replace(temp_path, path)


def fine_tune_fold(fold, test_mouse, outer_train_df, fold_extractor_dir):
    seed = RANDOM_STATE + int(fold)
    set_seed(seed)
    fit_df, val_df, validation_split = select_cnn_fit_validation(
        outer_train_df, seed
    )

    fit_loader = make_loader(fit_df, FINE_TUNE_BATCH_SIZE, shuffle=True)
    val_loader = make_loader(val_df, FINE_TUNE_BATCH_SIZE, shuffle=False)
    model = build_resnet50_classifier(num_classes=4).to(DEVICE)

    class_counts = (
        fit_df["label_4classes"]
        .value_counts()
        .reindex(range(4), fill_value=0)
    )
    if (class_counts == 0).any():
        raise RuntimeError(
            f"Fold {fold}: alguma classe nao aparece no treino da ResNet."
        )
    class_weights = len(fit_df) / (4 * class_counts.to_numpy())
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(
            class_weights, dtype=torch.float32, device=DEVICE
        )
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": model.layer4.parameters(), "lr": BACKBONE_LR},
            {"params": model.fc.parameters(), "lr": HEAD_LR},
        ],
        weight_decay=WEIGHT_DECAY,
    )

    best_state = None
    best_balanced_accuracy = -1.0
    patience_counter = 0
    history = []

    print("\nFine-tuning da ResNet-50")
    print(f"Fold externo: {fold} | Rato de teste: {test_mouse}")
    print(
        f"Fit: {len(fit_df):,} ({fit_df['mice_id'].nunique()} ratos) | "
        f"Validacao: {len(val_df):,} ({val_df['mice_id'].nunique()} ratos)"
    )

    for epoch in range(1, FINE_TUNE_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        progress = tqdm(
            fit_loader,
            desc=f"Fold {fold} - epoch {epoch}/{FINE_TUNE_EPOCHS}",
            leave=True,
        )
        for images, labels, _, _ in progress:
            images = images.to(DEVICE, non_blocking=PIN_MEMORY)
            labels = labels.to(DEVICE, non_blocking=PIN_MEMORY)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = total_loss / max(len(fit_loader), 1)
        y_true, y_pred = predict_classifier(model, val_loader)
        val_balanced_accuracy = balanced_accuracy_score(y_true, y_pred)
        history.append({
            "outer_fold": int(fold),
            "epoch": epoch,
            "train_loss": train_loss,
            "val_balanced_accuracy": val_balanced_accuracy,
        })
        print(
            f"Epoch {epoch:03d} | loss={train_loss:.4f} | "
            f"val_balanced_accuracy={val_balanced_accuracy:.4f}"
        )

        if val_balanced_accuracy > best_balanced_accuracy:
            best_balanced_accuracy = val_balanced_accuracy
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= FINE_TUNE_PATIENCE:
                print("Early stopping do fine-tuning.")
                break

    model.load_state_dict(best_state)
    classifier_path = os.path.join(
        fold_extractor_dir, "resnet50_finetuned_classifier.pt"
    )
    extractor_path = os.path.join(
        fold_extractor_dir, "resnet50_feature_extractor.pt"
    )
    history_path = os.path.join(fold_extractor_dir, "finetuning_history.csv")
    metadata_path = os.path.join(fold_extractor_dir, "metadata.json")

    common_metadata = {
        "run_version": RUN_VERSION,
        "outer_fold": int(fold),
        "test_mice_id": str(test_mouse),
        "fit_mice_ids": sorted(fit_df["mice_id"].unique().tolist()),
        "validation_mice_ids": sorted(val_df["mice_id"].unique().tolist()),
        "validation_split": int(validation_split),
        "best_val_balanced_accuracy": float(best_balanced_accuracy),
        "backbone": "resnet50",
        "weights": "ResNet50_Weights.DEFAULT (ImageNet-1K)",
        "fine_tuned_layers": "layer4 + fc",
        "backbone_lr": BACKBONE_LR,
        "head_lr": HEAD_LR,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": FINE_TUNE_BATCH_SIZE,
    }

    atomic_torch_save(
        {
            **common_metadata,
            "model_state_dict": model.state_dict(),
            "num_classes": 4,
            "class_names": CLASS_NAMES_4,
            "history": history,
        },
        classifier_path,
    )

    feature_extractor = copy.deepcopy(model)
    feature_dim = model.fc.in_features
    feature_extractor.fc = nn.Identity()
    feature_extractor.eval()
    atomic_torch_save(
        {
            **common_metadata,
            "model_state_dict": feature_extractor.state_dict(),
            "feature_dim": feature_dim,
            "source_checkpoint": classifier_path,
        },
        extractor_path,
    )
    pd.DataFrame(history).to_csv(history_path, index=False)
    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(common_metadata, file, indent=2, ensure_ascii=False)

    return feature_extractor.to(DEVICE), fit_df, val_df


def load_feature_extractor(path):
    checkpoint = torch.load(path, map_location=DEVICE)
    if checkpoint.get("run_version") != RUN_VERSION:
        raise RuntimeError(
            f"Checkpoint incompativel em {path}. Use FORCE_FINE_TUNE=True."
        )
    model = resnet50(weights=None)
    model.fc = nn.Identity()
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(DEVICE).eval(), checkpoint


# ============================================================
# EXTRACAO DE FEATURES
# ============================================================

def atomic_dataframe_pickle(dataframe, path):
    temp_path = f"{path}.tmp"
    dataframe.to_pickle(temp_path)
    os.replace(temp_path, path)


def extract_fold_features(
    model, dataframe, fold, test_mouse, validation_mice, output_path
):
    extraction_df = dataframe.copy()
    extraction_df["outer_role"] = np.where(
        extraction_df["mice_id"] == str(test_mouse), "test", "train"
    )
    extraction_df["cnn_role"] = "fine_tune_train"
    extraction_df.loc[
        extraction_df["mice_id"].isin(validation_mice), "cnn_role"
    ] = "fine_tune_validation"
    extraction_df.loc[
        extraction_df["mice_id"] == str(test_mouse), "cnn_role"
    ] = "outer_test"

    loader = make_loader(extraction_df, BATCH_SIZE, shuffle=False)
    feature_batches = []
    filenames, mice_ids, labels_4 = [], [], []

    model.eval()
    with torch.no_grad():
        progress = tqdm(
            loader,
            desc=f"Fold {fold} - extraindo features",
            leave=True,
        )
        for images, labels, batch_filenames, batch_mice in progress:
            images = images.to(DEVICE, non_blocking=PIN_MEMORY)
            features = torch.flatten(model(images), start_dim=1)
            feature_batches.append(features.cpu().numpy().astype(np.float32))
            filenames.extend(list(batch_filenames))
            mice_ids.extend([str(value) for value in batch_mice])
            labels_4.extend(labels.numpy().tolist())
            progress.set_postfix(features=len(filenames))

    feature_matrix = np.concatenate(feature_batches, axis=0)
    metadata = extraction_df.set_index("filename").loc[filenames].reset_index()
    if metadata["mice_id"].astype(str).tolist() != mice_ids:
        raise RuntimeError("Ordem de mice_id inconsistente na extracao.")
    if metadata["label_4classes"].astype(int).tolist() != labels_4:
        raise RuntimeError("Ordem de labels inconsistente na extracao.")

    feature_columns = [f"feat_{index}" for index in range(feature_matrix.shape[1])]
    feature_df = pd.DataFrame(feature_matrix, columns=feature_columns)
    output_df = pd.concat(
        [
            metadata[[
                "filename",
                "mice_id",
                "class",
                "label_4classes",
                "class_3classes",
                "label_3classes",
                "outer_role",
                "cnn_role",
            ]].reset_index(drop=True),
            feature_df,
        ],
        axis=1,
    )
    output_df.insert(0, "outer_fold", int(fold))
    atomic_dataframe_pickle(output_df, output_path)
    print("Features salvas:", output_path)
    print("Shape:", output_df.shape)


# ============================================================
# EXECUCAO DOS FOLDS
# ============================================================

print("=" * 70)
print("NOTEBOOK 02 - RESNET-50 E FEATURES POR FOLD LOAO")
print("=" * 70)
print("Device:", DEVICE)
print("Raiz do projeto:", PROJECT_ROOT)
print("Versao:", RUN_VERSION)

dataset_df = pd.read_csv(DATASET_PATH, dtype={"mice_id": str})
assignments_df = pd.read_csv(ASSIGNMENTS_PATH, dtype={"test_mice_id": str})

if FOLDS_TO_RUN is not None:
    assignments_df = assignments_df[
        assignments_df["outer_fold"].isin(FOLDS_TO_RUN)
    ]

for assignment in assignments_df.itertuples(index=False):
    fold = int(assignment.outer_fold)
    test_mouse = str(assignment.test_mice_id)
    fold_name = f"fold_{fold:02d}"
    fold_extractor_dir = os.path.join(EXTRACTOR_ROOT, fold_name)
    fold_features_dir = os.path.join(FEATURES_ROOT, fold_name)
    os.makedirs(fold_extractor_dir, exist_ok=True)
    os.makedirs(fold_features_dir, exist_ok=True)

    extractor_path = os.path.join(
        fold_extractor_dir, "resnet50_feature_extractor.pt"
    )
    features_path = os.path.join(
        fold_features_dir, "features_resnet50.pkl"
    )

    print("\n" + "=" * 70)
    print(f"FOLD {fold:02d} | RATO DE TESTE: {test_mouse}")
    print("=" * 70)

    if os.path.exists(features_path) and not FORCE_FEATURE_EXTRACTION:
        print("Features ja concluidas, pulando fold:", features_path)
        continue

    outer_train_df = dataset_df[
        dataset_df["mice_id"] != test_mouse
    ].copy()
    outer_test_df = dataset_df[
        dataset_df["mice_id"] == test_mouse
    ].copy()
    if outer_test_df.empty:
        raise RuntimeError(f"Fold {fold}: rato de teste nao encontrado.")

    if os.path.exists(extractor_path) and not FORCE_FINE_TUNE:
        print("Carregando extratora ja concluida:", extractor_path)
        model, checkpoint = load_feature_extractor(extractor_path)
        fit_mice = set(checkpoint["fit_mice_ids"])
        validation_mice = set(checkpoint["validation_mice_ids"])
    else:
        model, fit_df, val_df = fine_tune_fold(
            fold, test_mouse, outer_train_df, fold_extractor_dir
        )
        fit_mice = set(fit_df["mice_id"])
        validation_mice = set(val_df["mice_id"])

    if test_mouse in fit_mice or test_mouse in validation_mice:
        raise RuntimeError(
            f"Fold {fold}: rato de teste entrou no fine-tuning da ResNet."
        )

    extract_fold_features(
        model=model,
        dataframe=dataset_df,
        fold=fold,
        test_mouse=test_mouse,
        validation_mice=validation_mice,
        output_path=features_path,
    )

print("\n" + "=" * 70)
print("NOTEBOOK 02 FINALIZADO")
print("=" * 70)
print("Extratoras:", EXTRACTOR_ROOT)
print("Features:", FEATURES_ROOT)
