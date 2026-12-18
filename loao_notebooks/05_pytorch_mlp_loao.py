# ============================================================
# NOTEBOOK 05 - MLP PYTORCH SOBRE FEATURES RESNET-50 (LOAO)
# Validacao e teste separados por rato + checkpoint por repeticao
# ============================================================

import copy
import os
import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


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
            "Execute primeiro os Notebooks 01 e 02 LOAO."
        )


LOAO_ROOT = project_path("outputs", "loao")
FEATURES_ROOT = os.path.join(LOAO_ROOT, "features")
SPLITS_DIR = os.path.join(LOAO_ROOT, "splits")
ASSIGNMENTS_PATH = os.path.join(SPLITS_DIR, "loao_fold_assignments.csv")
OUTPUT_DIR = os.path.join(LOAO_ROOT, "pytorch")
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")
SCALERS_DIR = os.path.join(OUTPUT_DIR, "scalers")
REP_PREDICTIONS_DIR = os.path.join(OUTPUT_DIR, "rep_predictions")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(SCALERS_DIR, exist_ok=True)
os.makedirs(REP_PREDICTIONS_DIR, exist_ok=True)

ensure_exists(FEATURES_ROOT, "Diretorio de features LOAO")
ensure_exists(ASSIGNMENTS_PATH, "Folds LOAO")

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    else "cpu"
)

RANDOM_STATE = 42
N_REPS = 4
EPOCHS = 50
PATIENCE = 8
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
CHECKPOINT_VERSION = "notebook05_mlp_loao_v2"
RESET_CHECKPOINT = False
# Use [1, 2] apenas para testar. None executa todos os folds disponiveis.
FOLDS_TO_RUN = None

EXPERIMENTS = {
    "mlp_4classes_baseline": {
        "label_column": "label_4classes",
        "labels": [0, 1, 2, 3],
        "class_names": ["warm-up", "moderate", "heavy", "severe"],
        "class_weight": False,
        "oversample": False,
    },
    "mlp_4classes_class_weight": {
        "label_column": "label_4classes",
        "labels": [0, 1, 2, 3],
        "class_names": ["warm-up", "moderate", "heavy", "severe"],
        "class_weight": True,
        "oversample": False,
    },
    "mlp_4classes_oversampled": {
        "label_column": "label_4classes",
        "labels": [0, 1, 2, 3],
        "class_names": ["warm-up", "moderate", "heavy", "severe"],
        "class_weight": False,
        "oversample": True,
    },
    "mlp_merge23_class_weight": {
        "label_column": "label_3classes",
        "labels": [0, 1, 2],
        "class_names": ["warm-up", "moderate", "heavy+severe"],
        "class_weight": True,
        "oversample": False,
    },
}

CHECKPOINT_PATH = os.path.join(OUTPUT_DIR, "notebook05_loao_checkpoint.pkl")
REP_RESULTS_PATH = os.path.join(OUTPUT_DIR, "mlp_rep_results.csv")
FOLD_RESULTS_PATH = os.path.join(OUTPUT_DIR, "mlp_outer_fold_results.csv")
SUMMARY_PATH = os.path.join(OUTPUT_DIR, "mlp_summary.csv")
HISTORY_PATH = os.path.join(OUTPUT_DIR, "mlp_history.csv")
PREDICTIONS_PATH = os.path.join(OUTPUT_DIR, "mlp_predictions.csv")
CLASS_METRICS_PATH = os.path.join(OUTPUT_DIR, "mlp_class_metrics.csv")
SELECTED_REPS_PATH = os.path.join(OUTPUT_DIR, "mlp_selected_repetitions.csv")
CONFUSIONS_PATH = os.path.join(OUTPUT_DIR, "mlp_confusion_matrices.pkl")


# ============================================================
# REPRODUTIBILIDADE E MODELO
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MLPClassifier(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# OVERSAMPLING E DATALOADERS
# ============================================================

def random_oversample(X, y, random_state):
    """Mantem os originais e replica apenas as classes minoritarias."""
    X_array = np.asarray(X)
    y_array = np.asarray(y, dtype=int)
    rng = np.random.default_rng(random_state)
    labels, counts = np.unique(y_array, return_counts=True)
    target_count = int(counts.max())
    selected = []

    for label, count in zip(labels, counts):
        label_indices = np.flatnonzero(y_array == label)
        selected.extend(label_indices.tolist())
        if count < target_count:
            selected.extend(
                rng.choice(
                    label_indices,
                    size=target_count - int(count),
                    replace=True,
                ).tolist()
            )

    selected = rng.permutation(np.asarray(selected, dtype=int))
    return X_array[selected], y_array[selected]


def make_loader(X, y, shuffle):
    dataset = TensorDataset(
        torch.tensor(np.asarray(X), dtype=torch.float32),
        torch.tensor(np.asarray(y), dtype=torch.long),
    )
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle)


# ============================================================
# TREINO, PREDICAO E METRICAS
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


def predict(model, loader):
    model.eval()
    targets, predictions, probabilities = [], [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            logits = model(X_batch.to(DEVICE))
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            targets.extend(y_batch.numpy())
            predictions.extend(preds.cpu().numpy())
            probabilities.extend(probs.cpu().numpy())
    return (
        np.asarray(targets),
        np.asarray(predictions),
        np.asarray(probabilities),
    )


def calculate_metrics(y_true, y_pred, labels):
    # Um rato pode nao possuir todas as classes do problema. Classes sem
    # suporte nao entram na media, pois sua ausencia nao e erro do modelo.
    present_labels = [
        label for label in labels if label in set(np.asarray(y_true).tolist())
    ]
    return {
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


# ============================================================
# SALVAMENTO ATOMICO E CHECKPOINT
# ============================================================

def atomic_pickle_dump(value, path):
    temp_path = f"{path}.tmp"
    with open(temp_path, "wb") as file:
        pickle.dump(value, file)
    os.replace(temp_path, path)


def atomic_torch_save(value, path):
    temp_path = f"{path}.tmp"
    torch.save(value, temp_path)
    os.replace(temp_path, path)


def new_state():
    return {
        "version": CHECKPOINT_VERSION,
        "completed": [],
        "rep_results": [],
        "histories": [],
    }


def load_checkpoint():
    if RESET_CHECKPOINT and os.path.exists(CHECKPOINT_PATH):
        os.remove(CHECKPOINT_PATH)
        print("Checkpoint anterior removido.")
    if not os.path.exists(CHECKPOINT_PATH):
        print("Nenhum checkpoint da MLP encontrado. Iniciando execucao.")
        return new_state()
    with open(CHECKPOINT_PATH, "rb") as file:
        state = pickle.load(file)
    if state.get("version") != CHECKPOINT_VERSION:
        raise RuntimeError(
            "Checkpoint incompativel. Defina RESET_CHECKPOINT=True."
        )
    print(f"Checkpoint carregado: {len(state['completed'])} repeticoes.")
    return state


def completion_key(fold, experiment, rep):
    return f"fold_{int(fold):02d}|{experiment}|rep_{int(rep)}"


# ============================================================
# EXPORTACAO DOS RESULTADOS CONSOLIDADOS
# ============================================================

def save_final_outputs(state):
    rep_results = pd.DataFrame(state["rep_results"])
    histories = pd.DataFrame(state["histories"])

    selected_rows = []
    selected_prediction_parts = []
    for (fold, experiment), group in rep_results.groupby(
        ["outer_fold", "experiment"]
    ):
        selected = group.sort_values(
            ["best_val_balanced_accuracy", "rep"],
            ascending=[False, True],
        ).iloc[0]
        selected_rows.append(selected.to_dict())
        selected_prediction_parts.append(
            pd.read_pickle(selected["prediction_path"])
        )

    selected_results = pd.DataFrame(selected_rows).sort_values(
        ["experiment", "outer_fold"]
    )
    selected_predictions = pd.concat(
        selected_prediction_parts, ignore_index=True
    )

    class_rows = []
    confusion_matrices = {}
    for (fold, experiment), group in selected_predictions.groupby(
        ["outer_fold", "experiment"]
    ):
        cfg = EXPERIMENTS[experiment]
        labels = cfg["labels"]
        class_names = cfg["class_names"]
        precision, recall, f1_values, support = (
            precision_recall_fscore_support(
                group["y_true"],
                group["y_pred"],
                labels=labels,
                zero_division=0,
            )
        )
        test_mouse = str(group["test_mice_id"].iloc[0])
        for index, class_id in enumerate(labels):
            class_rows.append({
                "outer_fold": int(fold),
                "test_mice_id": test_mouse,
                "experiment": experiment,
                "class_id": class_id,
                "class_name": class_names[index],
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1_score": float(f1_values[index]),
                "support": int(support[index]),
            })
        confusion_matrices[(int(fold), experiment)] = confusion_matrix(
            group["y_true"], group["y_pred"], labels=labels
        )

    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "heavy_severe_precision",
        "heavy_severe_recall",
        "heavy_severe_f1",
    ]
    summary = (
        selected_results.groupby("experiment")[metric_columns]
        .agg(["mean", "std", "median", "min", "max"])
        .reset_index()
    )
    summary.columns = [
        "_".join(part for part in column if part)
        if isinstance(column, tuple)
        else column
        for column in summary.columns
    ]

    selected_metadata = selected_results[[
        "outer_fold",
        "test_mice_id",
        "experiment",
        "rep",
        "best_val_balanced_accuracy",
        "model_path",
        "scaler_path",
        "prediction_path",
    ]].copy()

    rep_results.to_csv(REP_RESULTS_PATH, index=False)
    selected_results.to_csv(FOLD_RESULTS_PATH, index=False)
    summary.to_csv(SUMMARY_PATH, index=False)
    histories.to_csv(HISTORY_PATH, index=False)
    selected_predictions.to_csv(PREDICTIONS_PATH, index=False)
    pd.DataFrame(class_rows).to_csv(CLASS_METRICS_PATH, index=False)
    selected_metadata.to_csv(SELECTED_REPS_PATH, index=False)
    atomic_pickle_dump(confusion_matrices, CONFUSIONS_PATH)
    return selected_results, summary


# ============================================================
# EXECUCAO LOAO
# ============================================================

print("=" * 70)
print("NOTEBOOK 05 - MLP PYTORCH SOBRE FEATURES RESNET-50 (LOAO)")
print("=" * 70)
print("Device:", DEVICE)
print("Raiz do projeto:", PROJECT_ROOT)
print("Experimentos:", ", ".join(EXPERIMENTS))
print("Repeticoes por fold:", N_REPS)
print("Checkpoint:", CHECKPOINT_PATH)

assignments = pd.read_csv(ASSIGNMENTS_PATH, dtype={"test_mice_id": str})
if FOLDS_TO_RUN is not None:
    assignments = assignments[assignments["outer_fold"].isin(FOLDS_TO_RUN)]

state = load_checkpoint()
completed = set(state["completed"])

for assignment in assignments.itertuples(index=False):
    fold = int(assignment.outer_fold)
    test_mouse = str(assignment.test_mice_id)
    feature_path = os.path.join(
        FEATURES_ROOT, f"fold_{fold:02d}", "features_resnet50.pkl"
    )
    ensure_exists(feature_path, f"Features do fold {fold}")
    feature_df = pd.read_pickle(feature_path)
    feature_df["mice_id"] = feature_df["mice_id"].astype(str)
    feature_columns = [
        column for column in feature_df.columns if column.startswith("feat_")
    ]
    input_dim = len(feature_columns)
    if input_dim == 0:
        raise RuntimeError(f"Fold {fold}: nenhuma feature encontrada.")

    fit_df = feature_df[
        feature_df["cnn_role"] == "fine_tune_train"
    ].copy()
    val_df = feature_df[
        feature_df["cnn_role"] == "fine_tune_validation"
    ].copy()
    test_df = feature_df[
        feature_df["outer_role"] == "test"
    ].copy()

    fit_mice = set(fit_df["mice_id"])
    val_mice = set(val_df["mice_id"])
    test_mice = set(test_df["mice_id"])
    if fit_mice.intersection(val_mice):
        raise RuntimeError(f"Fold {fold}: rato repetido em fit e validacao.")
    if fit_mice.intersection(test_mice) or val_mice.intersection(test_mice):
        raise RuntimeError(f"Fold {fold}: rato de teste entrou no treinamento.")
    if test_mice != {test_mouse}:
        raise RuntimeError(f"Fold {fold}: rato de teste inconsistente.")

    print("\n" + "=" * 70)
    print(f"FOLD {fold:02d} | RATO DE TESTE: {test_mouse}")
    print("=" * 70)
    print(
        f"Fit: {len(fit_df):,} ({len(fit_mice)} ratos) | "
        f"Validacao: {len(val_df):,} ({len(val_mice)} ratos) | "
        f"Teste: {len(test_df):,} (1 rato)"
    )

    X_fit_base = fit_df[feature_columns]
    X_val_base = val_df[feature_columns]
    X_test_base = test_df[feature_columns]

    for experiment, cfg in EXPERIMENTS.items():
        labels = cfg["labels"]
        label_column = cfg["label_column"]
        y_fit_base = fit_df[label_column].astype(int).to_numpy()
        y_val = val_df[label_column].astype(int).to_numpy()
        y_test = test_df[label_column].astype(int).to_numpy()
        num_classes = len(labels)

        scaler = StandardScaler()
        X_fit_scaled_base = scaler.fit_transform(X_fit_base)
        X_val_scaled = scaler.transform(X_val_base)
        X_test_scaled = scaler.transform(X_test_base)

        scaler_dir = os.path.join(SCALERS_DIR, f"fold_{fold:02d}")
        model_dir = os.path.join(MODELS_DIR, f"fold_{fold:02d}")
        os.makedirs(scaler_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)
        scaler_path = os.path.join(scaler_dir, f"{experiment}_scaler.pkl")
        atomic_pickle_dump(scaler, scaler_path)

        print("\n" + "-" * 70)
        print("EXPERIMENTO:", experiment)
        print("Fit:", pd.Series(y_fit_base).value_counts().sort_index().to_dict())
        print("Validacao:", pd.Series(y_val).value_counts().sort_index().to_dict())
        print("Teste:", pd.Series(y_test).value_counts().sort_index().to_dict())

        for rep in range(1, N_REPS + 1):
            key = completion_key(fold, experiment, rep)
            if key in completed:
                print(f"[PULANDO] {key} ja concluido.")
                continue

            seed = RANDOM_STATE + fold * 100 + rep
            set_seed(seed)
            X_fit_scaled = X_fit_scaled_base
            y_fit = y_fit_base
            if cfg["oversample"]:
                X_fit_scaled, y_fit = random_oversample(
                    X_fit_scaled_base, y_fit_base, random_state=seed
                )

            if cfg["class_weight"]:
                class_counts = (
                    pd.Series(y_fit)
                    .value_counts()
                    .reindex(labels, fill_value=0)
                    .to_numpy()
                )
                if (class_counts == 0).any():
                    raise RuntimeError(
                        f"Fold {fold}, {experiment}: classe ausente no fit."
                    )
                class_weights = len(y_fit) / (num_classes * class_counts)
                weight_tensor = torch.tensor(
                    class_weights, dtype=torch.float32, device=DEVICE
                )
            else:
                weight_tensor = None

            train_loader = make_loader(X_fit_scaled, y_fit, shuffle=True)
            val_loader = make_loader(X_val_scaled, y_val, shuffle=False)
            test_loader = make_loader(X_test_scaled, y_test, shuffle=False)

            model = MLPClassifier(input_dim, num_classes).to(DEVICE)
            criterion = nn.CrossEntropyLoss(weight=weight_tensor)
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=LEARNING_RATE,
                weight_decay=WEIGHT_DECAY,
            )

            best_val_balanced_accuracy = -1.0
            best_state = None
            patience_counter = 0
            history = []

            print(f"Repeticao {rep}/{N_REPS}")
            for epoch in range(1, EPOCHS + 1):
                train_loss = train_one_epoch(
                    model, train_loader, criterion, optimizer
                )
                val_true, val_pred, _ = predict(model, val_loader)
                val_metrics = calculate_metrics(val_true, val_pred, labels)
                history.append({
                    "outer_fold": fold,
                    "test_mice_id": test_mouse,
                    "experiment": experiment,
                    "rep": rep,
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_accuracy": val_metrics["accuracy"],
                    "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                    "val_f1_macro": val_metrics["f1_macro"],
                })

                if val_metrics["balanced_accuracy"] > best_val_balanced_accuracy:
                    best_val_balanced_accuracy = val_metrics["balanced_accuracy"]
                    best_state = copy.deepcopy(model.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1

                if epoch == 1 or epoch % 10 == 0:
                    print(
                        f"Epoch {epoch:03d} | loss={train_loss:.4f} | "
                        f"val_balanced_accuracy="
                        f"{val_metrics['balanced_accuracy']:.4f}"
                    )
                if patience_counter >= PATIENCE:
                    print(
                        f"Early stopping na epoch {epoch} | "
                        f"melhor val={best_val_balanced_accuracy:.4f}"
                    )
                    break

            model.load_state_dict(best_state)
            test_true, test_pred, test_prob = predict(model, test_loader)
            test_metrics = calculate_metrics(test_true, test_pred, labels)
            precision, recall, f1_values, _ = precision_recall_fscore_support(
                test_true, test_pred, labels=labels, zero_division=0
            )
            heavy_index = (
                cfg["class_names"].index("heavy+severe")
                if "heavy+severe" in cfg["class_names"]
                else None
            )

            model_path = os.path.join(
                model_dir, f"{experiment}_rep_{rep}.pt"
            )
            atomic_torch_save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_dim": input_dim,
                    "num_classes": num_classes,
                    "outer_fold": fold,
                    "test_mice_id": test_mouse,
                    "experiment": experiment,
                    "rep": rep,
                    "labels": labels,
                    "class_names": cfg["class_names"],
                    "best_val_balanced_accuracy": best_val_balanced_accuracy,
                },
                model_path,
            )

            rep_prediction_dir = os.path.join(
                REP_PREDICTIONS_DIR, f"fold_{fold:02d}"
            )
            os.makedirs(rep_prediction_dir, exist_ok=True)
            prediction_path = os.path.join(
                rep_prediction_dir, f"{experiment}_rep_{rep}.pkl"
            )
            prediction_rows = []
            for image_index, (filename, true_label, predicted_label) in enumerate(
                zip(test_df["filename"], test_true, test_pred)
            ):
                prediction_row = {
                    "outer_fold": fold,
                    "test_mice_id": test_mouse,
                    "experiment": experiment,
                    "rep": rep,
                    "filename": filename,
                    "y_true": int(true_label),
                    "y_pred": int(predicted_label),
                }
                for class_index, probability in enumerate(test_prob[image_index]):
                    prediction_row[f"prob_class_{class_index}"] = float(probability)
                prediction_rows.append(prediction_row)
            prediction_df = pd.DataFrame(prediction_rows)
            temp_prediction_path = f"{prediction_path}.tmp"
            prediction_df.to_pickle(temp_prediction_path)
            os.replace(temp_prediction_path, prediction_path)

            state["rep_results"].append({
                "outer_fold": fold,
                "test_mice_id": test_mouse,
                "experiment": experiment,
                "rep": rep,
                **test_metrics,
                "heavy_severe_precision": (
                    float(precision[heavy_index]) if heavy_index is not None else np.nan
                ),
                "heavy_severe_recall": (
                    float(recall[heavy_index]) if heavy_index is not None else np.nan
                ),
                "heavy_severe_f1": (
                    float(f1_values[heavy_index]) if heavy_index is not None else np.nan
                ),
                "num_classes": num_classes,
                "class_weight": cfg["class_weight"],
                "oversampling": cfg["oversample"],
                "best_val_balanced_accuracy": best_val_balanced_accuracy,
                "model_path": model_path,
                "scaler_path": scaler_path,
                "prediction_path": prediction_path,
            })
            state["histories"].extend(history)

            state["completed"].append(key)
            completed.add(key)
            atomic_pickle_dump(state, CHECKPOINT_PATH)

            print(
                f"Teste: balanced_accuracy="
                f"{test_metrics['balanced_accuracy']:.4f} | "
                f"precision_macro={test_metrics['precision_macro']:.4f} | "
                f"recall_macro={test_metrics['recall_macro']:.4f} | "
                f"f1_macro={test_metrics['f1_macro']:.4f}"
            )
            print(
                f"Checkpoint: {len(state['completed'])}/"
                f"{len(assignments) * len(EXPERIMENTS) * N_REPS}"
            )


# ============================================================
# FINALIZACAO
# ============================================================

expected_keys = {
    completion_key(fold, experiment, rep)
    for fold in assignments["outer_fold"]
    for experiment in EXPERIMENTS
    for rep in range(1, N_REPS + 1)
}
missing_keys = expected_keys.difference(completed)

if missing_keys:
    print("\nExecucao parcial. Faltam", len(missing_keys), "repeticoes.")
    print("Execute novamente para continuar do checkpoint.")
else:
    fold_results, summary = save_final_outputs(state)
    print("\n" + "=" * 70)
    print("NOTEBOOK 05 FINALIZADO")
    print("=" * 70)
    print("Resultados por repeticao:", REP_RESULTS_PATH)
    print("Resultados por rato:", FOLD_RESULTS_PATH)
    print("Resumo LOAO da MLP:", SUMMARY_PATH)
    print("Repeticoes selecionadas:", SELECTED_REPS_PATH)
    print("Predicoes:", PREDICTIONS_PATH)
    print("Metricas por classe:", CLASS_METRICS_PATH)
    print("\nResumo principal:")
    print(
        summary[[
            "experiment",
            "balanced_accuracy_mean",
            "balanced_accuracy_std",
            "precision_macro_mean",
            "recall_macro_mean",
            "f1_macro_mean",
        ]].sort_values("balanced_accuracy_mean", ascending=False)
        .round(4)
        .to_string(index=False)
    )
