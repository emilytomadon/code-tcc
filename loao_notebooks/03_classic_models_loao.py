# ============================================================
# NOTEBOOK 03 - MODELOS CLASSICOS COM LOAO
# Grid Search interno agrupado por rato + checkpoint
# ============================================================

import json
import os
import pickle
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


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
OUTPUT_DIR = os.path.join(LOAO_ROOT, "models")
SAVED_MODELS_DIR = os.path.join(OUTPUT_DIR, "saved_models")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(SAVED_MODELS_DIR, exist_ok=True)

ensure_exists(FEATURES_ROOT, "Diretorio de features LOAO")
ensure_exists(ASSIGNMENTS_PATH, "Folds LOAO")

RANDOM_STATE = 42
GRID_CV = 3
N_JOBS = -1
CHECKPOINT_VERSION = "notebook03_loao_v1"
RESET_CHECKPOINT = False
# Use uma lista como [1, 2] para testar poucos folds. None executa todos.
FOLDS_TO_RUN = None
MODEL_NAMES = ["LR", "SVM", "RF"]
# LR e salvo para o SHAP. RF nao e salvo para evitar arquivos muito grandes.
SAVE_FITTED_MODELS = {"LR"}

SCENARIOS = {
    "4classes": {
        "label_column": "label_4classes",
        "labels": [0, 1, 2, 3],
        "class_names": ["warm-up", "moderate", "heavy", "severe"],
        "oversample": False,
    },
    "4classes_oversampled": {
        "label_column": "label_4classes",
        "labels": [0, 1, 2, 3],
        "class_names": ["warm-up", "moderate", "heavy", "severe"],
        "oversample": True,
    },
    "merge23": {
        "label_column": "label_3classes",
        "labels": [0, 1, 2],
        "class_names": ["warm-up", "moderate", "heavy+severe"],
        "oversample": False,
    },
    "merge23_oversampled": {
        "label_column": "label_3classes",
        "labels": [0, 1, 2],
        "class_names": ["warm-up", "moderate", "heavy+severe"],
        "oversample": True,
    },
}

CHECKPOINT_PATH = os.path.join(OUTPUT_DIR, "notebook03_loao_checkpoint.pkl")
FOLD_RESULTS_PATH = os.path.join(OUTPUT_DIR, "outer_fold_results.csv")
SUMMARY_PATH = os.path.join(OUTPUT_DIR, "loao_summary.csv")
CLASS_METRICS_PATH = os.path.join(OUTPUT_DIR, "outer_fold_class_metrics.csv")
PREDICTIONS_PATH = os.path.join(OUTPUT_DIR, "outer_fold_predictions.csv")
SEARCH_PATH = os.path.join(OUTPUT_DIR, "hyperparameters_by_fold.csv")
INNER_FOLDS_PATH = os.path.join(OUTPUT_DIR, "inner_group_fold_check.csv")
CONFUSIONS_PATH = os.path.join(OUTPUT_DIR, "confusion_matrices_pooled.pkl")


# ============================================================
# OVERSAMPLING SOMENTE DURANTE O FIT
# ============================================================

class RandomOversamplingClassifier(ClassifierMixin, BaseEstimator):
    """Aplica random oversampling somente ao conjunto recebido em fit()."""

    def __init__(self, estimator, random_state=42):
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, X, y):
        y_array = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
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
        X_resampled = (
            X.iloc[selected]
            if hasattr(X, "iloc")
            else np.asarray(X)[selected]
        )
        y_resampled = y_array[selected]
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X_resampled, y_resampled)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        if not hasattr(self.estimator_, "predict_proba"):
            raise AttributeError("O estimador interno nao possui predict_proba.")
        return self.estimator_.predict_proba(X)


# ============================================================
# MODELOS E GRID SEARCH
# ============================================================

def get_model_search_spaces(oversample):
    base_models = {
        "LR": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(
                    max_iter=5000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                )),
            ]),
            {"lr__C": [0.01, 0.1, 1.0, 10.0], "lr__solver": ["lbfgs"]},
        ),
        "SVM": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("svm", LinearSVC(
                    class_weight="balanced",
                    max_iter=10000,
                    dual=False,
                    random_state=RANDOM_STATE,
                )),
            ]),
            {"svm__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        "RF": (
            RandomForestClassifier(
                random_state=RANDOM_STATE,
                n_jobs=1,
                class_weight="balanced",
            ),
            {
                "n_estimators": [200, 500],
                "max_depth": [None, 20],
                "min_samples_leaf": [1, 3],
                "max_features": ["sqrt"],
            },
        ),
    }

    result = {}
    for model_name, (estimator, param_grid) in base_models.items():
        if oversample:
            estimator = RandomOversamplingClassifier(
                estimator=estimator,
                random_state=RANDOM_STATE,
            )
            param_grid = {
                f"estimator__{name}": values
                for name, values in param_grid.items()
            }
        result[model_name] = {
            "estimator": estimator,
            "param_grid": param_grid,
        }
    return result


def fixed_balanced_accuracy_scorer(labels):
    return make_scorer(
        recall_score,
        labels=labels,
        average="macro",
        zero_division=0,
    )


# ============================================================
# CHECKPOINT
# ============================================================

def new_state():
    return {
        "version": CHECKPOINT_VERSION,
        "completed": [],
        "results": [],
        "class_metrics": [],
        "predictions": [],
        "search_details": [],
        "inner_fold_checks": [],
        "confusions": {},
    }


def atomic_pickle_dump(value, path):
    temp_path = f"{path}.tmp"
    with open(temp_path, "wb") as file:
        pickle.dump(value, file)
    os.replace(temp_path, path)


def load_checkpoint():
    if RESET_CHECKPOINT and os.path.exists(CHECKPOINT_PATH):
        os.remove(CHECKPOINT_PATH)
        print("Checkpoint LOAO anterior removido.")
    if not os.path.exists(CHECKPOINT_PATH):
        print("Nenhum checkpoint LOAO encontrado. Iniciando nova execucao.")
        return new_state()
    with open(CHECKPOINT_PATH, "rb") as file:
        state = pickle.load(file)
    if state.get("version") != CHECKPOINT_VERSION:
        raise RuntimeError(
            "Checkpoint incompativel. Defina RESET_CHECKPOINT=True."
        )
    print(f"Checkpoint carregado: {len(state['completed'])} treinamentos.")
    return state


def completion_key(fold, scenario, model_name):
    return f"fold_{int(fold):02d}|{scenario}|{model_name}"


def format_duration(seconds):
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}min {seconds:02d}s"
    if minutes:
        return f"{minutes}min {seconds:02d}s"
    return f"{seconds}s"


# ============================================================
# METRICAS E VALIDACOES
# ============================================================

def evaluate_predictions(y_true, y_pred, labels):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": recall_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        ),
        "precision_macro": precision_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        ),
    }


def make_inner_cv_and_checks(X, y, groups, fold, scenario, labels):
    cv = StratifiedGroupKFold(
        n_splits=GRID_CV,
        shuffle=True,
        random_state=RANDOM_STATE + int(fold),
    )
    checks = []
    for inner_fold, (fit_idx, val_idx) in enumerate(
        cv.split(X, y, groups), start=1
    ):
        fit_mice = set(groups.iloc[fit_idx])
        val_mice = set(groups.iloc[val_idx])
        overlap = fit_mice.intersection(val_mice)
        if overlap:
            raise RuntimeError(
                f"Leakage no fold externo {fold}, interno {inner_fold}."
            )
        checks.append({
            "outer_fold": int(fold),
            "scenario": scenario,
            "inner_fold": inner_fold,
            "train_mice": len(fit_mice),
            "validation_mice": len(val_mice),
            "mice_overlap": len(overlap),
            "train_samples": len(fit_idx),
            "validation_samples": len(val_idx),
            "validation_classes_present": len(set(y.iloc[val_idx])),
            "expected_classes": len(labels),
        })
    return cv, checks


def save_fitted_model(model, fold, scenario, model_name, feature_columns):
    if model_name not in SAVE_FITTED_MODELS:
        return None
    # Salva o estimador ja ajustado sem depender desta classe auxiliar
    # quando o cenario usa oversampling.
    model_to_save = (
        model.estimator_
        if isinstance(model, RandomOversamplingClassifier)
        else model
    )
    path = os.path.join(
        SAVED_MODELS_DIR,
        f"fold_{int(fold):02d}_{scenario}_{model_name}.pkl",
    )
    atomic_pickle_dump(
        {
            "model": model_to_save,
            "outer_fold": int(fold),
            "scenario": scenario,
            "model_name": model_name,
            "feature_columns": feature_columns,
        },
        path,
    )
    return path


# ============================================================
# EXPORTACAO FINAL
# ============================================================

def save_final_outputs(state):
    results = pd.DataFrame(state["results"])
    class_metrics = pd.DataFrame(state["class_metrics"])
    predictions = pd.DataFrame(state["predictions"])
    search_details = pd.DataFrame(state["search_details"])
    inner_checks = pd.DataFrame(state["inner_fold_checks"])

    results.to_csv(FOLD_RESULTS_PATH, index=False)
    class_metrics.to_csv(CLASS_METRICS_PATH, index=False)
    predictions.to_csv(PREDICTIONS_PATH, index=False)
    search_details.to_csv(SEARCH_PATH, index=False)
    inner_checks.to_csv(INNER_FOLDS_PATH, index=False)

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
        results.groupby(["scenario", "model"])[metric_columns]
        .agg(["mean", "std", "median", "min", "max"])
        .reset_index()
    )
    summary.columns = [
        "_".join(part for part in column if part)
        if isinstance(column, tuple)
        else column
        for column in summary.columns
    ]
    summary.to_csv(SUMMARY_PATH, index=False)

    pooled_confusions = {}
    for (scenario, model_name), group in predictions.groupby(
        ["scenario", "model"]
    ):
        labels = SCENARIOS[scenario]["labels"]
        pooled_confusions[(scenario, model_name)] = confusion_matrix(
            group["y_true"], group["y_pred"], labels=labels
        )
    atomic_pickle_dump(pooled_confusions, CONFUSIONS_PATH)
    return results, summary


# ============================================================
# EXECUCAO LOAO
# ============================================================

print("=" * 70)
print("NOTEBOOK 03 - MODELOS CLASSICOS COM LOAO")
print("=" * 70)
print("Raiz do projeto:", PROJECT_ROOT)
print("Modelos:", ", ".join(MODEL_NAMES))
print("Cenarios:", ", ".join(SCENARIOS))
print("Checkpoint:", CHECKPOINT_PATH)

assignments = pd.read_csv(ASSIGNMENTS_PATH, dtype={"test_mice_id": str})
if FOLDS_TO_RUN is not None:
    assignments = assignments[assignments["outer_fold"].isin(FOLDS_TO_RUN)]

state = load_checkpoint()
completed = set(state["completed"])
expected_keys = {
    completion_key(fold, scenario, model_name)
    for fold in assignments["outer_fold"]
    for scenario in SCENARIOS
    for model_name in MODEL_NAMES
}
session_start = time.perf_counter()

already_finished = len(expected_keys.intersection(completed))
print(
    f"Progresso inicial: {already_finished}/{len(expected_keys)} "
    f"({100.0 * already_finished / len(expected_keys):.1f}%)"
)

for assignment in assignments.itertuples(index=False):
    fold = int(assignment.outer_fold)
    test_mouse = str(assignment.test_mice_id)
    feature_path = os.path.join(
        FEATURES_ROOT,
        f"fold_{fold:02d}",
        "features_resnet50.pkl",
    )
    ensure_exists(feature_path, f"Features do fold {fold}")
    feature_df = pd.read_pickle(feature_path)
    feature_df["mice_id"] = feature_df["mice_id"].astype(str)
    feature_columns = [
        column for column in feature_df.columns if column.startswith("feat_")
    ]
    if not feature_columns:
        raise RuntimeError(f"Fold {fold}: nenhuma feature encontrada.")

    train_df = feature_df[feature_df["outer_role"] == "train"].copy()
    test_df = feature_df[feature_df["outer_role"] == "test"].copy()
    train_mice = set(train_df["mice_id"])
    test_mice = set(test_df["mice_id"])
    if test_mice != {test_mouse} or train_mice.intersection(test_mice):
        raise RuntimeError(f"Fold {fold}: definicao externa inconsistente.")

    print("\n" + "=" * 70)
    print(f"FOLD EXTERNO {fold:02d} | RATO DE TESTE: {test_mouse}")
    print("=" * 70)
    print(
        f"Treino: {len(train_df):,} ({len(train_mice)} ratos) | "
        f"Teste: {len(test_df):,} ({len(test_mice)} rato)"
    )

    X_train = train_df[feature_columns]
    X_test = test_df[feature_columns]
    groups_train = train_df["mice_id"]

    for scenario, scenario_cfg in SCENARIOS.items():
        label_column = scenario_cfg["label_column"]
        labels = scenario_cfg["labels"]
        class_names = scenario_cfg["class_names"]
        y_train = train_df[label_column].astype(int)
        y_test = test_df[label_column].astype(int)

        print("\n" + "-" * 70)
        print("CENARIO:", scenario)
        print("Distribuicao treino:", y_train.value_counts().sort_index().to_dict())
        print("Distribuicao teste:", y_test.value_counts().sort_index().to_dict())

        cv, checks = make_inner_cv_and_checks(
            X_train,
            y_train,
            groups_train,
            fold,
            scenario,
            labels,
        )
        existing_check_keys = {
            (row["outer_fold"], row["scenario"], row["inner_fold"])
            for row in state["inner_fold_checks"]
        }
        for row in checks:
            key = (row["outer_fold"], row["scenario"], row["inner_fold"])
            if key not in existing_check_keys:
                state["inner_fold_checks"].append(row)

        model_spaces = get_model_search_spaces(
            oversample=scenario_cfg["oversample"]
        )
        for model_name in MODEL_NAMES:
            key = completion_key(fold, scenario, model_name)
            if key in completed:
                print(f"[PULANDO] {key} ja concluido.")
                continue

            cfg = model_spaces[model_name]
            model_start = time.perf_counter()
            print(
                f"Treinando {model_name}... | inicio: "
                f"{datetime.now().strftime('%d/%m/%Y %H:%M:%S')}"
            )
            search = GridSearchCV(
                estimator=cfg["estimator"],
                param_grid=cfg["param_grid"],
                scoring=fixed_balanced_accuracy_scorer(labels),
                cv=cv,
                n_jobs=N_JOBS,
                refit=True,
                verbose=1,
                error_score="raise",
            )
            search.fit(X_train, y_train, groups=groups_train)
            model = search.best_estimator_
            y_pred = model.predict(X_test)
            metrics = evaluate_predictions(y_test, y_pred, labels)

            precision, recall, f1_values, support = (
                precision_recall_fscore_support(
                    y_test,
                    y_pred,
                    labels=labels,
                    zero_division=0,
                )
            )
            for index, class_id in enumerate(labels):
                state["class_metrics"].append({
                    "outer_fold": fold,
                    "test_mice_id": test_mouse,
                    "scenario": scenario,
                    "model": model_name,
                    "class_id": class_id,
                    "class_name": class_names[index],
                    "precision": float(precision[index]),
                    "recall": float(recall[index]),
                    "f1_score": float(f1_values[index]),
                    "support": int(support[index]),
                })

            heavy_index = (
                class_names.index("heavy+severe")
                if "heavy+severe" in class_names
                else None
            )
            state["results"].append({
                "outer_fold": fold,
                "test_mice_id": test_mouse,
                "scenario": scenario,
                "model": model_name,
                **metrics,
                "heavy_severe_precision": (
                    float(precision[heavy_index]) if heavy_index is not None else np.nan
                ),
                "heavy_severe_recall": (
                    float(recall[heavy_index]) if heavy_index is not None else np.nan
                ),
                "heavy_severe_f1": (
                    float(f1_values[heavy_index]) if heavy_index is not None else np.nan
                ),
                "num_classes": len(labels),
                "oversampling": scenario_cfg["oversample"],
                "best_cv_balanced_accuracy": float(search.best_score_),
                "best_params": json.dumps(
                    search.best_params_, ensure_ascii=False
                ),
            })

            for filename, true_label, predicted_label in zip(
                test_df["filename"], y_test, y_pred
            ):
                state["predictions"].append({
                    "outer_fold": fold,
                    "test_mice_id": test_mouse,
                    "filename": filename,
                    "scenario": scenario,
                    "model": model_name,
                    "y_true": int(true_label),
                    "y_pred": int(predicted_label),
                })

            state["search_details"].append({
                "outer_fold": fold,
                "test_mice_id": test_mouse,
                "scenario": scenario,
                "model": model_name,
                "cv_strategy": "StratifiedGroupKFold_by_mice_id",
                "cv_folds": GRID_CV,
                "scoring": "fixed_macro_recall",
                "best_cv_balanced_accuracy": float(search.best_score_),
                "best_params": json.dumps(
                    search.best_params_, ensure_ascii=False
                ),
            })

            state["confusions"][key] = confusion_matrix(
                y_test, y_pred, labels=labels
            )
            model_path = save_fitted_model(
                model, fold, scenario, model_name, feature_columns
            )
            state["completed"].append(key)
            completed.add(key)
            model_duration = time.perf_counter() - model_start
            atomic_pickle_dump(state, CHECKPOINT_PATH)

            print(
                f"{model_name}: balanced_accuracy="
                f"{metrics['balanced_accuracy']:.4f} | "
                f"precision_macro={metrics['precision_macro']:.4f} | "
                f"recall_macro={metrics['recall_macro']:.4f} | "
                f"f1_macro={metrics['f1_macro']:.4f}"
            )
            print("Melhores parametros:", search.best_params_)
            if model_path:
                print("Modelo salvo:", model_path)
            print(
                f"Checkpoint: {len(state['completed'])}/"
                f"{len(assignments) * len(SCENARIOS) * len(MODEL_NAMES)}"
            )
            finished_count = len(expected_keys.intersection(completed))
            print(
                f"Tempo {model_name}: {format_duration(model_duration)} | "
                "tempo desta sessao: "
                f"{format_duration(time.perf_counter() - session_start)}"
            )
            print(
                f"Progresso: {finished_count}/{len(expected_keys)} "
                f"({100.0 * finished_count / len(expected_keys):.1f}%)"
            )


# ============================================================
# SALVAR RESULTADOS CONSOLIDADOS
# ============================================================

missing_keys = expected_keys.difference(completed)
if missing_keys:
    print("\nExecucao parcial. Faltam", len(missing_keys), "treinamentos.")
    print("Execute novamente para continuar do checkpoint.")
else:
    results_df, summary_df = save_final_outputs(state)
    print("\n" + "=" * 70)
    print("NOTEBOOK 03 FINALIZADO")
    print("=" * 70)
    print("Resultados por rato:", FOLD_RESULTS_PATH)
    print("Resumo LOAO:", SUMMARY_PATH)
    print("Metricas por classe:", CLASS_METRICS_PATH)
    print("Predicoes:", PREDICTIONS_PATH)
    print("Hiperparametros:", SEARCH_PATH)
    print("Matrizes agregadas:", CONFUSIONS_PATH)
    print("\nResumo principal (media por rato):")
    display_columns = [
        "scenario",
        "model",
        "balanced_accuracy_mean",
        "balanced_accuracy_std",
        "precision_macro_mean",
        "recall_macro_mean",
        "f1_macro_mean",
    ]
    print(
        summary_df[display_columns]
        .sort_values(["scenario", "balanced_accuracy_mean"], ascending=[True, False])
        .round(4)
        .to_string(index=False)
    )
