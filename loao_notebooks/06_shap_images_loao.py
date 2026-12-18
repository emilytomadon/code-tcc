# ============================================================
# NOTEBOOK 06 - SHAP DIRETO NAS IMAGENS COM LOAO
# Pipeline unificado: imagem -> ResNet-50 do fold -> LR -> proba
# ============================================================

import json
import os
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
from PIL import Image as PILImage
from torchvision import transforms
from torchvision.models import resnet50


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
            "Execute primeiro os Notebooks 02 e 03 LOAO."
        )


IMG_DIR = project_path("data", "images")
LOAO_ROOT = project_path("outputs", "loao")
FEATURES_ROOT = os.path.join(LOAO_ROOT, "features")
EXTRACTORS_ROOT = os.path.join(LOAO_ROOT, "feature_extractors")
MODELS_DIR = os.path.join(LOAO_ROOT, "models")
FOLD_RESULTS_PATH = os.path.join(MODELS_DIR, "outer_fold_results.csv")
PREDICTIONS_PATH = os.path.join(MODELS_DIR, "outer_fold_predictions.csv")
SAVED_MODELS_DIR = os.path.join(MODELS_DIR, "saved_models")
OUTPUT_ROOT = os.path.join(LOAO_ROOT, "shap_images")

for path, description in [
    (IMG_DIR, "Diretorio de imagens"),
    (FOLD_RESULTS_PATH, "Resultados LOAO por rato"),
    (PREDICTIONS_PATH, "Predicoes LOAO"),
    (SAVED_MODELS_DIR, "Modelos LR por fold"),
    (FEATURES_ROOT, "Features LOAO"),
    (EXTRACTORS_ROOT, "Extratoras LOAO"),
]:
    ensure_exists(path, description)

os.makedirs(OUTPUT_ROOT, exist_ok=True)

MODEL_NAME = "LR"
SCENARIOS = {
    "4classes": {
        "label_column": "label_4classes",
        "labels": [0, 1, 2, 3],
        "label_names": {
            0: "warm-up",
            1: "moderate",
            2: "heavy",
            3: "severe",
        },
    },
    "merge23": {
        "label_column": "label_3classes",
        "labels": [0, 1, 2],
        "label_names": {
            0: "warm-up",
            1: "moderate",
            2: "heavy+severe",
        },
    },
}

IMAGE_SIZE = 224
RESIZE_SIZE = 232
N_BACKGROUND = 6
# Mais avaliacoes refinam a particao espacial e diminuem os blocos.
MAX_EVALS = 8000
SHAP_BATCH_SIZE = 32
RANDOM_STATE = 42
SHOW_PLOTS = True
SKIP_IF_EXISTS = True
RUN_VERSION = "notebook06_shap_loao_v1"

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    else "cpu"
)


# ============================================================
# TRANSFORMACAO, EXTRATORA E WRAPPER
# ============================================================

visual_transform = transforms.Compose([
    transforms.Resize(RESIZE_SIZE),
    transforms.CenterCrop(IMAGE_SIZE),
])


def load_image(filename):
    image_path = os.path.join(IMG_DIR, filename)
    image = PILImage.open(image_path).convert("RGB")
    image = visual_transform(image)
    return np.asarray(image, dtype=np.float32) / 255.0


def load_feature_extractor(path, expected_fold):
    checkpoint = torch.load(path, map_location=DEVICE)
    if int(checkpoint["outer_fold"]) != int(expected_fold):
        raise RuntimeError("A extratora pertence a outro fold externo.")
    extractor = resnet50(weights=None)
    extractor.fc = nn.Identity()
    extractor.load_state_dict(checkpoint["model_state_dict"])
    return extractor.to(DEVICE).eval(), checkpoint


class ImgPipelineWrapper:
    """Imagem bruta -> ResNet-50 -> features -> LR predict_proba."""

    def __init__(self, feature_extractor, sklearn_model, feature_columns, device):
        self.feature_extractor = feature_extractor.to(device).eval()
        self.sklearn_model = sklearn_model
        self.feature_columns = list(feature_columns)
        self.device = device
        self.mean = torch.tensor(
            [0.485, 0.456, 0.406], dtype=torch.float32, device=device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.229, 0.224, 0.225], dtype=torch.float32, device=device
        ).view(1, 3, 1, 1)

    def _to_tensor(self, values):
        if isinstance(values, np.ndarray):
            values = np.asarray(values, dtype=np.float32)
            if values.ndim == 3:
                values = values[None, ...]
            if values.shape[-1] == 3:
                values = values.transpose(0, 3, 1, 2)
            tensor = torch.tensor(values.copy(), dtype=torch.float32)
        else:
            tensor = values.detach().clone().float()
            if tensor.ndim == 3:
                tensor = tensor.unsqueeze(0)
            if tensor.shape[-1] == 3:
                tensor = tensor.permute(0, 3, 1, 2)

        if tensor.max() > 2.0:
            tensor = tensor / 255.0
        tensor = tensor.to(self.device)
        return (tensor - self.mean) / self.std

    def __call__(self, values):
        tensor = self._to_tensor(values)
        with torch.no_grad():
            features = self.feature_extractor(tensor)
            features = torch.flatten(features, start_dim=1).cpu().numpy()
        feature_frame = pd.DataFrame(
            features, columns=self.feature_columns
        )
        return self.sklearn_model.predict_proba(feature_frame)


def get_classes(model):
    classes = getattr(model, "classes_", None)
    if classes is None and hasattr(model, "named_steps"):
        classes = list(model.named_steps.values())[-1].classes_
    if classes is None:
        raise RuntimeError("Nao foi possivel identificar as classes do modelo.")
    return np.asarray(classes, dtype=int)


# ============================================================
# ESCOLHA PRE-DEFINIDA DE UM FOLD REPRESENTATIVO
# ============================================================

def fold_has_required_examples(predictions, fold):
    for scenario, config in SCENARIOS.items():
        subset = predictions[
            (predictions["outer_fold"] == fold)
            & (predictions["scenario"] == scenario)
            & (predictions["model"] == MODEL_NAME)
        ]
        for class_id in config["labels"]:
            class_rows = subset[subset["y_true"] == class_id]
            if class_rows.empty:
                return False
            if not (class_rows["y_pred"] == class_id).any():
                return False
            if not (class_rows["y_pred"] != class_id).any():
                return False
    return True


def choose_representative_fold(results, predictions):
    subset = results[
        (results["model"] == MODEL_NAME)
        & (results["scenario"].isin(SCENARIOS))
    ].copy()
    counts = subset.groupby("scenario")["outer_fold"].nunique()
    if len(counts) != len(SCENARIOS) or counts.nunique() != 1:
        raise RuntimeError("Os resultados LOAO ainda estao incompletos.")

    fold_scores = (
        subset.pivot(
            index=["outer_fold", "test_mice_id"],
            columns="scenario",
            values="balanced_accuracy",
        )
        .reset_index()
    )
    fold_scores["mean_balanced_accuracy"] = fold_scores[
        list(SCENARIOS)
    ].mean(axis=1)
    median_score = fold_scores["mean_balanced_accuracy"].median()
    fold_scores["distance_to_median"] = (
        fold_scores["mean_balanced_accuracy"] - median_score
    ).abs()
    fold_scores["has_correct_and_error_per_class"] = fold_scores[
        "outer_fold"
    ].map(lambda fold: fold_has_required_examples(predictions, fold))

    eligible = fold_scores[
        fold_scores["has_correct_and_error_per_class"]
    ]
    candidate_table = eligible if not eligible.empty else fold_scores
    selected = candidate_table.sort_values(
        ["distance_to_median", "outer_fold"]
    ).iloc[0]
    return int(selected["outer_fold"]), str(selected["test_mice_id"]), fold_scores


# ============================================================
# BACKGROUND E IMAGENS EXPLICADAS
# ============================================================

def select_background(feature_df, label_column, labels, n_total, seed):
    train_df = feature_df[feature_df["outer_role"] == "train"].copy()
    base = n_total // len(labels)
    remainder = n_total % len(labels)
    selected_parts = []

    for position, class_id in enumerate(labels):
        n_class = base + (1 if position < remainder else 0)
        candidates = train_df[train_df[label_column] == class_id]
        if len(candidates) < n_class:
            raise RuntimeError(
                f"Background insuficiente para a classe {class_id}."
            )
        selected_parts.append(
            candidates.sample(
                n=n_class,
                replace=False,
                random_state=seed + int(class_id),
            )
        )
    return pd.concat(selected_parts, ignore_index=True)


def prepare_test_predictions(feature_df, model, feature_columns, config):
    test_df = feature_df[
        feature_df["outer_role"] == "test"
    ].copy().reset_index(drop=True)
    probabilities = model.predict_proba(test_df[feature_columns])
    classes = get_classes(model)
    predictions = classes[np.argmax(probabilities, axis=1)]
    label_column = config["label_column"]

    test_df["label"] = test_df[label_column].astype(int)
    test_df["pred_label"] = predictions
    test_df["correct"] = test_df["label"] == predictions
    test_df["max_probability"] = np.max(probabilities, axis=1)
    for output_index, class_id in enumerate(classes):
        test_df[f"proba_class_{class_id}"] = probabilities[:, output_index]
    return test_df, classes


def choose_representative_examples(test_df, classes):
    selected = []
    for class_id in classes:
        class_rows = test_df[test_df["label"] == int(class_id)]
        for correct, selection_type in [(True, "correct"), (False, "incorrect")]:
            subset = class_rows[class_rows["correct"] == correct].copy()
            if subset.empty:
                print(
                    f"AVISO: nenhum exemplo {selection_type} "
                    f"para a classe {class_id}."
                )
                continue
            median_probability = subset["max_probability"].median()
            subset["distance_to_group_median"] = (
                subset["max_probability"] - median_probability
            ).abs()
            row = subset.sort_values(
                ["distance_to_group_median", "filename"]
            ).iloc[0].copy()
            row["selection_type"] = selection_type
            selected.append(row)

    if not selected:
        raise RuntimeError("Nenhuma imagem foi selecionada para o SHAP.")
    return pd.DataFrame(selected).reset_index(drop=True)


# ============================================================
# FIGURAS
# ============================================================

def save_image_grid(images, dataframe, names, path, title, label_column):
    columns = 3
    rows = int(np.ceil(len(images) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(11, 3.7 * rows))
    axes = np.asarray(axes).reshape(-1)
    for index, axis in enumerate(axes):
        axis.axis("off")
        if index >= len(images):
            continue
        row = dataframe.iloc[index]
        axis.imshow(images[index])
        label = int(row[label_column])
        axis.set_title(f"{row['filename']}\n{names[label]}")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig)


def save_selected_grid(images, selected_df, names, path):
    columns = 2
    rows = int(np.ceil(len(images) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(8, 4 * rows))
    axes = np.asarray(axes).reshape(-1)
    for index, axis in enumerate(axes):
        axis.axis("off")
        if index >= len(images):
            continue
        row = selected_df.iloc[index]
        true_name = names[int(row["label"])]
        predicted_name = names[int(row["pred_label"])]
        result = "ACERTO" if bool(row["correct"]) else "ERRO"
        axis.imshow(images[index])
        axis.set_title(
            f"{result} | real: {true_name}\n"
            f"predita: {predicted_name} | p={row['max_probability']:.3f}"
        )
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig)


def save_predicted_class_maps(
    shap_values, images, selected_df, classes, names, path
):
    values = shap_values.values
    if values.ndim != 5:
        raise ValueError(f"Formato SHAP inesperado: {values.shape}")

    rows = len(images)
    fig, axes = plt.subplots(rows, 2, figsize=(8, 3.6 * rows))
    if rows == 1:
        axes = np.asarray([axes])

    for index in range(rows):
        row = selected_df.iloc[index]
        predicted_class = int(row["pred_label"])
        output_index = int(np.where(classes == predicted_class)[0][0])
        heatmap = values[index, :, :, :, output_index].sum(axis=2)
        limit = np.percentile(np.abs(heatmap), 99)
        if not np.isfinite(limit) or limit == 0:
            limit = 1.0

        true_name = names[int(row["label"])]
        predicted_name = names[predicted_class]
        result = "ACERTO" if bool(row["correct"]) else "ERRO"
        axes[index, 0].imshow(images[index])
        axes[index, 0].set_title(
            f"{result} | real: {true_name}\npredita: {predicted_name}"
        )
        axes[index, 0].axis("off")

        axes[index, 1].imshow(images[index], alpha=0.35)
        image_plot = axes[index, 1].imshow(
            heatmap,
            cmap="bwr",
            vmin=-limit,
            vmax=limit,
            alpha=0.75,
            interpolation="bilinear",
        )
        axes[index, 1].set_title(f"SHAP para {predicted_name}")
        axes[index, 1].axis("off")
        fig.colorbar(image_plot, ax=axes[index, 1], fraction=0.046, pad=0.04)

    fig.suptitle("Vermelho: aumenta a probabilidade | Azul: reduz", y=1.002)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig)


# ============================================================
# EXECUCAO
# ============================================================

print("=" * 70)
print("NOTEBOOK 06 - SHAP DIRETO NAS IMAGENS COM LOAO")
print("=" * 70)
print("Device:", DEVICE)
print("Raiz do projeto:", PROJECT_ROOT)
print("Modelo explicado:", MODEL_NAME)
print("Background: media de", N_BACKGROUND, "imagens do treino")
print("MAX_EVALS:", MAX_EVALS)

results = pd.read_csv(FOLD_RESULTS_PATH, dtype={"test_mice_id": str})
saved_predictions = pd.read_csv(
    PREDICTIONS_PATH, dtype={"test_mice_id": str}
)
selected_fold, test_mouse, fold_scores = choose_representative_fold(
    results, saved_predictions
)

fold_output_dir = os.path.join(OUTPUT_ROOT, f"fold_{selected_fold:02d}")
os.makedirs(fold_output_dir, exist_ok=True)
fold_scores.to_csv(
    os.path.join(fold_output_dir, "representative_fold_selection.csv"),
    index=False,
)

print("\nFold representativo selecionado:", selected_fold)
print("Rato de teste:", test_mouse)
print("Criterio: desempenho medio da LR mais proximo da mediana LOAO")

feature_path = os.path.join(
    FEATURES_ROOT, f"fold_{selected_fold:02d}", "features_resnet50.pkl"
)
extractor_path = os.path.join(
    EXTRACTORS_ROOT,
    f"fold_{selected_fold:02d}",
    "resnet50_feature_extractor.pt",
)
ensure_exists(feature_path, "Features do fold representativo")
ensure_exists(extractor_path, "Extratora do fold representativo")

feature_df = pd.read_pickle(feature_path)
feature_df["mice_id"] = feature_df["mice_id"].astype(str)
feature_extractor, extractor_checkpoint = load_feature_extractor(
    extractor_path, selected_fold
)
if str(extractor_checkpoint["test_mice_id"]) != test_mouse:
    raise RuntimeError("Rato de teste inconsistente na extratora.")

for scenario, config in SCENARIOS.items():
    print("\n" + "=" * 70)
    print(f"SHAP: {scenario} | FOLD {selected_fold:02d}")
    print("=" * 70)

    output_dir = os.path.join(fold_output_dir, scenario)
    os.makedirs(output_dir, exist_ok=True)
    shap_values_path = os.path.join(output_dir, "shap_values.pkl")
    if SKIP_IF_EXISTS and os.path.exists(shap_values_path):
        print("SHAP ja concluido, pulando:", shap_values_path)
        continue

    model_path = os.path.join(
        SAVED_MODELS_DIR,
        f"fold_{selected_fold:02d}_{scenario}_{MODEL_NAME}.pkl",
    )
    ensure_exists(model_path, f"Modelo {scenario} | {MODEL_NAME}")
    with open(model_path, "rb") as file:
        saved_model = pickle.load(file)
    model = saved_model["model"]
    feature_columns = saved_model["feature_columns"]
    if int(saved_model["outer_fold"]) != selected_fold:
        raise RuntimeError("O modelo LR pertence a outro fold.")
    if not hasattr(model, "predict_proba"):
        raise TypeError("A Logistic Regression nao possui predict_proba.")

    test_predictions, classes = prepare_test_predictions(
        feature_df, model, feature_columns, config
    )
    selected_df = choose_representative_examples(test_predictions, classes)
    images = np.stack([
        load_image(filename) for filename in selected_df["filename"]
    ])

    background_df = select_background(
        feature_df=feature_df,
        label_column=config["label_column"],
        labels=config["labels"],
        n_total=N_BACKGROUND,
        seed=RANDOM_STATE + selected_fold,
    )
    background_images = np.stack([
        load_image(filename) for filename in background_df["filename"]
    ])
    background_mean = background_images.mean(axis=0).astype(np.float32)

    display_columns = [
        "filename",
        "label",
        "pred_label",
        "correct",
        "selection_type",
        "max_probability",
    ] + [f"proba_class_{class_id}" for class_id in classes]
    selected_df[display_columns].to_csv(
        os.path.join(output_dir, "selected_correct_incorrect.csv"),
        index=False,
    )
    background_df[[
        "filename", "mice_id", config["label_column"]
    ]].to_csv(
        os.path.join(output_dir, "background_images.csv"), index=False
    )

    print("\nImagens explicadas:")
    print(selected_df[display_columns].round(4).to_string(index=False))
    print("\nBackground selecionado:")
    print(
        background_df[[
            "filename", "mice_id", config["label_column"]
        ]].to_string(index=False)
    )

    save_selected_grid(
        images,
        selected_df,
        config["label_names"],
        os.path.join(output_dir, "selected_correct_incorrect.png"),
    )
    save_image_grid(
        background_images,
        background_df,
        config["label_names"],
        os.path.join(output_dir, "background_images.png"),
        "Background do SHAP (somente imagens do treino)",
        config["label_column"],
    )
    PILImage.fromarray(
        np.clip(background_mean * 255, 0, 255).astype(np.uint8)
    ).save(os.path.join(output_dir, "background_mean.png"))

    pipeline = ImgPipelineWrapper(
        feature_extractor, model, feature_columns, DEVICE
    )
    direct_probabilities = pipeline(images)
    direct_classes = classes[np.argmax(direct_probabilities, axis=1)]
    if not np.array_equal(
        direct_classes, selected_df["pred_label"].to_numpy()
    ):
        raise RuntimeError(
            "As predicoes das imagens diferem das features salvas. "
            "Verifique a transformacao da ResNet-50."
        )

    output_names = [
        config["label_names"][int(class_id)] for class_id in classes
    ]
    # O array medio das seis imagens e usado para preencher regioes ocultadas.
    masker = shap.maskers.Image(background_mean)
    explainer = shap.Explainer(
        pipeline,
        masker,
        algorithm="partition",
        output_names=output_names,
        seed=RANDOM_STATE,
    )

    print(
        f"Calculando SHAP para {len(images)} imagens | "
        f"max_evals={MAX_EVALS} | batch_size={SHAP_BATCH_SIZE}"
    )
    shap_values = explainer(
        images,
        max_evals=MAX_EVALS,
        batch_size=SHAP_BATCH_SIZE,
    )

    shap.image_plot(shap_values, show=False)
    plt.savefig(
        os.path.join(output_dir, "shap_all_classes.png"),
        dpi=300,
        bbox_inches="tight",
    )
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close()

    save_predicted_class_maps(
        shap_values,
        images,
        selected_df,
        classes,
        config["label_names"],
        os.path.join(output_dir, "shap_predicted_class.png"),
    )

    temp_shap_path = f"{shap_values_path}.tmp"
    with open(temp_shap_path, "wb") as file:
        pickle.dump(shap_values, file)
    os.replace(temp_shap_path, shap_values_path)

    with open(
        os.path.join(output_dir, "shap_config.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            {
                "run_version": RUN_VERSION,
                "outer_fold": selected_fold,
                "test_mice_id": test_mouse,
                "scenario": scenario,
                "model": MODEL_NAME,
                "classes": classes.tolist(),
                "output_names": output_names,
                "selection": (
                    "one median-confidence correct and incorrect example "
                    "per true class"
                ),
                "fold_selection": (
                    "LR mean balanced accuracy across 4classes and merge23 "
                    "closest to the LOAO median"
                ),
                "background": (
                    "pixelwise mean of six training images balanced by class"
                ),
                "max_evals": MAX_EVALS,
                "batch_size": SHAP_BATCH_SIZE,
                "pipeline": (
                    "image -> fold-specific ResNet-50 -> "
                    "fold-specific Logistic Regression -> predict_proba"
                ),
            },
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("Arquivos salvos em:", output_dir)

print("\n" + "=" * 70)
print("NOTEBOOK 06 FINALIZADO")
print("=" * 70)
print("Saidas em:", fold_output_dir)

