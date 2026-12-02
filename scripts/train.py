
import json
import tensorflow as tf

from pathlib import Path

from data_pipeline import build_dataset
from model import build_model, compile_model


# ==========================================================
# CONFIGURACIÓN
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

CHECKPOINT_DIR = ARTIFACTS_DIR / "checkpoints"
MODELS_DIR = ARTIFACTS_DIR / "models"
LOGS_DIR = ARTIFACTS_DIR / "logs"

EPOCHS = 30
BATCH_SIZE = 16
RANDOM_SEED = 42

# Archivos de salida
CHECKPOINT_PATH = (
    CHECKPOINT_DIR / "best_model.weights.h5"
)

MODEL_PATH = (
    MODELS_DIR / "somnolencia_feature_extraction.keras"
)

HISTORY_PATH = (
    LOGS_DIR / "history.json"
)

CSV_LOG_PATH = (
    LOGS_DIR / "training_log.csv"
)

METRICS_PATH = (
    LOGS_DIR / "final_metrics.json"
)


# ==========================================================
# PREPARACIÓN DE DIRECTORIOS
# ==========================================================

def create_directories():

    for directory in [
        CHECKPOINT_DIR,
        MODELS_DIR,
        LOGS_DIR
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )


# ==========================================================
# CONSTRUCCIÓN DE DATASETS
# ==========================================================

def load_datasets():

    print("\nConstruyendo dataset de entrenamiento...")

    train_dataset = build_dataset(
        csv_filename="train.csv",
        training=True,
        batch_size=BATCH_SIZE
    )

    print("\nConstruyendo dataset de validación...")

    validation_dataset = build_dataset(
        csv_filename="validation.csv",
        training=False,
        batch_size=BATCH_SIZE
    )

    return train_dataset, validation_dataset


# ==========================================================
# CALLBACKS
# ==========================================================

def build_callbacks():

    checkpoint = tf.keras.callbacks.ModelCheckpoint(

        filepath=str(CHECKPOINT_PATH),

        monitor="val_loss",

        mode="min",

        save_best_only=True,

        save_weights_only=True,

        verbose=1
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(

        monitor="val_loss",

        mode="min",

        patience=8,

        min_delta=0.0001,

        restore_best_weights=True,

        verbose=1
    )

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(

        monitor="val_loss",

        mode="min",

        factor=0.5,

        patience=3,

        min_delta=0.0001,

        min_lr=1e-6,

        verbose=1
    )

    csv_logger = tf.keras.callbacks.CSVLogger(

        filename=str(CSV_LOG_PATH),

        append=False
    )

    return [
        checkpoint,
        early_stopping,
        reduce_lr,
        csv_logger
    ]


# ==========================================================
# GUARDAR HISTORIAL
# ==========================================================

def save_history(history):

    history_data = {

        metric: [
            float(value) for value in values
        ]

        for metric, values in history.history.items()
    }

    with open(
        HISTORY_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            history_data,
            file,
            indent=4
        )

    print("\nHistorial guardado:", HISTORY_PATH)


# ==========================================================
# EVALUACIÓN FINAL
# ==========================================================

def evaluate_model(model, train_dataset, validation_dataset):

    print("\nEvaluando modelo sobre entrenamiento...")

    train_results = model.evaluate(
        train_dataset,
        verbose=1,
        return_dict=True
    )

    print("\nEvaluando modelo sobre validación...")

    validation_results = model.evaluate(
        validation_dataset,
        verbose=1,
        return_dict=True
    )

    metrics = {

        "train": {
            key: float(value)
            for key, value in train_results.items()
        },

        "validation": {
            key: float(value)
            for key, value in validation_results.items()
        }
    }

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    print("\nMÉTRICAS FINALES")

    for dataset_name, results in metrics.items():

        print(f"\n{dataset_name.upper()}")

        for metric, value in results.items():

            print(f"{metric}: {value:.4f}")

    print("\nMétricas guardadas:", METRICS_PATH)

    return metrics


# ==========================================================
# ENTRENAMIENTO PRINCIPAL
# ==========================================================

def main():

    print("=" * 60)
    print("DETECTOR DE SOMNOLENCIA - FEATURE EXTRACTION")
    print("=" * 60)

    # Preparar entorno
    tf.keras.backend.clear_session()

    tf.keras.utils.set_random_seed(RANDOM_SEED)

    create_directories()

    # Cargar datasets
    train_dataset, validation_dataset = load_datasets()

    # Construir modelo
    print("\nConstruyendo MobileNetV2...")

    model, base_model = build_model()

    # Verificar backbone
    if base_model.trainable:

        raise RuntimeError(
            "MobileNetV2 debe permanecer congelada "
            "durante Feature Extraction."
        )

    print("\nCapas del backbone:", len(base_model.layers))

    print("Backbone entrenable:", base_model.trainable)

    # Compilar
    print("\nCompilando modelo...")

    model = compile_model(model)

    # Mostrar arquitectura
    print("\nResumen del modelo:")

    model.summary()

    # Configurar callbacks
    callbacks = build_callbacks()

    # Entrenar
    print("\nIniciando entrenamiento...")

    history = model.fit(

        train_dataset,

        validation_data=validation_dataset,

        epochs=EPOCHS,

        callbacks=callbacks,

        verbose=1
    )

    # Guardar historial
    save_history(history)

    # Recuperar los mejores pesos
    print("\nRecuperando mejores pesos...")

    model.load_weights(CHECKPOINT_PATH)

    # Guardar modelo completo
    print("\nGuardando modelo...")

    model.save(MODEL_PATH)

    print("Modelo guardado:", MODEL_PATH)

    # Evaluación final
    evaluate_model(
        model,
        train_dataset,
        validation_dataset
    )

    print("\n" + "=" * 60)
    print("ENTRENAMIENTO FINALIZADO")
    print("=" * 60)


# ==========================================================
# EJECUCIÓN
# ==========================================================

if __name__ == "__main__":

    main()
