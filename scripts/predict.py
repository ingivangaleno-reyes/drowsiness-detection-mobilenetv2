
import argparse
from pathlib import Path

import tensorflow as tf

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ==========================================================
# CONFIGURACIÓN
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "models"
    / "somnolencia_feature_extraction.keras"
)

IMAGE_SIZE = (224, 224)

CLASSES = {
    0: "no_somnoliento",
    1: "somnoliento"
}


# ==========================================================
# PREPROCESAMIENTO
# ==========================================================

def preprocess_image(image_path):

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"No se encontró la imagen: {image_path}"
        )

    image = tf.io.read_file(str(image_path))

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize_with_pad(
        image,
        target_height=IMAGE_SIZE[0],
        target_width=IMAGE_SIZE[1],
        method="bilinear"
    )

    image = preprocess_input(image)

    image = tf.expand_dims(image, axis=0)

    return image


# ==========================================================
# INFERENCIA
# ==========================================================

def predict_image(model, image_path, threshold=0.5):

    image = preprocess_image(image_path)

    prediction = model.predict(
        image,
        verbose=0
    )

    probability = float(prediction[0][0])

    predicted_class = int(
        probability >= threshold
    )

    confidence = (
        probability
        if predicted_class == 1
        else 1 - probability
    )

    return {
        "class": CLASSES[predicted_class],
        "probability_somnoliento": probability,
        "confidence": confidence
    }


# ==========================================================
# EJECUCIÓN
# ==========================================================

def main():

    parser = argparse.ArgumentParser(
        description="Detector de somnolencia MobileNetV2"
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Ruta de la imagen que se desea clasificar"
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Umbral de clasificación"
    )

    args = parser.parse_args()

    if not 0 < args.threshold < 1:
        parser.error("El threshold debe estar entre 0 y 1.")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"No se encontró el modelo: {MODEL_PATH}"
        )

    print("\nCargando MobileNetV2...")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    print("Modelo cargado correctamente.")

    print("\nProcesando imagen...")

    result = predict_image(
        model,
        args.image,
        args.threshold
    )

    print("\n" + "=" * 45)
    print("RESULTADO DE INFERENCIA")
    print("=" * 45)

    print(f"Imagen: {Path(args.image).name}")

    print(f"Predicción: {result['class']}")

    print(
        "Probabilidad de somnolencia: "
        f"{result['probability_somnoliento']:.4%}"
    )

    print(
        f"Confianza de la clase predicha: "
        f"{result['confidence']:.4%}"
    )

    print(f"Umbral: {args.threshold}")

    print("=" * 45)


if __name__ == "__main__":
    main()