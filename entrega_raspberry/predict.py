
import sys
import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = "somnolencia.tflite"
IMAGE_SIZE = (224, 224)
THRESHOLD = 0.5

# Inicializar el intérprete una sola vez
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()


def preprocess_image(image_path):
    image = Image.open(image_path).convert("RGB")

    image = tf.convert_to_tensor(
        np.array(image),
        dtype=tf.float32
    )

    image = tf.image.resize_with_pad(
        image,
        IMAGE_SIZE[0],
        IMAGE_SIZE[1]
    )

    image = tf.keras.applications.mobilenet_v2.preprocess_input(
        image
    )

    image = tf.expand_dims(image, axis=0)

    return image.numpy().astype(np.float32)


def predict(image_path):
    image = preprocess_image(image_path)

    interpreter.set_tensor(
        input_details[0]["index"],
        image
    )

    interpreter.invoke()

    score = interpreter.get_tensor(
        output_details[0]["index"]
    )[0][0]

    prediction = int(score >= THRESHOLD)

    label = (
        "somnoliento"
        if prediction == 1
        else "no_somnoliento"
    )

    print("\nResultado de inferencia")
    print("-----------------------")
    print(f"Imagen: {image_path}")
    print(f"Puntuación: {score:.4f}")
    print(f"Clase: {label}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Uso: python3 predict.py ruta/imagen.png")
        sys.exit(1)

    predict(sys.argv[1])
