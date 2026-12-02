from pathlib import Path
import tensorflow as tf

MODEL_PATH = Path(
    "artifacts/models/somnolencia_feature_extraction.keras"
)

OUTPUT_PATH = Path(
    "entrega_raspberry/somnolencia.tflite"
)

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

print("Cargando modelo Keras...")
model = tf.keras.models.load_model(MODEL_PATH)

print("Convirtiendo a TensorFlow Lite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)

tflite_model = converter.convert()

OUTPUT_PATH.write_bytes(tflite_model)

print(f"Modelo generado: {OUTPUT_PATH}")
print(f"Tamaño: {OUTPUT_PATH.stat().st_size / (1024 * 1024):.2f} MB")