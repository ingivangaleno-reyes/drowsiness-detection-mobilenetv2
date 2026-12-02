
import tensorflow as tf

from tensorflow.keras import layers, Model


# ==========================================================
# CONFIGURACIÓN
# ==========================================================

IMAGE_SIZE = (224, 224)
CHANNELS = 3

DROPOUT_RATE = 0.20

INITIAL_LEARNING_RATE = 1e-3


# ==========================================================
# CONSTRUCCIÓN DEL MODELO
# ==========================================================

def build_model():

    # Entrada
    inputs = layers.Input(
        shape=(*IMAGE_SIZE, CHANNELS),
        name="input_image"
    )

    # Backbone preentrenado
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, CHANNELS),
        include_top=False,
        weights="imagenet"
    )

    # Congelar pesos del backbone
    base_model.trainable = False

    # Extracción de características
    x = base_model(
        inputs,
        training=False
    )

    # Clasificador personalizado
    x = layers.GlobalAveragePooling2D(
        name="global_average_pooling"
    )(x)

    x = layers.Dropout(
        DROPOUT_RATE,
        name="dropout"
    )(x)

    outputs = layers.Dense(
        1,
        activation="sigmoid",
        name="classification"
    )(x)

    # Modelo completo
    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="somnolencia_mobilenetv2"
    )

    return model, base_model


# ==========================================================
# COMPILACIÓN
# ==========================================================

def compile_model(model):

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=INITIAL_LEARNING_RATE
        ),

        loss="binary_crossentropy",

        metrics=[
            tf.keras.metrics.BinaryAccuracy(
                name="accuracy"
            ),

            tf.keras.metrics.Precision(
                name="precision"
            ),

            tf.keras.metrics.Recall(
                name="recall"
            ),

            tf.keras.metrics.AUC(
                name="auc"
            )
        ]
    )

    return model


# ==========================================================
# EJECUCIÓN DE PRUEBA
# ==========================================================

if __name__ == "__main__":

    print("Construyendo MobileNetV2...")

    model, base_model = build_model()

    print("\nCompilando modelo...")

    model = compile_model(model)

    print("\nResumen del modelo:")

    model.summary()

    print("\nInformación del backbone:")

    print("Capas:", len(base_model.layers))
    print("Entrenable:", base_model.trainable)

    print("\nVerificando dimensiones de salida:")

    dummy_input = tf.zeros(
        shape=(1, 224, 224, 3)
    )

    prediction = model(
        dummy_input,
        training=False
    )

    print("Entrada:", dummy_input.shape)
    print("Salida:", prediction.shape)
    print("Predicción:", prediction.numpy())

    print("\nModelo construido correctamente.")
