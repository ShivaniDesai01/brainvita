
import time
import tensorflow as tf


print("=" * 60)
print("BRAINVITA - GPU Training Verification")
print("=" * 60)

gpus = tf.config.list_physical_devices("GPU")

print("TensorFlow:", tf.__version__)
print("Detected GPUs:", gpus)

if not gpus:
    raise RuntimeError("No GPU detected")

for gpu in gpus:

    tf.config.experimental.set_memory_growth(
        gpu, True
    )

    print(
        "GPU details:",
        tf.config.experimental.get_device_details(
            gpu
        )
    )

tf.config.set_soft_device_placement(False)

print("\nBuilding EfficientNetB0...")

with tf.device("/GPU:0"):

    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights=None,
        input_shape=(224, 224, 3)
    )

    backbone.trainable = True

    inputs = tf.keras.Input(
        shape=(224, 224, 3)
    )

    x = backbone(inputs, training=False)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    outputs = tf.keras.layers.Dense(
        4,
        activation="softmax"
    )(x)

    model = tf.keras.Model(inputs, outputs)

    images = tf.random.uniform(
        (2, 224, 224, 3),
        minval=0,
        maxval=255
    )

    labels = tf.constant([0, 1])

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=0.00001
    )

    loss_function = (
        tf.keras.losses.SparseCategoricalCrossentropy()
    )

    print("\nStarting GPU computation...")

    for step in range(3):

        start = time.perf_counter()

        with tf.GradientTape() as tape:

            predictions = model(
                images,
                training=True
            )

            loss = loss_function(
                labels,
                predictions
            )

        gradients = tape.gradient(
            loss,
            model.trainable_variables
        )

        optimizer.apply_gradients(
            zip(
                gradients,
                model.trainable_variables
            )
        )

        loss_value = float(loss.numpy())

        elapsed = time.perf_counter() - start

        print(
            f"Step {step + 1}: "
            f"Loss={loss_value:.4f}, "
            f"Time={elapsed:.2f}s"
        )

    print("\nPrediction device:")
    print(predictions.device)

    print("\nOutput shape:", predictions.shape)


print("\n" + "=" * 60)
print("GPU TRAINING VERIFICATION PASSED")
print("=" * 60)

print("No dataset images were accessed.")
print("No trained models were saved.")
