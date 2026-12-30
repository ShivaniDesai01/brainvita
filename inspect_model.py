
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

import tensorflow as tf
from pathlib import Path

for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)

ROOT = Path(__file__).resolve().parent

model = tf.keras.models.load_model(
    ROOT / "model" / "brain_tumor_finetuned.keras",
    compile=False
)

print("\nBRAINVITA - Model Architecture")
print("=" * 60)

print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)

print("\nMAIN MODEL LAYERS")
print("=" * 60)

for layer in model.layers:
    print(layer.name, "-", type(layer).__name__)

print("\nNESTED MODEL INSPECTION")
print("=" * 60)

for layer in model.layers:

    if isinstance(layer, tf.keras.Model):

        print("\nNested model:", layer.name)
        print("Total layers:", len(layer.layers))

        print("\nLast 15 layers:")

        for sublayer in layer.layers[-15:]:

            print(
                sublayer.name,
                "-",
                type(sublayer).__name__
            )

        print("\nLast convolutional layer:")

        for sublayer in reversed(layer.layers):

            if isinstance(
                sublayer,
                tf.keras.layers.Conv2D
            ):

                print("Layer:", sublayer.name)
                print("Shape:", sublayer.output.shape)
                break

print("\nModel inspection completed!")
