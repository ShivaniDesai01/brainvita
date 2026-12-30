
import tensorflow as tf
import time

gpus = tf.config.list_physical_devices("GPU")

print("TensorFlow Version:", tf.__version__)
print("Available GPUs:", gpus)

if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    print("\nGPU Details:")
    print(tf.config.experimental.get_device_details(gpus[0]))

    tf.config.set_soft_device_placement(False)

    with tf.device("/GPU:0"):
        a = tf.random.normal([4096, 4096])
        b = tf.random.normal([4096, 4096])

        start = time.time()
        c = tf.matmul(a, b)
        c.numpy()
        end = time.time()

        print("\nGPU computation successful!")
        print("Result shape:", c.shape)
        print("Device:", c.device)
        print("Time taken:", end - start, "seconds")
else:
    print("No GPU detected.")
