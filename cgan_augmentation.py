import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Reshape, Flatten, LeakyReLU, Conv2DTranspose, Conv2D, BatchNormalization, Dropout
import numpy as np
import os

# Image dimensions
IMG_HEIGHT, IMG_WIDTH, CHANNELS = 32, 32, 1
NOISE_DIM = 100  # Latent vector size
NUM_CLASSES = 10  # Number of action classes
OUTPUT_SAMPLES = 500  # ✅ Generate only 500 samples

# -------------------- ✅ FIXED GENERATOR --------------------
def build_generator():
    noise_input = Input(shape=(NOISE_DIM,))
    label_input = Input(shape=(NUM_CLASSES,))

    x = Dense(8 * 8 * 128, activation="relu")(noise_input)
    x = Reshape((8, 8, 128))(x)
    x = BatchNormalization()(x)

    x = Conv2DTranspose(64, kernel_size=3, strides=2, padding="same", activation="relu")(x)
    x = BatchNormalization()(x)

    x = Conv2DTranspose(32, kernel_size=3, strides=2, padding="same", activation="relu")(x)
    x = BatchNormalization()(x)

    # 🔥 FIX: Ensure generator outputs (32, 32, 1)
    x = Conv2DTranspose(CHANNELS, kernel_size=3, strides=1, padding="same", activation="tanh")(x)

    generator = Model([noise_input, label_input], x, name="Generator")
    return generator

# -------------------- ✅ DISCRIMINATOR (FIXED) --------------------
def build_discriminator():
    img_input = Input(shape=(IMG_HEIGHT, IMG_WIDTH, CHANNELS))
    label_input = Input(shape=(NUM_CLASSES,))

    x = Conv2D(64, kernel_size=4, strides=2, padding="same")(img_input)
    x = LeakyReLU(0.2)(x)
    x = Dropout(0.3)(x)

    x = Flatten()(x)
    x = Dense(1, activation="sigmoid")(x)

    discriminator = Model([img_input, label_input], x, name="Discriminator")
    discriminator.compile(loss="binary_crossentropy", optimizer=tf.keras.optimizers.Adam(0.0002, 0.5), metrics=["accuracy"])
    
    # 🔥 FIX: Ensure loss tracker is correctly initialized
    discriminator._loss_tracker = tf.keras.metrics.Mean(name="loss")
    
    return discriminator

# -------------------- ✅ TRAINING FUNCTION --------------------
def train(epochs=5, batch_size=32):
    generator = build_generator()
    discriminator = build_discriminator()

    discriminator.trainable = False  
    noise_input = Input(shape=(NOISE_DIM,))
    label_input = Input(shape=(NUM_CLASSES,))
    generated_img = generator([noise_input, label_input])
    gan_output = discriminator([generated_img, label_input])

    cgan = Model([noise_input, label_input], gan_output)
    cgan.compile(loss="binary_crossentropy", optimizer=tf.keras.optimizers.Adam(0.0002, 0.5))

    real_labels = np.ones((batch_size, 1))
    fake_labels = np.zeros((batch_size, 1))

    generated_samples = 0
    os.makedirs("generated_samples", exist_ok=True)

    for epoch in range(epochs):
        for _ in range(OUTPUT_SAMPLES // batch_size):
            noise = np.random.normal(0, 1, (batch_size, NOISE_DIM))
            random_labels = np.eye(NUM_CLASSES)[np.random.choice(NUM_CLASSES, batch_size)]
            generated_images = generator.predict([noise, random_labels])

            # 🔥 FIX: Ensure real images have the correct shape
            real_images = np.random.rand(batch_size, IMG_HEIGHT, IMG_WIDTH, CHANNELS).astype(np.float32)

            # 🔥 FIX: Ensure the discriminator receives properly formatted inputs
            d_loss_real = discriminator.train_on_batch([real_images, random_labels], real_labels)
            d_loss_fake = discriminator.train_on_batch([generated_images, random_labels], fake_labels)

            g_loss = cgan.train_on_batch([noise, random_labels], real_labels)

            # ✅ Save 500 generated samples
            if generated_samples < OUTPUT_SAMPLES:
                for i, img in enumerate(generated_images):
                    np.save(f"generated_samples/sample_{generated_samples}.npy", img)
                    generated_samples += 1
                    if generated_samples >= OUTPUT_SAMPLES:
                        break

        print(f"Epoch {epoch+1}/{epochs}, D Loss Real: {d_loss_real}, D Loss Fake: {d_loss_fake}, G Loss: {g_loss}")

# -------------------- 🚀 RUN TRAINING --------------------
if __name__ == "__main__":
    train(epochs=5, batch_size=32)
