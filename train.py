import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical

def train_model():
    print("Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # 1. Preprocessing: Reshape to (28, 28, 1) and normalize to [0, 1]
    x_train = x_train.reshape((-1, 28, 28, 1)).astype("float32") / 255.0
    x_test = x_test.reshape((-1, 28, 28, 1)).astype("float32") / 255.0

    # Convert integer labels to one-hot vectors
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)

    # 2. Build CNN Architecture
    model = models.Sequential([
        # Conv Layer 1
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),

        # Conv Layer 2
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        # Flatten & Dense Layers
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])

    # 3. Compile Model
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()

    # 4. Train Model
    print("\nTraining model...")
    epochs = 5  # Train for 5 epochs for fast, high-accuracy training (~98-99%)
    model.fit(
        x_train, y_train,
        epochs=epochs,
        batch_size=64,
        validation_data=(x_test, y_test)
    )

    # 5. Evaluate and Save
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nFinal Test Accuracy: {test_acc * 100:.2f}%")

    model_filename = "model.keras"
    model.save(model_filename)
    print(f"Model successfully saved to '{model_filename}'!")

if __name__ == "__main__":
    train_model()