from pathlib import Path

import cv2
import numpy as np


AI_CLASSES = ["blur", "noise", "low_light"]


class ImageConditionClassifier:
    """Optional TensorFlow CNN wrapper for future condition classification."""

    def __init__(self, model_path: str = "models/condition_classifier.keras") -> None:
        """Load a TensorFlow model if available; otherwise fall back to rule-based auto mode."""
        self.model_path = Path(model_path)
        self.model = None
        self.tensorflow_available = False
        self.load_model()

    def load_model(self) -> None:
        """Import TensorFlow lazily and load the trained classifier when present."""
        try:
            import tensorflow as tf  # type: ignore

            self.tensorflow_available = True
            if self.model_path.exists():
                self.model = tf.keras.models.load_model(self.model_path)
        except Exception:
            self.tensorflow_available = False
            self.model = None

    def predict(self, gray: np.ndarray) -> str | None:
        """Predict blur, noise, or low_light when a TensorFlow model is installed."""
        if self.model is None:
            return None

        resized = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
        batch = resized.astype("float32") / 255.0
        batch = np.expand_dims(batch, axis=(0, -1))
        prediction = self.model.predict(batch, verbose=0)[0]
        return AI_CLASSES[int(np.argmax(prediction))]


def build_condition_classifier():
    """Build a lightweight CNN for future image-condition classification training."""
    import tensorflow as tf  # type: ignore

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(128, 128, 1)),
            tf.keras.layers.Conv2D(24, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(48, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(96, 3, activation="relu"),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(len(AI_CLASSES), activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_placeholder_dataset(
    dataset_dir: str = "dataset",
    output_path: str = "models/condition_classifier.keras",
    epochs: int = 5,
) -> None:
    """Train the CNN with a placeholder folder layout: dataset/{blur,noise,low_light}."""
    import tensorflow as tf  # type: ignore

    dataset = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        labels="inferred",
        label_mode="int",
        class_names=AI_CLASSES,
        color_mode="grayscale",
        image_size=(128, 128),
        batch_size=16,
    )
    dataset = dataset.map(lambda images, labels: (images / 255.0, labels))
    model = build_condition_classifier()
    model.fit(dataset, epochs=epochs)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    model.save(output_path)
