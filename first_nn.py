import pickle
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Sequential

MODEL_PATH = Path("house_price_model.keras")
SCALER_PATH = Path("house_price_scaler.pkl")


def generate_training_data(num_samples: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    X = np.random.rand(num_samples, 5)
    y = (X[:, 0] * 200) + (X[:, 1] * 50) - (X[:, 4] * 30) + 100 + np.random.rand(num_samples)
    return X, y


def build_model() -> Sequential:
    model = Sequential([
        Dense(12, activation="relu", input_shape=(5,)),
        Dense(8, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def train_and_save_model() -> tuple[tf.keras.Model, StandardScaler]:
    X, y = generate_training_data()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, _, y_train, _ = train_test_split(X_scaled, y, test_size=0.2)

    model = build_model()
    print("Training the model...")
    model.fit(X_train, y_train, validation_split=0.1, batch_size=32, epochs=50, verbose=1)

    model.save(MODEL_PATH)
    with SCALER_PATH.open("wb") as scaler_file:
        pickle.dump(scaler, scaler_file)

    print(f"Saved model to {MODEL_PATH} and scaler to {SCALER_PATH}.")
    return model, scaler


def load_model_and_scaler() -> tuple[tf.keras.Model, StandardScaler]:
    model = tf.keras.models.load_model(MODEL_PATH)
    with SCALER_PATH.open("rb") as scaler_file:
        scaler = pickle.load(scaler_file)

    print(f"Loaded model from {MODEL_PATH} and scaler from {SCALER_PATH}.")
    return model, scaler


def get_model_and_scaler() -> tuple[tf.keras.Model, StandardScaler]:
    if MODEL_PATH.exists() and SCALER_PATH.exists():
        return load_model_and_scaler()

    print("No saved model/scaler found. Training a new model...")
    return train_and_save_model()


def predict_price(model: tf.keras.Model, scaler: StandardScaler, house_features: list[float]) -> float:
    house_array = np.array([house_features], dtype=np.float32)
    house_scaled = scaler.transform(house_array)
    prediction = model.predict(house_scaled, verbose=0)
    return float(prediction[0][0])


def main() -> None:
    model, scaler = get_model_and_scaler()
    sample_house = [2500, 3, 2, 10, 5]
    predicted_price = predict_price(model, scaler, sample_house)
    print(f"\nPredicted Price: ${predicted_price:.2f}k")


if __name__ == "__main__":
    main()