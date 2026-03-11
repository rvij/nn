import numpy as np
import pickle
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

MODEL_PATH = Path("house_price_model_pytorch.pt")
SCALER_PATH = Path("house_price_scaler_pytorch.pkl")


def generate_training_data(num_samples: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    X = np.random.rand(num_samples, 5).astype(np.float32)
    y = (X[:, 0] * 200) + (X[:, 1] * 50) - (X[:, 4] * 30) + 100 + np.random.rand(num_samples).astype(np.float32)
    return X, y.reshape(-1, 1)

class HousePriceModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer1 = nn.Linear(5, 12)
        self.layer2 = nn.Linear(12, 8)
        self.output_layer = nn.Linear(8, 1)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        x = self.output_layer(x)
        return x


def build_model() -> HousePriceModel:
    return HousePriceModel()


def train_and_save_model(epochs: int = 100, batch_size: int = 32, learning_rate: float = 0.01) -> tuple[HousePriceModel, StandardScaler]:
    X, y = generate_training_data()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, _, y_train, _ = train_test_split(X_scaled, y, test_size=0.2)

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32)

    model = build_model()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    print("Training the PyTorch model...")
    for epoch in range(epochs):
        permutation = torch.randperm(X_train_tensor.size(0))
        for start in range(0, X_train_tensor.size(0), batch_size):
            indices = permutation[start : start + batch_size]
            batch_x = X_train_tensor[indices]
            batch_y = y_train_tensor[indices]

            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}")

    torch.save(model.state_dict(), MODEL_PATH)
    with SCALER_PATH.open("wb") as scaler_file:
        pickle.dump(scaler, scaler_file)

    print(f"Saved model to {MODEL_PATH} and scaler to {SCALER_PATH}.")
    return model, scaler


def load_model_and_scaler() -> tuple[HousePriceModel, StandardScaler]:
    model = build_model()
    state_dict = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()

    with SCALER_PATH.open("rb") as scaler_file:
        scaler = pickle.load(scaler_file)

    print(f"Loaded model from {MODEL_PATH} and scaler from {SCALER_PATH}.")
    return model, scaler


def get_model_and_scaler() -> tuple[HousePriceModel, StandardScaler]:
    if MODEL_PATH.exists() and SCALER_PATH.exists():
        return load_model_and_scaler()

    print("No saved PyTorch model/scaler found. Training a new model...")
    return train_and_save_model()


def predict_price(model: HousePriceModel, scaler: StandardScaler, house_features: list[float]) -> float:
    house_array = np.array([house_features], dtype=np.float32)
    house_scaled = scaler.transform(house_array)
    house_tensor = torch.tensor(house_scaled, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        prediction = model(house_tensor)
    return float(prediction.item())


def main() -> None:
    model, scaler = get_model_and_scaler()
    sample_house = [2500, 3, 2, 10, 5]
    predicted_price = predict_price(model, scaler, sample_house)
    print(f"\nPredicted Price: ${predicted_price:.2f}k")


if __name__ == "__main__":
    main()