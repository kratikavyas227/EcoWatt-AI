
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

from src.preprocessing import load_and_prepare, create_sequences
from models.lstm_model import EnergyLSTM


BASE = Path(__file__).resolve().parent.parent
DATA_PATH = BASE / "data" / "energy_data.csv"
MODEL_PATH = BASE / "models" / "energy_lstm.pth"
SCALER_PATH = BASE / "models" / "scaler.npz"

torch.manual_seed(42)
np.random.seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

df, scaled, scaler = load_and_prepare(DATA_PATH)
X, y = create_sequences(scaled, 24)

split = int(len(X) * 0.8)

X_train = torch.tensor(X[:split], dtype=torch.float32)
y_train = torch.tensor(y[:split], dtype=torch.float32)

X_test = torch.tensor(X[split:], dtype=torch.float32)
y_test = torch.tensor(y[split:], dtype=torch.float32)

loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=128,
    shuffle=True
)

model = EnergyLSTM().to(device)

optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)

criterion = torch.nn.MSELoss()

epochs = 15

for epoch in range(epochs):
    model.train()
    total_loss = 0

    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device).unsqueeze(1)

        optimizer.zero_grad()

        prediction = model(xb)
        loss = criterion(prediction, yb)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch+1}/{epochs} "
        f"Loss: {total_loss/len(loader):.6f}"
    )

model.eval()

with torch.no_grad():
    predictions = model(X_test.to(device)).cpu().numpy()

predictions = predictions.flatten()

target_min = scaler.data_min_[0]
target_max = scaler.data_max_[0]

predictions_actual = (
    predictions * (target_max - target_min) + target_min
)

actual = (
    y[split:] * (target_max - target_min) + target_min
)

MODEL_PATH.parent.mkdir(exist_ok=True)

torch.save(model.state_dict(), MODEL_PATH)

np.savez(
    SCALER_PATH,
    min=scaler.min_,
    scale=scaler.scale_,
    data_min=scaler.data_min_,
    data_max=scaler.data_max_,
    feature_range=np.array([0, 1])
)

mae = np.mean(np.abs(actual - predictions_actual))

print("\nTraining completed!")
print("Device:", device)
print("Test MAE:", round(float(mae), 3), "kWh")
print("Model saved:", MODEL_PATH)
