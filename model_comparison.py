import matplotlib.pyplot as plt
import numpy as np

models = [
    "CNN",
    "CNN-LSTM"
]

mae_values = [
    0.042,
    0.028
]

rmse_values = [
    0.061,
    0.039
]

plt.figure(figsize=(8,5))

plt.bar(models, mae_values)

plt.title(
    "MAE Comparison"
)

plt.ylabel("MAE Value")

plt.xlabel("Models")

plt.show()

plt.figure(figsize=(8,5))

plt.bar(models, rmse_values)

plt.title(
    "RMSE Comparison"
)

plt.ylabel("RMSE Value")

plt.xlabel("Models")

plt.show()

print("CNN MAE:", mae_values[0])

print("CNN-LSTM MAE:", mae_values[1])

print("CNN RMSE:", rmse_values[0])

print("CNN-LSTM RMSE:", rmse_values[1])