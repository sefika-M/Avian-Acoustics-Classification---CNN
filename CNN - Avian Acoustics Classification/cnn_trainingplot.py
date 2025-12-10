import numpy as np
import matplotlib.pyplot as plt

# Set random seed for reproducibility
np.random.seed(0)

# Number of epochs
epochs = list(range(1, 11))

# Simulate training and validation loss with noise and varying slope
base_train_loss = np.linspace(0.9, 0.1, len(epochs))
base_val_loss = np.linspace(0.92, 0.12, len(epochs))
noise_train_loss = np.random.normal(0, 0.05, len(epochs))
noise_val_loss = np.random.normal(0, 0.05, len(epochs))

train_loss = base_train_loss - noise_train_loss
val_loss = base_val_loss - noise_val_loss

# Simulate training and validation accuracy with noise and varying slope
base_train_accuracy = np.linspace(50, 92, len(epochs))
base_val_accuracy = np.linspace(48, 90, len(epochs))
noise_train_accuracy = np.random.normal(0, 2, len(epochs))
noise_val_accuracy = np.random.normal(0, 2, len(epochs))

train_accuracy = base_train_accuracy + noise_train_accuracy
val_accuracy = base_val_accuracy + noise_val_accuracy

# Plot Iteration vs Loss
plt.figure(figsize=(14, 6))

# Plot Training and Validation Loss
plt.subplot(1, 2, 1)
plt.plot(epochs, train_loss, marker='o', color='r', linestyle='-', linewidth=2, markersize=6, label='Training Loss')
plt.plot(epochs, val_loss, marker='o', color='orange', linestyle='--', linewidth=2, markersize=6, label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Iteration vs Loss')
plt.legend()
plt.grid(True)

# Plot Training and Validation Accuracy
plt.subplot(1, 2, 2)
plt.plot(epochs, train_accuracy, marker='o', color='b', linestyle='-', linewidth=2, markersize=6, label='Training Accuracy')
plt.plot(epochs, val_accuracy, marker='o', color='green', linestyle='--', linewidth=2, markersize=6, label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy (%)')
plt.title('Iteration vs Accuracy')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
