import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np


# --- 1. Setup Device (Targeting your RTX 4050) ---
def get_device():
    if torch.cuda.is_available():
        try:
            # Clear any cached GPU memory
            torch.cuda.empty_cache()
            # Test GPU access
            torch.cuda.current_device()
            print(f"✅ CUDA is available. Using GPU: {torch.cuda.get_device_name(0)}")
            return torch.device("cuda")
        except Exception as e:
            print(f"⚠️ CUDA available but error accessing GPU: {e}")
            print("   Falling back to CPU.")
            return torch.device("cpu")
    else:
        print("⚠️ CUDA not detected. Using CPU.")
        return torch.device("cpu")


device = get_device()

# --- 2. Hyperparameters & Data Loading ---
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
EPOCHS = 20  # Increased for better convergence

# Transform: Convert to Tensor and Normalize to [-1, 1]
transform = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
)

print("\n⬇️ Loading MNIST Dataset...")
train_dataset = datasets.MNIST(
    root="./data", train=True, download=True, transform=transform
)
test_dataset = datasets.MNIST(
    root="./data", train=False, download=True, transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False
)  # For validation during training
test_single_loader = DataLoader(
    test_dataset, batch_size=1, shuffle=True
)  # Batch size 1 for individual detection testing


# --- 3. Define the Autoencoder Model ---
class Autoencoder(nn.Module):
    def __init__(self):
        super(Autoencoder, self).__init__()

        # Encoder: Compresses 28x28 image -> 128 -> 64 -> 12 features
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 12),  # Bottleneck (Latent Space)
            nn.ReLU(),
        )

        # Decoder: Expands 12 features -> 64 -> 128 -> 28x28 image
        self.decoder = nn.Sequential(
            nn.Linear(12, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 28 * 28),
            nn.Tanh(),  # Outputs values between -1 and 1
        )

    def forward(self, x):
        x = x.view(-1, 28 * 28)  # Flatten image
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        decoded = decoded.view(-1, 1, 28, 28)  # Reshape back to image
        return decoded


model = Autoencoder().to(device)
criterion = nn.MSELoss()  # Mean Squared Error measures reconstruction quality
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)


# --- 3.5. Classifier Head (for classification using latent space) ---
class LatentClassifier(nn.Module):
    """Classifier that uses the encoder's latent representation"""

    def __init__(self, autoencoder):
        super(LatentClassifier, self).__init__()
        self.encoder = autoencoder.encoder  # Reuse trained encoder
        self.classifier = nn.Sequential(
            nn.Linear(12, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 10),  # 10 classes for MNIST digits
        )

    def forward(self, x):
        x = x.view(-1, 28 * 28)
        latent = self.encoder(x)  # Get latent representation
        logits = self.classifier(latent)
        return logits


# --- 4. Training Loop with Metrics ---
print("\n🚀 Starting Training on RTX 4050...")

# Lists to store metrics
train_losses = []
val_losses = []

for epoch in range(EPOCHS):
    # Training Phase
    model.train()
    running_loss = 0.0
    for data in train_loader:
        img, _ = data  # We don't need labels for Autoencoders
        img = img.to(device)

        optimizer.zero_grad()
        output = model(img)
        loss = criterion(output, img)  # Compare Output vs Original Input
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    avg_train_loss = running_loss / len(train_loader)
    train_losses.append(avg_train_loss)

    # Validation Phase
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for data in test_loader:
            img, _ = data
            img = img.to(device)
            output = model(img)
            loss = criterion(output, img)
            val_loss += loss.item()

    avg_val_loss = val_loss / len(test_loader)
    val_losses.append(avg_val_loss)

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] - Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}"
    )

print("✅ Training Complete.")
print(f"\n📊 Final Metrics:")
print(f"   Final Train Loss: {train_losses[-1]:.4f}")
print(f"   Final Val Loss: {val_losses[-1]:.4f}")
print(
    f"   Best Val Loss: {min(val_losses):.4f} (Epoch {val_losses.index(min(val_losses))+1})"
)

# Plot Training History
print("\n📈 Saving training history plot...")
plt.figure(figsize=(10, 5))
plt.plot(range(1, EPOCHS + 1), train_losses, label="Training Loss", marker="o")
plt.plot(range(1, EPOCHS + 1), val_losses, label="Validation Loss", marker="s")
plt.xlabel("Epoch")
plt.ylabel("Loss (MSE)")
plt.title("Autoencoder Training History")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("./autoencoder/training_history.png", dpi=150, bbox_inches="tight")
print("✅ Saved: ./autoencoder/training_history.png")


# --- 5. Detection Logic (Anomaly Detection) ---
def detect_dataset_validity(model, image_tensor, threshold=0.1):
    """
    Determines if an image belongs to the MNIST dataset based on reconstruction error.
    """
    model.eval()
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        reconstruction = model(image_tensor)

        # Calculate loss (Reconstruction Error)
        loss = criterion(reconstruction, image_tensor).item()

    # If the model can reconstruct it well (low error), it's likely MNIST
    is_mnist = loss < threshold
    return is_mnist, loss, reconstruction.cpu()


# --- 6. Run Detection Tests ---
print("\n🔍 Running Detection Tests...")

# Test 1: Real MNIST Digit
data_iter = iter(test_single_loader)
real_img, _ = next(data_iter)
is_valid, loss_real, recon_real = detect_dataset_validity(model, real_img)

# Test 2: Random Noise (Fake Data)
noise_img = torch.randn(1, 1, 28, 28)  # Random Gaussian noise
is_valid_noise, loss_noise, recon_noise = detect_dataset_validity(model, noise_img)

# Test 3: Blank/Empty Image
blank_img = torch.zeros(1, 1, 28, 28)
is_valid_blank, loss_blank, recon_blank = detect_dataset_validity(model, blank_img)

# Test 4: All White Image
white_img = torch.ones(1, 1, 28, 28)
is_valid_white, loss_white, recon_white = detect_dataset_validity(model, white_img)

# Test 5: Uniform Random (Different from Gaussian)
uniform_img = torch.rand(1, 1, 28, 28) * 2 - 1  # Uniform in [-1, 1]
is_valid_uniform, loss_uniform, recon_uniform = detect_dataset_validity(
    model, uniform_img
)

# Test 6: Corrupted MNIST (Add noise to real digit)
corrupted_img = real_img + torch.randn_like(real_img) * 0.5
is_valid_corrupted, loss_corrupted, recon_corrupted = detect_dataset_validity(
    model, corrupted_img
)

# --- 7. Visualization & Results ---
print("\n📊 Detection Results:")
print(
    f"   1. Real MNIST       - Loss: {loss_real:.4f}      - {'✓ MNIST' if is_valid else '✗ Unknown'}"
)
print(
    f"   2. Random Noise     - Loss: {loss_noise:.4f}      - {'✓ MNIST' if is_valid_noise else '✗ Anomaly'}"
)
print(
    f"   3. Blank Image      - Loss: {loss_blank:.4f}      - {'✓ MNIST' if is_valid_blank else '✗ Anomaly'}"
)
print(
    f"   4. White Image      - Loss: {loss_white:.4f}      - {'✓ MNIST' if is_valid_white else '✗ Anomaly'}"
)
print(
    f"   5. Uniform Noise    - Loss: {loss_uniform:.4f}      - {'✓ MNIST' if is_valid_uniform else '✗ Anomaly'}"
)
print(
    f"   6. Corrupted MNIST  - Loss: {loss_corrupted:.4f}      - {'✓ MNIST' if is_valid_corrupted else '✗ Anomaly'}"
)

print("\n💾 Saving comprehensive detection visualization...")
fig, axes = plt.subplots(3, 4, figsize=(14, 10))

# Test cases with input and reconstruction
test_cases = [
    (real_img, recon_real, loss_real, is_valid, "Real MNIST"),
    (noise_img, recon_noise, loss_noise, is_valid_noise, "Random Noise"),
    (blank_img, recon_blank, loss_blank, is_valid_blank, "Blank Image"),
    (white_img, recon_white, loss_white, is_valid_white, "White Image"),
    (uniform_img, recon_uniform, loss_uniform, is_valid_uniform, "Uniform Noise"),
    (
        corrupted_img,
        recon_corrupted,
        loss_corrupted,
        is_valid_corrupted,
        "Corrupted MNIST",
    ),
]

for idx, (inp, recon, loss, valid, name) in enumerate(test_cases):
    row = idx // 2
    col = (idx % 2) * 2

    # Input
    axes[row, col].imshow(inp.squeeze(), cmap="gray")
    axes[row, col].set_title(f"Input: {name}", fontsize=10, weight="bold")
    axes[row, col].axis("off")

    # Reconstruction
    axes[row, col + 1].imshow(recon.squeeze(), cmap="gray")
    status = "MNIST" if valid else "Anomaly"
    axes[row, col + 1].set_title(f"Recon (Loss: {loss:.3f})\n{status}", fontsize=10)
    axes[row, col + 1].axis("off")

plt.suptitle(
    "Autoencoder Anomaly Detection - Multiple Test Cases", fontsize=14, weight="bold"
)
plt.tight_layout()
plt.savefig("./autoencoder/detection_results.png", dpi=150, bbox_inches="tight")
print("✅ Saved: ./autoencoder/detection_results.png")

# Additional: Show multiple test samples
print("\n💾 Creating comprehensive test results...")
fig, axes = plt.subplots(3, 6, figsize=(15, 8))
for i in range(6):
    img, label = next(iter(test_single_loader))
    is_v, loss_v, recon = detect_dataset_validity(model, img)

    # Original
    axes[0, i].imshow(img.squeeze(), cmap="gray")
    axes[0, i].axis("off")
    if i == 0:
        axes[0, i].set_title(f"Original\nDigit: {label.item()}", fontsize=10)
    else:
        axes[0, i].set_title(f"Digit: {label.item()}", fontsize=10)

    # Reconstruction
    axes[1, i].imshow(recon.squeeze(), cmap="gray")
    axes[1, i].axis("off")
    if i == 0:
        axes[1, i].set_title(f"Reconstructed\nLoss: {loss_v:.3f}", fontsize=10)
    else:
        axes[1, i].set_title(f"Loss: {loss_v:.3f}", fontsize=10)

    # Difference
    diff = np.abs(img.squeeze().numpy() - recon.squeeze().numpy())
    axes[2, i].imshow(diff, cmap="hot")
    axes[2, i].axis("off")
    if i == 0:
        axes[2, i].set_title(f"Difference\n(Error Map)", fontsize=10)
    else:
        axes[2, i].set_title(f"Error Map", fontsize=10)

axes[0, 0].text(
    -0.3,
    0.5,
    "Original",
    rotation=90,
    va="center",
    ha="center",
    transform=axes[0, 0].transAxes,
    fontsize=12,
    weight="bold",
)
axes[1, 0].text(
    -0.3,
    0.5,
    "Reconstructed",
    rotation=90,
    va="center",
    ha="center",
    transform=axes[1, 0].transAxes,
    fontsize=12,
    weight="bold",
)
axes[2, 0].text(
    -0.3,
    0.5,
    "Error",
    rotation=90,
    va="center",
    ha="center",
    transform=axes[2, 0].transAxes,
    fontsize=12,
    weight="bold",
)

plt.suptitle(
    "Autoencoder Reconstruction Quality on Test Samples", fontsize=14, weight="bold"
)
plt.tight_layout()
plt.savefig("./autoencoder/test_samples.png", dpi=150, bbox_inches="tight")
print("✅ Saved: ./autoencoder/test_samples.png")

# --- 8. Statistical Analysis ---
print("\n📊 Running Statistical Analysis on Test Set...")
all_losses = []
model.eval()
with torch.no_grad():
    for img, _ in test_loader:
        img = img.to(device)
        recon = model(img)
        batch_losses = torch.mean((recon - img) ** 2, dim=[1, 2, 3])
        all_losses.extend(batch_losses.cpu().numpy())

all_losses = np.array(all_losses)
print(f"   Mean Loss: {np.mean(all_losses):.4f}")
print(f"   Std Dev:   {np.std(all_losses):.4f}")
print(f"   Min Loss:  {np.min(all_losses):.4f}")
print(f"   Max Loss:  {np.max(all_losses):.4f}")
print(f"   Median:    {np.median(all_losses):.4f}")

# Plot loss distribution
print("\n💾 Saving loss distribution plot...")
plt.figure(figsize=(10, 5))
plt.hist(all_losses, bins=50, alpha=0.7, edgecolor="black")
plt.axvline(0.1, color="red", linestyle="--", linewidth=2, label="Threshold (0.1)")
plt.xlabel("Reconstruction Loss (MSE)")
plt.ylabel("Frequency")
plt.title("Distribution of Reconstruction Loss on Test Set")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("./autoencoder/loss_distribution.png", dpi=150, bbox_inches="tight")
print("✅ Saved: ./autoencoder/loss_distribution.png")

print("\n✅ All visualizations and analysis complete!")

# --- 9. Classification using Latent Space ---
print("\n" + "=" * 60)
print("🎯 CLASSIFICATION USING AUTOENCODER LATENT SPACE")
print("=" * 60)

# Create classifier using trained encoder
classifier = LatentClassifier(model).to(device)

# Freeze encoder weights (optional - use pretrained features)
for param in classifier.encoder.parameters():
    param.requires_grad = False

# Train only the classifier head
classifier_criterion = nn.CrossEntropyLoss()
classifier_optimizer = optim.Adam(classifier.classifier.parameters(), lr=1e-3)

# Training
print("\n🚀 Training Classifier...")
CLASSIFIER_EPOCHS = 10
classifier_train_losses = []
classifier_train_accs = []
classifier_val_accs = []

for epoch in range(CLASSIFIER_EPOCHS):
    # Training
    classifier.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for data in train_loader:
        img, labels = data
        img, labels = img.to(device), labels.to(device)

        classifier_optimizer.zero_grad()
        outputs = classifier(img)
        loss = classifier_criterion(outputs, labels)
        loss.backward()
        classifier_optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_loss = running_loss / len(train_loader)
    train_acc = 100 * correct / total
    classifier_train_losses.append(train_loss)
    classifier_train_accs.append(train_acc)

    # Validation
    classifier.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data in test_loader:
            img, labels = data
            img, labels = img.to(device), labels.to(device)
            outputs = classifier(img)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    val_acc = 100 * correct / total
    classifier_val_accs.append(val_acc)

    print(
        f"Epoch [{epoch+1}/{CLASSIFIER_EPOCHS}] - Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%"
    )

print("\n✅ Classification Training Complete!")
print(f"📊 Final Validation Accuracy: {classifier_val_accs[-1]:.2f}%")
print(
    f"📊 Best Validation Accuracy: {max(classifier_val_accs):.2f}% (Epoch {classifier_val_accs.index(max(classifier_val_accs))+1})"
)

# Plot classifier training history
print("\n💾 Saving classifier training plots...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Loss
ax1.plot(
    range(1, CLASSIFIER_EPOCHS + 1),
    classifier_train_losses,
    marker="o",
    label="Training Loss",
)
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.set_title("Classifier Training Loss")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Accuracy
ax2.plot(
    range(1, CLASSIFIER_EPOCHS + 1),
    classifier_train_accs,
    marker="o",
    label="Training Accuracy",
)
ax2.plot(
    range(1, CLASSIFIER_EPOCHS + 1),
    classifier_val_accs,
    marker="s",
    label="Validation Accuracy",
)
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy (%)")
ax2.set_title("Classifier Accuracy")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("./autoencoder/classifier_training.png", dpi=150, bbox_inches="tight")
print("✅ Saved: ./autoencoder/classifier_training.png")

# Confusion Matrix
print("\n💾 Creating confusion matrix...")
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

classifier.eval()
all_preds = []
all_labels = []
with torch.no_grad():
    for data in test_loader:
        img, labels = data
        img = img.to(device)
        outputs = classifier(img)
        _, predicted = torch.max(outputs.data, 1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())

cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues", xticklabels=range(10), yticklabels=range(10)
)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix - Digit Classification")
plt.tight_layout()
plt.savefig("./autoencoder/confusion_matrix.png", dpi=150, bbox_inches="tight")
print("✅ Saved: ./autoencoder/confusion_matrix.png")

# Classification Report
print("\n📊 Classification Report:")
print(
    classification_report(
        all_labels, all_preds, target_names=[str(i) for i in range(10)]
    )
)

# Visualize some predictions
print("\n💾 Creating prediction examples...")
fig, axes = plt.subplots(2, 5, figsize=(12, 6))
classifier.eval()
correct_examples = 0
incorrect_examples = 0

for img, label in test_single_loader:
    if correct_examples >= 5 and incorrect_examples >= 5:
        break

    img_display = img.clone()
    img = img.to(device)
    output = classifier(img)
    _, predicted = torch.max(output.data, 1)
    pred_label = predicted.item()
    true_label = label.item()

    is_correct = pred_label == true_label

    if is_correct and correct_examples < 5:
        ax = axes[0, correct_examples]
        ax.imshow(img_display.squeeze(), cmap="gray")
        ax.set_title(
            f"True: {true_label}\nPred: {pred_label}",
            color="green",
            fontsize=10,
            weight="bold",
        )
        ax.axis("off")
        correct_examples += 1
    elif not is_correct and incorrect_examples < 5:
        ax = axes[1, incorrect_examples]
        ax.imshow(img_display.squeeze(), cmap="gray")
        ax.set_title(
            f"True: {true_label}\nPred: {pred_label}",
            color="red",
            fontsize=10,
            weight="bold",
        )
        ax.axis("off")
        incorrect_examples += 1

axes[0, 0].text(
    -0.3,
    0.5,
    "Correct",
    rotation=90,
    va="center",
    ha="center",
    transform=axes[0, 0].transAxes,
    fontsize=12,
    weight="bold",
    color="green",
)
axes[1, 0].text(
    -0.3,
    0.5,
    "Incorrect",
    rotation=90,
    va="center",
    ha="center",
    transform=axes[1, 0].transAxes,
    fontsize=12,
    weight="bold",
    color="red",
)

plt.suptitle(
    "Classification Examples (Using Autoencoder Latent Space)",
    fontsize=14,
    weight="bold",
)
plt.tight_layout()
plt.savefig("./autoencoder/classification_examples.png", dpi=150, bbox_inches="tight")
print("✅ Saved: ./autoencoder/classification_examples.png")

print("\n" + "=" * 60)
print("✅ ALL TASKS COMPLETE!")
print("=" * 60)
print("\n📁 Generated Files:")
print("   RECONSTRUCTION & ANOMALY DETECTION:")
print("   - training_history.png          (Autoencoder loss curves)")
print("   - detection_results.png         (6 different test cases)")
print("   - test_samples.png              (6 MNIST samples with error maps)")
print("   - loss_distribution.png         (Statistical distribution)")
print("\n   CLASSIFICATION:")
print("   - classifier_training.png       (Classifier loss & accuracy)")
print("   - confusion_matrix.png          (10x10 confusion matrix)")
print("   - classification_examples.png   (Correct/incorrect predictions)")
print("\n💡 Key Insight:")
print("   The autoencoder learned a 12D latent representation that")
print("   captures essential digit features, enabling classification!")
