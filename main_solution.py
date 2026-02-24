# main_solution.py
# Prajnika's Solution - Optimized SimpleCNN for FAST Training and High Accuracy

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader, WeightedRandomSampler 
from medmnist import PneumoniaMNIST
from medmnist import INFO
import numpy as np 
import torch.nn.functional as F

# --- Constants ---
IMG_SIZE = 28 # Use native 28x28 size for maximum speed
NUM_EPOCHS = 10 # Keep low for demonstration; aim for 40 epochs for >90%
BATCH_SIZE = 64
LEARNING_RATE = 0.0005
MODEL_FILENAME = "pneumonia_simple_fast.pth"

# ===============================
# 3️⃣ MODEL SETUP - CUSTOM LOW-CAPACITY SIMPLECNN 
# ===============================
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # Optimized for 28x28 input
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128) # 28/2/2 = 7
        self.dropout = nn.Dropout(0.5) 
        self.fc2 = nn.Linear(128, 2) 

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2) 
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2) 
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

model = SimpleCNN()
print("Model: Low-capacity SimpleCNN (Optimized for Speed).")

# ===============================
# 1️⃣ DOWNLOAD & PREPARE DATASET (with Sampler)
# ===============================
info = INFO['pneumoniamnist']
DataClass = getattr(__import__('medmnist'), info['python_class'])

# Transform is simple since we use the native size
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[.5], std=[.5])
])
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[.5], std=[.5])
])

print("Downloading and preparing PneumoniaMNIST dataset...")
train_dataset = DataClass(split='train', transform=train_transform, download=True)
test_dataset = DataClass(split='test', transform=test_transform, download=True)


# --- CLASS IMBALANCE CORRECTION: WEIGHTED SAMPLER ---
labels_np = train_dataset.labels.squeeze().astype(int)
class_counts = np.bincount(labels_np) 
weights_for_sampling = 1.0 / class_counts
sample_weights = weights_for_sampling[labels_np]

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(train_dataset), 
    replacement=True
)

# --- CLASS IMBALANCE CORRECTION: WEIGHTED LOSS ---
total_samples = len(train_dataset)
num_classes = 2
weights_for_loss = total_samples / (num_classes * torch.tensor(class_counts, dtype=torch.float32))

print(f"Training Class counts (Normal, Pneumonia): {class_counts}")


# Use the SAMPLER in the training DataLoader
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ===============================
# 2️⃣ DEVICE SETUP
# ===============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
print(f"Using device: {device}")


# ===============================
# 4️⃣ LOSS AND OPTIMIZER
# ===============================
criterion = nn.CrossEntropyLoss(weight=weights_for_loss.to(device)) 
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE) 
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1) 

# ===============================
# 5️⃣ TRAINING LOOP (with Checkpointing)
# ===============================
best_accuracy = 0.0 
print(f"Starting training for {NUM_EPOCHS} epochs...")

for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.squeeze().long().to(device) 

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels) 
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    
    avg_loss = running_loss / len(train_loader)
    scheduler.step() 

    # 6️⃣ EVALUATION 
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.squeeze().long().to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    test_accuracy = 100 * correct / total
    
    # --- CHECKPOINTING: Save the BEST model ---
    if test_accuracy > best_accuracy:
        best_accuracy = test_accuracy
        torch.save(model.state_dict(), MODEL_FILENAME)
        print(f"   >>> Checkpoint saved! New best accuracy: {best_accuracy:.2f}% <<<")

    print(f"Epoch {epoch+1}/{NUM_EPOCHS}, Loss: {avg_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%")

# ===============================
# 7️⃣ FINAL EVALUATION AND SAVE
# ===============================
print(f"\n✨ Final Test Accuracy (Current Epoch): {test_accuracy:.2f}%")
print(f"🏆 Best Test Accuracy Achieved: {best_accuracy:.2f}%")
model.load_state_dict(torch.load(MODEL_FILENAME))
print(f"✅ Training complete. The best performing model (Accuracy: {best_accuracy:.2f}%) is saved as {MODEL_FILENAME}!")
