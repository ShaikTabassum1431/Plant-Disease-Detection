# Import necessary libraries
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, SubsetRandomSampler
from torchvision import datasets
import numpy as np
from datetime import datetime

# Define the CNN architecture in PyTorch
class CNN(nn.Module):
    def __init__(self, K):
        super(CNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),  # First Conv layer
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(2),  # First Max Pooling
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(2),  # Second Max Pooling
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),
            nn.MaxPool2d(2),  # Third Max Pooling
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(256),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(256),
            nn.MaxPool2d(2),  # Fourth Max Pooling
        )

        self.dense_layers = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(50176, 1024),  # Adjust input size if needed
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(1024, K),
        )

    def forward(self, X):
        out = self.conv_layers(X)
        out = out.view(-1, 50176)  # Flatten the output for dense layers
        out = self.dense_layers(out)
        return out

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Dataset paths
data_train_path = "C:\\Users\\mansu\\OneDrive\\Desktop\\projects\\Plant disease Detection and Classification using Artificial Intelligence\\New Plant Diseases Dataset(Augmented)\\train"
data_val_path = "C:\\Users\\mansu\\OneDrive\\Desktop\\projects\\Plant disease Detection and Classification using Artificial Intelligence\\New Plant Diseases Dataset(Augmented)\\valid"
data_test_path = "C:\\Users\\mansu\\OneDrive\\Desktop\\projects\\Plant disease Detection and Classification using Artificial Intelligence\\New Plant Diseases Dataset(Augmented)\\test"

# Transformations for the input data
transform = transforms.Compose([
    transforms.Resize(255),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])

# Load the dataset
dataset = datasets.ImageFolder(data_train_path, transform=transform)
dataset_size = len(dataset)
indices = list(range(dataset_size))
split = int(np.floor(0.85 * dataset_size))  # Train size
validation = int(np.floor(0.70 * split))  # Validation size

# Split into train, validation, and test
np.random.shuffle(indices)
train_indices, validation_indices, test_indices = (
    indices[:validation],
    indices[validation:split],
    indices[split:],
)

train_sampler = SubsetRandomSampler(train_indices)
validation_sampler = SubsetRandomSampler(validation_indices)
test_sampler = SubsetRandomSampler(test_indices)

# Create DataLoader objects
batch_size = 64
train_loader = DataLoader(dataset, batch_size=batch_size, sampler=train_sampler)
validation_loader = DataLoader(dataset, batch_size=batch_size, sampler=validation_sampler)
test_loader = DataLoader(dataset, batch_size=batch_size, sampler=test_sampler)

# Create the model
num_classes = len(dataset.classes)  # Get the number of classes from dataset
model = CNN(num_classes).to(device)

# Define the loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Train the model
num_epochs = 5  # Number of epochs for training
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {running_loss/len(train_loader):.4f}")

# Save the model's state dictionary (weights)
torch.save(model.state_dict(), 'plant_disease_model_1_latest.pt')
print("Model training complete and saved successfully.")
