import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os
from dataset import get_dataloaders
from model import get_model

# Configuration — all your settings in one place
CONFIG = {
    'batch_size': 32,
    'epochs': 10,
    'learning_rate': 0.001,
    'model_save_path': os.path.join(os.path.dirname(__file__), '..', 'models', 'best_model.pth')
}

def train_one_epoch(model, loader, criterion, optimizer, device):
    """Run one full pass through the training data."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc='Training'):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()           # Clear previous gradients
        outputs = model(images)         # Forward pass
        loss = criterion(outputs, labels)  # Calculate loss
        loss.backward()                 # Backward pass
        optimizer.step()                # Update weights

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    accuracy = 100. * correct / total
    avg_loss = total_loss / len(loader)
    return avg_loss, accuracy

def validate(model, loader, criterion, device):
    """Evaluate model on validation data without updating weights."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():               # Don't track gradients during validation
        for images, labels in tqdm(loader, desc='Validating'):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    accuracy = 100. * correct / total
    avg_loss = total_loss / len(loader)
    return avg_loss, accuracy

def train():
    # Use GPU if available, otherwise CPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on: {device}")

    # Load data and model
    train_loader, val_loader, _ = get_dataloaders(CONFIG['batch_size'])
    model = get_model(num_classes=10).to(device)

    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['learning_rate'])

    best_val_accuracy = 0.0

    for epoch in range(CONFIG['epochs']):
        print(f"\nEpoch {epoch+1}/{CONFIG['epochs']}")
        print("-" * 40)

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        print(f"Train Loss: {train_loss:.4f} | Train Accuracy: {train_acc:.2f}%")
        print(f"Val Loss:   {val_loss:.4f} | Val Accuracy:   {val_acc:.2f}%")

        # Save the model only if it's the best so far
        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc
            torch.save(model.state_dict(), CONFIG['model_save_path'])
            print(f"Model saved with accuracy: {val_acc:.2f}%")

    print(f"\nTraining complete. Best validation accuracy: {best_val_accuracy:.2f}%")

if __name__ == '__main__':
    train()