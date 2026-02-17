import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from data_loader import get_data_loaders
from model import get_model

def train_model(train_dir, val_dir, test_dir, num_epochs=10):
    print("Loading data...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    
    # All 15 vegetable classes with max 100 images per class
    selected_classes = ['Bean', 'Bitter_Gourd', 'Bottle_Gourd', 'Brinjal', 'Broccoli', 
                       'Cabbage', 'Capsicum', 'Carrot', 'Cauliflower', 'Cucumber', 
                       'Papaya', 'Potato', 'Pumpkin', 'Radish', 'Tomato']
    
    train_loader, val_loader, test_loader, class_names = get_data_loaders(
        train_dir, val_dir, test_dir, selected_classes=selected_classes, max_images_per_class=100
    )
    print(f"Loaded {len(class_names)} classes: {class_names}", flush=True)
    print(f"Training samples: {len(train_loader.dataset)}, Validation samples: {len(val_loader.dataset)}", flush=True)
    
    model = get_model(len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    print(f"\nStarting training for {num_epochs} epochs...\n", flush=True)
    
    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []
    
    for epoch in range(num_epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        train_loss = running_loss / len(train_loader)
        train_acc = correct / total
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)
        
        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                val_loss += criterion(outputs, labels).item()
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        val_loss = val_loss / len(val_loader)
        val_acc = correct / total
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)
        
        print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}", flush=True)
    
    torch.save(model.state_dict(), "vegetable_classifier.pth")
    
    # Plot training curves
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_accuracies, label="Train Accuracy")
    plt.plot(val_accuracies, label="Validation Accuracy")
    plt.title("Model Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.title("Model Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("training_curves.png")
    
    return model, class_names

if __name__ == "__main__":
    # Dataset paths pointing to Vegetable Images folder
    train_dir = r"Vegetable Images\train"
    val_dir = r"Vegetable Images\test"  # Using test as validation (no validation folder available)
    test_dir = r"Vegetable Images\test"
    train_model(train_dir, val_dir, test_dir)