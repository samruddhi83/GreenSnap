import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class VegetableDataset(Dataset):
    def __init__(self, data_dir, transform=None, selected_classes=None, max_images_per_class=100):
        self.data_dir = data_dir
        self.transform = transform
        self.images = []
        self.labels = []
        
        # All 15 vegetable classes
        if selected_classes is None:
            selected_classes = ['Bean', 'Bitter_Gourd', 'Bottle_Gourd', 'Brinjal', 'Broccoli', 
                               'Cabbage', 'Capsicum', 'Carrot', 'Cauliflower', 'Cucumber', 
                               'Papaya', 'Potato', 'Pumpkin', 'Radish', 'Tomato']
        
        self.class_names = sorted([name for name in os.listdir(data_dir) if name in selected_classes])
        self.class_map = {name: idx for idx, name in enumerate(self.class_names)}
        
        for class_name in self.class_names:
            class_path = os.path.join(data_dir, class_name)
            img_count = 0
            for img_name in os.listdir(class_path):
                if img_count >= max_images_per_class:
                    break
                img_path = os.path.join(class_path, img_name)
                self.images.append(img_path)
                self.labels.append(self.class_map[class_name])
                img_count += 1
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (224, 224))
        
        if self.transform:
            img = self.transform(img)
        
        return img, label

def get_data_loaders(train_dir, val_dir, test_dir, batch_size=32, selected_classes=None, max_images_per_class=100):
    transform_train = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
    ])
    transform_val_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    train_dataset = VegetableDataset(train_dir, transform=transform_train, selected_classes=selected_classes, max_images_per_class=max_images_per_class)
    val_dataset = VegetableDataset(val_dir, transform=transform_val_test, selected_classes=selected_classes, max_images_per_class=max_images_per_class)
    test_dataset = VegetableDataset(test_dir, transform=transform_val_test, selected_classes=selected_classes, max_images_per_class=max_images_per_class)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    
    return train_loader, val_loader, test_loader, train_dataset.class_names