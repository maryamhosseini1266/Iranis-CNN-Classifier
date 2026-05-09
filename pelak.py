
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
from PIL import Image
import warnings
from torch.utils.data import Subset
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"✅ device :{device}")

data_dir = r"Iranis-dataset-master1/DataSet_Images"  

if not os.path.exists(data_dir):
    print(f"Error! the path is unvalid!")
    exit(1)


transform_train = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomRotation(5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

transform_val = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


full_dataset = datasets.ImageFolder(data_dir, transform=transform_train)
class_names = full_dataset.classes
num_classes = len(class_names)
small_size = int (0.2 * len(full_dataset))
full_dataset = Subset(full_dataset, list(range(small_size)))

print(f" #Classes : {num_classes}")
print(f" #Pictures : {len(full_dataset)}")


print(f" Some Sample Classes : {class_names[:10]} ...")


train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)

#The CNN Model 

class IranisCNN(nn.Module):
    def __init__(self, num_classes=32):
        super(IranisCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.25),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.25),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.25),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.AdaptiveAvgPool2d(1)
        )
        self.fc_layers = nn.Sequential(
            nn.Flatten(), nn.Linear(256, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x

model = IranisCNN(num_classes=num_classes).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

#Traning Step :

num_epochs = 5
train_losses = []
val_losses = []
val_accuracies = []

print("\nStart Training ...")
print("="*60)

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

    avg_train_loss = running_loss / len(train_loader)
    train_losses.append(avg_train_loss)

    # Validation 
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_val_loss = val_loss / len(val_loader)
    accuracy = 100 * correct / total
    val_losses.append(avg_val_loss)
    val_accuracies.append(accuracy)

    print(f"Epoch [{epoch+1:2}/{num_epochs}] | Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Acc: {accuracy:.2f}%")

print("\nTraining Completed!")

# Saving Model

torch.save(model.state_dict(), 'iranis_model.pth')
print("Model saved: iranis_model.pth")
 
 
plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
plt.plot(train_losses, label='Train Loss', linewidth=2, color='blue')
plt.plot(val_losses, label='Validation Loss', linewidth=2, color='red')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Through Time')
plt.legend()
plt.grid(True)


plt.subplot(2, 2, 2)
plt.plot(val_accuracies, linewidth=2, color='green', marker='o')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.title('Accuracy Through Time')
plt.grid(True)
for i, acc in enumerate(val_accuracies):
    if i % 5 == 0 or i == len(val_accuracies)-1:
        plt.annotate(f'{acc:.1f}%', (i, acc), textcoords="offset points", xytext=(0,10), ha='center')


model.eval()
images, labels = next(iter(val_loader))
images, labels = images.to(device), labels.to(device)
outputs = model(images)
_, preds = torch.max(outputs, 1)


plt.subplot(2, 2, (3, 4))
fig, axes = plt.subplots(3, 4, figsize=(12, 8))
axes = axes.flatten()

for idx in range(min(12, len(images))):
    img = images[idx].cpu().numpy().transpose(1, 2, 0)
    # denormalize
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = std * img + mean
    img = np.clip(img, 0, 1)

    true_label = class_names[labels[idx].item()]
    pred_label = class_names[preds[idx].item()]
    color = 'green' if true_label == pred_label else 'red'

    axes[idx].imshow(img)
    axes[idx].set_title(f'True: {true_label}\nPred: {pred_label}', fontsize=9, color=color)
    axes[idx].axis('off')

plt.suptitle('Predicted Samples : True = Green / False = Red', fontsize=14)
plt.tight_layout()
plt.savefig('training_results.png', dpi=150, bbox_inches='tight')
plt.show()




#(Confusion Matrix)

model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in val_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())


plt.figure(figsize=(12, 10))
cm = confusion_matrix(all_labels, all_preds)
cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100


show_classes = min(15, len(class_names))
sns.heatmap(cm_percent[:show_classes, :show_classes], 
            annot=True, 
            fmt='.1f', 
            cmap='Blues',
            xticklabels=class_names[:show_classes],
            yticklabels=class_names[:show_classes])
plt.title('Confusion Matrix', fontsize=14)
plt.xlabel('Predicted')
plt.ylabel('Real')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()




print("\n" + "="*60)
print("The Final Report Of the Model : ")
print("="*60)
print(f"The Best Accuracy :  {max(val_accuracies):.2f}%")
print(f"Final Accuracy :  {val_accuracies[-1]:.2f}%")
print(f"The Number of Classes : {num_classes}")
print(f"The number of training pictures :  {len(train_dataset)}")
print(f"The number of Validation pictures :  {len(val_dataset)}")


def predict_image(image_path, model, class_names):
    """
   Predict a new Picture !
    """
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        outputs = model(image_tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)

    return class_names[predicted.item()], confidence.item()* 100

print("\nFor Predincting a new picture : ")
print('   predicted_class, confidence = predict_image("path/to/image.jpg", model, class_names)')

print("\n" + "="*60)
print("The Project has been done sucsessfully!!!!")
print("="*60)