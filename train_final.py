import torch
import torch.nn as nn
from torchvision import transforms, models
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import os
import glob
from tqdm import tqdm
import numpy as np
from sklearn.model_selection import train_test_split

# 配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

class PneumoniaDataset(Dataset):
    """自定义数据集，支持各种图片格式"""
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, self.labels[idx]
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            return torch.zeros(3, 224, 224), self.labels[idx]

def load_data(data_dir):
    """加载所有图片"""
    class_names = ['bacterial', 'normal', 'viral']
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    
    all_paths = []
    all_labels = []
    
    for class_name in class_names:
        class_dir = os.path.join(data_dir, 'train', class_name)
        if not os.path.exists(class_dir):
            print(f"⚠️ {class_dir} not found, skipping...")
            continue
        
        # 支持多种图片格式
        extensions = ['*.jpeg', '*.jpg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
        paths = []
        for ext in extensions:
            paths.extend(glob.glob(os.path.join(class_dir, ext)))
        
        print(f"  {class_name}: {len(paths)} images")
        all_paths.extend(paths)
        all_labels.extend([class_to_idx[class_name]] * len(paths))
    
    return all_paths, all_labels, class_names

print("📂 Loading data...")
data_dir = "/root/autodl-tmp/chest-xray-organized"
paths, labels, class_names = load_data(data_dir)

print(f"\nTotal images: {len(paths)}")
print(f"Classes: {class_names}")

# 划分训练集和验证集
train_paths, val_paths, train_labels, val_labels = train_test_split(
    paths, labels, test_size=0.2, random_state=42, stratify=labels
)

print(f"\nTraining samples: {len(train_paths)}")
print(f"Validation samples: {len(val_paths)}")

# 数据增强
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# 创建数据集
train_dataset = PneumoniaDataset(train_paths, train_labels, train_transform)
val_dataset = PneumoniaDataset(val_paths, val_labels, val_transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)

# 创建模型
print("\n🏗️ Creating model...")
model = models.resnet50(pretrained=True)
model.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(2048, 512),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(512, 3)
)
model = model.to(device)

# 训练配置
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

# 训练
print("\n🚀 Starting training...")
best_acc = 0

for epoch in range(30):
    # 训练
    model.train()
    train_correct = 0
    train_total = 0
    train_loss = 0
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/30")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        _, predicted = outputs.max(1)
        train_total += labels.size(0)
        train_correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({'loss': loss.item(), 'acc': 100.*train_correct/train_total})
    
    train_acc = 100. * train_correct / train_total
    
    # 验证
    model.eval()
    val_correct = 0
    val_total = 0
    val_loss = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            _, predicted = outputs.max(1)
            val_total += labels.size(0)
            val_correct += predicted.eq(labels).sum().item()
    
    val_acc = 100. * val_correct / val_total
    scheduler.step()
    
    print(f"Epoch {epoch+1}: Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%, LR: {scheduler.get_last_lr()[0]:.6f}")
    
    # 保存最佳模型
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), "/root/autodl-tmp/best_model_new.pth")
        print(f"  ✓ Saved best model with accuracy: {val_acc:.2f}%")

print(f"\n✅ Training completed!")
print(f"📊 Best validation accuracy: {best_acc:.2f}%")
print(f"💾 Model saved to: /root/autodl-tmp/best_model_new.pth")

# 最终评估
print("\n📈 Final evaluation on validation set:")
model.eval()
all_preds = []
all_labels_list = []
all_probs = []

with torch.no_grad():
    for images, labels in val_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels_list.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

from sklearn.metrics import classification_report, confusion_matrix
print("\nClassification Report:")
print(classification_report(all_labels_list, all_preds, target_names=class_names))

print("\nConfusion Matrix:")
cm = confusion_matrix(all_labels_list, all_preds)
print(cm)

# 每类准确率
for i, name in enumerate(class_names):
    acc = cm[i, i] / cm[i].sum() if cm[i].sum() > 0 else 0
    print(f"  {name}: {acc:.2%}")

print("\n✅ Training complete! You can now run the heatmap generation script.")
