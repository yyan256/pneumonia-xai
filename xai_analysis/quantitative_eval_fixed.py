import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import numpy as np
import os
import json
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from tqdm import tqdm
import matplotlib.pyplot as plt

# 配置
model_path = "/root/autodl-tmp/best_model_new.pth"
data_dir = "/root/autodl-tmp/chest-xray-organized"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class_names = ['bacterial', 'normal', 'viral']

# 加载模型
model = models.resnet50(pretrained=False)
model.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(2048, 512),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(512, 3)
)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

class SimpleDataset(Dataset):
    def __init__(self, data_dir, class_name, transform):
        class_path = os.path.join(data_dir, 'train', class_name)
        self.paths = [os.path.join(class_path, f) for f in os.listdir(class_path) 
                      if f.endswith('.jpeg')][:30]
        self.transform = transform
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, self.paths[idx]

def compute_deletion_score(model, cam, input_tensor, target_class, n_steps=20):
    """
    Deletion score: 逐步遮挡低激活区域
    返回：AUC normalized (越低越好)
    """
    with torch.no_grad():
        original_prob = torch.softmax(model(input_tensor), dim=1)[0, target_class].item()
    
    targets = [ClassifierOutputTarget(target_class)]
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0, :]  # (H, W)
    
    probs = [original_prob]
    thresholds = np.linspace(0.1, 0.9, n_steps)
    for th in thresholds:
        mask = grayscale_cam < th  # (H, W)
        # 扩展mask到 (1, 1, H, W) 以便广播
        mask_expanded = torch.tensor(mask, dtype=torch.bool, device=input_tensor.device).unsqueeze(0).unsqueeze(0)
        masked = input_tensor.clone()
        masked[mask_expanded.expand_as(masked)] = 0
        with torch.no_grad():
            prob = torch.softmax(model(masked), dim=1)[0, target_class].item()
        probs.append(prob)
    # AUC
    auc = np.trapz(probs, dx=1.0/len(thresholds)) / original_prob
    return auc

def compute_insertion_score(model, cam, input_tensor, target_class, n_steps=20):
    """
    Insertion score: 逐步引入高激活区域
    返回：平均概率 (越高越好)
    """
    targets = [ClassifierOutputTarget(target_class)]
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0, :]  # (H, W)
    flat_indices = np.argsort(grayscale_cam.flatten())[::-1]  # 从高到低排序
    total_pixels = len(flat_indices)
    step_size = total_pixels // n_steps
    
    probs = []
    current = torch.zeros_like(input_tensor)
    for i in range(n_steps):
        end = min((i+1)*step_size, total_pixels)
        indices = flat_indices[i*step_size:end]
        # 将indices转换为2D坐标
        for idx in indices:
            h = idx // grayscale_cam.shape[1]
            w = idx % grayscale_cam.shape[1]
            current[0, :, h, w] = input_tensor[0, :, h, w]
        with torch.no_grad():
            prob = torch.softmax(model(current), dim=1)[0, target_class].item()
        probs.append(prob)
    return np.mean(probs)

print("Evaluating Insertion/Deletion scores...")
target_layers = [model.layer4[-1]]
cam = GradCAM(model=model, target_layers=target_layers)

results = {}
for class_idx, class_name in enumerate(class_names):
    dataset = SimpleDataset(data_dir, class_name, transform)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    del_scores = []
    ins_scores = []
    for img_tensor, path in tqdm(loader, desc=class_name):
        img_tensor = img_tensor.to(device)
        del_score = compute_deletion_score(model, cam, img_tensor, class_idx)
        ins_score = compute_insertion_score(model, cam, img_tensor, class_idx)
        del_scores.append(del_score)
        ins_scores.append(ins_score)
    results[class_name] = {
        'deletion_score': np.mean(del_scores),
        'deletion_std': np.std(del_scores),
        'insertion_score': np.mean(ins_scores),
        'insertion_std': np.std(ins_scores)
    }

print("\nQuantitative Results:")
for c in class_names:
    print(f"{c}: Deletion={results[c]['deletion_score']:.3f}±{results[c]['deletion_std']:.3f}, Insertion={results[c]['insertion_score']:.3f}±{results[c]['insertion_std']:.3f}")

# 保存结果
with open('quantitative_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print("\nSaved to quantitative_results.json")

# 生成柱状图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12,5))
classes = class_names
del_vals = [results[c]['deletion_score'] for c in classes]
del_err = [results[c]['deletion_std'] for c in classes]
ins_vals = [results[c]['insertion_score'] for c in classes]
ins_err = [results[c]['insertion_std'] for c in classes]

ax1.bar(classes, del_vals, yerr=del_err, capsize=5, color='#FF6B6B')
ax1.set_ylabel('Deletion Score (↓ better)')
ax1.set_title('Deletion Score')
ax1.set_ylim(0, 1)
for i, v in enumerate(del_vals):
    ax1.text(i, v+0.02, f'{v:.3f}', ha='center')

ax2.bar(classes, ins_vals, yerr=ins_err, capsize=5, color='#4ECDC4')
ax2.set_ylabel('Insertion Score (↑ better)')
ax2.set_title('Insertion Score')
ax2.set_ylim(0, 1)
for i, v in enumerate(ins_vals):
    ax2.text(i, v+0.02, f'{v:.3f}', ha='center')

plt.tight_layout()
plt.savefig('quantitative_comparison.png', dpi=300)
print("Saved quantitative_comparison.png")
