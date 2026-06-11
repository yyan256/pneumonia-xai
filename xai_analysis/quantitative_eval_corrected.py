import torch
import json
import numpy as np
import matplotlib.pyplot as plt
from torchvision import models, transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import os
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from tqdm import tqdm

class Config:
    model_path = "/root/autodl-tmp/best_model_new.pth"
    data_dir = "/root/autodl-tmp/chest-xray-organized"
    class_names = ['bacterial', 'normal', 'viral']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
    ])
cfg = Config()

class SimpleDataset(Dataset):
    def __init__(self, class_name):
        self.paths = [os.path.join(cfg.data_dir, 'train', class_name, f) 
                      for f in os.listdir(os.path.join(cfg.data_dir, 'train', class_name)) 
                      if f.endswith('.jpeg')][:30]
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        return cfg.transform(img), self.paths[idx]

model = models.resnet50(pretrained=False)
model.fc = torch.nn.Sequential(
    torch.nn.Dropout(0.3),
    torch.nn.Linear(2048, 512), torch.nn.ReLU(),
    torch.nn.Dropout(0.3),
    torch.nn.Linear(512, 3)
)
model.load_state_dict(torch.load(cfg.model_path, map_location=cfg.device))
model = model.to(cfg.device).eval()

cam = GradCAM(model=model, target_layers=[model.layer4[-1]])

def compute_deletion_score(model, cam, input_tensor, target_class, n_steps=20):
    with torch.no_grad():
        original_prob = torch.softmax(model(input_tensor), dim=1)[0, target_class].item()
    targets = [ClassifierOutputTarget(target_class)]
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0, :]
    thresholds = np.linspace(0.1, 0.9, n_steps)
    probs = [original_prob]
    for th in thresholds:
        mask = grayscale_cam < th
        mask_exp = torch.tensor(mask, dtype=torch.bool, device=input_tensor.device).unsqueeze(0).unsqueeze(0)
        masked = input_tensor.clone()
        masked[mask_exp.expand_as(masked)] = 0
        with torch.no_grad():
            prob = torch.softmax(model(masked), dim=1)[0, target_class].item()
        probs.append(prob)
    step = 1.0 / len(thresholds)
    auc = np.trapz(probs, dx=step) / original_prob if original_prob > 0 else 0
    return min(auc, 1.0)

def compute_insertion_score(model, cam, input_tensor, target_class, n_steps=20):
    targets = [ClassifierOutputTarget(target_class)]
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0, :]
    flat = np.argsort(grayscale_cam.flatten())[::-1]
    total = len(flat)
    step = total // n_steps
    current = torch.zeros_like(input_tensor)
    probs = []
    for i in range(n_steps):
        end = min((i+1)*step, total)
        for idx in flat[i*step:end]:
            h = idx // grayscale_cam.shape[1]
            w = idx % grayscale_cam.shape[1]
            current[0, :, h, w] = input_tensor[0, :, h, w]
        with torch.no_grad():
            prob = torch.softmax(model(current), dim=1)[0, target_class].item()
        probs.append(prob)
    return np.mean(probs)

results = {}
for class_idx, name in enumerate(cfg.class_names):
    ds = SimpleDataset(name)
    loader = DataLoader(ds, batch_size=1, shuffle=False)
    del_scores = []
    ins_scores = []
    for img_tensor, _ in tqdm(loader, desc=name):
        img_tensor = img_tensor.to(cfg.device)
        del_scores.append(compute_deletion_score(model, cam, img_tensor, class_idx))
        ins_scores.append(compute_insertion_score(model, cam, img_tensor, class_idx))
    results[name] = {
        'deletion': np.mean(del_scores),
        'deletion_std': np.std(del_scores),
        'insertion': np.mean(ins_scores),
        'insertion_std': np.std(ins_scores)
    }

print(json.dumps(results, indent=2))

# 保存JSON
with open('quantitative_results.json', 'w') as f:
    json.dump(results, f, indent=2)

# 绘制柱状图（英文）
classes = ['Bacterial', 'Normal', 'Viral']
del_vals = [results['bacterial']['deletion'], results['normal']['deletion'], results['viral']['deletion']]
del_err = [results['bacterial']['deletion_std'], results['normal']['deletion_std'], results['viral']['deletion_std']]
ins_vals = [results['bacterial']['insertion'], results['normal']['insertion'], results['viral']['insertion']]
ins_err = [results['bacterial']['insertion_std'], results['normal']['insertion_std'], results['viral']['insertion_std']]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12,5))
ax1.bar(classes, del_vals, yerr=del_err, capsize=5, color='#FF6B6B')
ax1.set_ylabel('Deletion Score (↓ better)')
ax1.set_title('Deletion Score')
ax1.set_ylim(0, 1.2)
ax2.bar(classes, ins_vals, yerr=ins_err, capsize=5, color='#4ECDC4')
ax2.set_ylabel('Insertion Score (↑ better)')
ax2.set_title('Insertion Score')
ax2.set_ylim(0, 1.1)
plt.tight_layout()
plt.savefig('quantitative_comparison_final.png', dpi=300)
print("Saved quantitative_comparison_final.png")
