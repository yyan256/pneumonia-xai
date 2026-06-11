import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import os
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = "/root/autodl-tmp/best_model_new.pth"
data_dir = "/root/autodl-tmp/chest-xray-organized"
class_names = ['bacterial', 'normal', 'viral']
class_names_display = ['Bacterial', 'Normal', 'Viral']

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
inv_normalize = transforms.Normalize(
    mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
    std=[1/0.229, 1/0.224, 1/0.225]
)

# 收集错误样本（每类找2个）
errors = []
for class_idx, class_name in enumerate(class_names):
    class_dir = os.path.join(data_dir, 'train', class_name)
    count = 0
    for fname in sorted(os.listdir(class_dir)):
        if not fname.endswith('.jpeg'):
            continue
        img_path = os.path.join(class_dir, fname)
        img = Image.open(img_path).convert('RGB')
        img_tensor = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(img_tensor)
            pred = torch.argmax(out, dim=1).item()
        if pred != class_idx:
            errors.append((class_name, class_names[pred], img_path))
            count += 1
            if count >= 2:
                break
    if len(errors) >= 6:
        break

print(f"Found {len(errors)} error cases")

target_layers = [model.layer4[-1]]
cam = GradCAM(model=model, target_layers=target_layers)
os.makedirs('error_cases_english', exist_ok=True)

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
for idx, (true_class, pred_class, img_path) in enumerate(errors[:6]):
    img = Image.open(img_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)
    true_idx = class_names.index(true_class)
    targets = [ClassifierOutputTarget(true_idx)]
    grayscale_cam = cam(input_tensor=img_tensor, targets=targets)[0, :]
    img_disp = inv_normalize(img_tensor[0]).permute(1,2,0).cpu().numpy()
    img_disp = np.clip(img_disp, 0, 1)
    overlay = show_cam_on_image(img_disp, grayscale_cam, use_rgb=True)
    
    ax = axes[idx//3, idx%3]
    ax.imshow(overlay)
    ax.set_title(f'True: {class_names_display[true_idx]}\nPred: {class_names_display[class_names.index(pred_class)]}')
    ax.axis('off')
    plt.imsave(f'error_cases_english/error_{idx+1}_{true_class}_as_{pred_class}.png', overlay)

plt.tight_layout()
plt.savefig('error_cases_grid_english.png', dpi=300)
print("✅ Saved error_cases_grid_english.png")
