import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import os
import warnings
warnings.filterwarnings('ignore')

class Config:
    model_path = "/root/autodl-tmp/best_model_new.pth"
    data_dir = "/root/autodl-tmp/chest-xray-organized"
    output_dir = "./heatmaps_english"
    os.makedirs(output_dir, exist_ok=True)
    
    class_names = ['bacterial', 'normal', 'viral']
    class_names_en = ['Bacterial', 'Normal', 'Viral']   # 英文标签
    
    num_samples_per_class = 10
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    inv_normalize = transforms.Normalize(
        mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
        std=[1/0.229, 1/0.224, 1/0.225]
    )

config = Config()

def load_model():
    print(f"Loading model from: {config.model_path}")
    model = models.resnet50(pretrained=False)
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(2048, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, 3)
    )
    model.load_state_dict(torch.load(config.model_path, map_location=config.device))
    model = model.to(config.device)
    model.eval()
    return model

class PneumoniaDataset(Dataset):
    def __init__(self, data_dir, class_name, transform=None):
        self.class_path = os.path.join(data_dir, 'train', class_name)
        self.image_paths = [os.path.join(self.class_path, f) 
                           for f in os.listdir(self.class_path) 
                           if f.endswith('.jpeg')]
        self.transform = transform
        print(f"Found {len(self.image_paths)} images for {class_name}")
    def __len__(self):
        return len(self.image_paths)
    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, self.image_paths[idx]

def generate_heatmaps(model, dataset, class_idx, class_name, class_name_en):
    target_layers = [model.layer4[-1]]
    cam = GradCAM(model=model, target_layers=target_layers)
    class_output_dir = os.path.join(config.output_dir, class_name)
    os.makedirs(class_output_dir, exist_ok=True)
    
    for i in range(min(len(dataset), config.num_samples_per_class)):
        tensor_img, img_path = dataset[i]
        img_name = os.path.basename(img_path)
        input_tensor = tensor_img.unsqueeze(0).to(config.device)
        
        with torch.no_grad():
            output = model(input_tensor)
            pred_class = torch.argmax(output, dim=1).item()
            probs = torch.softmax(output, dim=1)[0]
            confidence = probs[class_idx].item()
        
        targets = [ClassifierOutputTarget(class_idx)]
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0, :]
        
        img_display = config.inv_normalize(tensor_img).permute(1,2,0).cpu().numpy()
        img_display = np.clip(img_display, 0, 1)
        overlay = show_cam_on_image(img_display, grayscale_cam, use_rgb=True)
        
        # 英文标题
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(img_display)
        axes[0].set_title(f'Original - {class_name_en}', fontsize=12)
        axes[0].axis('off')
        
        axes[1].imshow(grayscale_cam, cmap='jet')
        axes[1].set_title(f'Grad-CAM Heatmap\nConfidence: {confidence:.3f}', fontsize=12)
        axes[1].axis('off')
        
        axes[2].imshow(overlay)
        axes[2].set_title(f'Overlay - Pred: {config.class_names_en[pred_class]}', fontsize=12)
        axes[2].axis('off')
        
        plt.tight_layout()
        save_path = os.path.join(class_output_dir, f'heatmap_{i+1:02d}_{img_name}')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  [{i+1}/{config.num_samples_per_class}] {img_name}")
    
def main():
    print("Generating Grad-CAM heatmaps (English labels)")
    model = load_model()
    for idx, (class_name, class_name_en) in enumerate(zip(config.class_names, config.class_names_en)):
        print(f"\nProcessing {class_name_en}...")
        dataset = PneumoniaDataset(config.data_dir, class_name, config.transform)
        generate_heatmaps(model, dataset, idx, class_name, class_name_en)
    print(f"\nDone. Heatmaps saved to: {config.output_dir}")

if __name__ == "__main__":
    main()
