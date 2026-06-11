import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
import warnings
warnings.filterwarnings('ignore')

class Config:
    # 使用正确的三分类数据路径
    model_path = "/root/autodl-tmp/best_model_improved.pth"
    data_dir = "/root/autodl-tmp/chest-xray-organized"
    
    output_dir = "./heatmaps"
    os.makedirs(output_dir, exist_ok=True)
    
    # 三分类（目录名是小写）
    class_names = ['bacterial', 'normal', 'viral']
    class_names_ch = ['细菌性肺炎', '正常', '病毒性肺炎']
    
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
    print(f"   Loading model from: {config.model_path}")
    
    if not os.path.exists(config.model_path):
        print(f"   ❌ Model file not found!")
        print(f"   Available models:")
        os.system("ls -la /root/autodl-tmp/*.pth 2>/dev/null")
        return None
    
    model = models.resnet50(pretrained=False)
    checkpoint = torch.load(config.model_path, map_location=config.device)
    
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
    
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Linear(256, 3)
    )
    
    model.load_state_dict(state_dict, strict=False)
    model = model.to(config.device)
    model.eval()
    print(f"   ✓ Model loaded on {config.device}")
    return model

class PneumoniaDataset(Dataset):
    def __init__(self, data_dir, class_name, transform=None):
        # 构建 train 目录下的类别路径
        self.class_path = os.path.join(data_dir, 'train', class_name)
        
        if not os.path.exists(self.class_path):
            print(f"   ❌ Path not found: {self.class_path}")
            print(f"   Available directories in {data_dir}/train:")
            if os.path.exists(os.path.join(data_dir, 'train')):
                for d in os.listdir(os.path.join(data_dir, 'train')):
                    print(f"      - {d}")
            self.image_paths = []
            return
        
        self.image_paths = [os.path.join(self.class_path, f) 
                           for f in os.listdir(self.class_path) 
                           if f.lower().endswith(('.jpeg', '.jpg', '.png'))]
        self.transform = transform
        print(f"   ✓ Found {len(self.image_paths)} images for {class_name}")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, img_path

def generate_heatmaps(model, dataset, class_idx, class_name, class_name_ch):
    target_layers = [model.layer4[-1]]
    cam = GradCAM(model=model, target_layers=target_layers)
    
    class_output_dir = os.path.join(config.output_dir, class_name)
    os.makedirs(class_output_dir, exist_ok=True)
    
    results = []
    
    for i in range(min(len(dataset), config.num_samples_per_class)):
        try:
            tensor_img, img_path = dataset[i]
            img_name = os.path.basename(img_path)
            input_tensor = tensor_img.unsqueeze(0).to(config.device)
            
            with torch.no_grad():
                output = model(input_tensor)
                pred_class = torch.argmax(output, dim=1).item()
                probs = torch.softmax(output, dim=1)[0]
                confidence = probs[class_idx].item()
            
            grayscale_cam = cam(input_tensor=input_tensor, target_category=class_idx)
            grayscale_cam = grayscale_cam[0, :]
            
            img_display = config.inv_normalize(tensor_img).permute(1, 2, 0).cpu().numpy()
            img_display = np.clip(img_display, 0, 1)
            visualization = show_cam_on_image(img_display, grayscale_cam, use_rgb=True)
            
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            axes[0].imshow(img_display)
            axes[0].set_title(f'Original - {class_name_ch}\n{img_name[:20]}')
            axes[0].axis('off')
            
            axes[1].imshow(grayscale_cam, cmap='jet')
            axes[1].set_title(f'Grad-CAM Heatmap\nConfidence: {confidence:.3f}')
            axes[1].axis('off')
            
            axes[2].imshow(visualization)
            axes[2].set_title(f'Overlay\nPred: {config.class_names_ch[pred_class]}')
            axes[2].axis('off')
            
            plt.tight_layout()
            save_path = os.path.join(class_output_dir, f'heatmap_{i+1:02d}_{img_name}')
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            results.append({
                'img_name': img_name, 
                'confidence': confidence, 
                'pred_correct': (pred_class == class_idx)
            })
            print(f"  [{i+1}/{config.num_samples_per_class}] {img_name[:40]}... (conf={confidence:.3f})")
        except Exception as e:
            print(f"  Error on sample {i}: {e}")
            continue
    
    return results

def main():
    print("="*60)
    print("Grad-CAM Heatmap Generation for Pneumonia Classification")
    print("="*60)
    
    print(f"\n[Config]")
    print(f"   Data path: {config.data_dir}")
    print(f"   Model path: {config.model_path}")
    print(f"   Output dir: {config.output_dir}")
    print(f"   Device: {config.device}")
    
    # 检查数据目录
    print("\n[1/4] Checking data directory...")
    if not os.path.exists(config.data_dir):
        print(f"   ❌ Data directory not found: {config.data_dir}")
        return
    print(f"   ✓ Data directory exists")
    
    train_dir = os.path.join(config.data_dir, 'train')
    if not os.path.exists(train_dir):
        print(f"   ❌ No 'train' subdirectory found")
        return
    print(f"   ✓ Train directory: {train_dir}")
    
    # 显示可用的类别
    available_classes = [d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
    print(f"   Available classes: {available_classes}")
    
    # 加载模型
    print("\n[2/4] Loading model...")
    model = load_model()
    if model is None:
        return
    
    # 生成热力图
    all_results = {}
    for idx, (class_name, class_name_ch) in enumerate(zip(config.class_names, config.class_names_ch)):
        print(f"\n[3/4] Processing {class_name_ch} ({class_name})...")
        dataset = PneumoniaDataset(config.data_dir, class_name, config.transform)
        if len(dataset) == 0:
            print(f"   ⚠️ No images found, skipping {class_name}")
            continue
        results = generate_heatmaps(model, dataset, idx, class_name, class_name_ch)
        all_results[class_name] = results
    
    # 总结
    print("\n[4/4] Summary:")
    total_correct = 0
    total_samples = 0
    for class_name, results in all_results.items():
        if results:
            correct = sum([r['pred_correct'] for r in results])
            total_correct += correct
            total_samples += len(results)
            print(f"   {class_name}: {correct}/{len(results)} correct ({100*correct/len(results):.1f}%)")
    
    if total_samples > 0:
        print(f"\n   Overall accuracy: {total_correct}/{total_samples} ({100*total_correct/total_samples:.1f}%)")
    
    print(f"\n✅ Heatmaps saved to: {config.output_dir}")
    print(f"   - bacterial/")
    print(f"   - normal/")
    print(f"   - viral/")

if __name__ == "__main__":
    main()
