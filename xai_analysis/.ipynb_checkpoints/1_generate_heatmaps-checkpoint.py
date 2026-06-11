"""
脚本功能：
1. 加载训练好的模型
2. 对细菌性、病毒性、正常三类生成Grad-CAM热力图
3. 保存原始图像、热力图、叠加图
"""

import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置参数 ====================
class Config:
    # 模型路径（根据你的实际路径修改）
    model_path = "best_model_improved.pth"  # 你的模型路径
    
    # 数据集路径（根据你的实际路径修改）
    data_dir = "/root/autodl-tmp/chest-xray-pneumonia/chest_xray/chest_xray"  # 你的数据集路径
    
    # 输出路径
    output_dir = "./heatmaps"
    os.makedirs(output_dir, exist_ok=True)
    
    # 类别映射（根据你的实际情况调整）
    class_names = ['bacterial_pneumonia', 'normal', 'viral_pneumonia']
    class_names_ch = ['细菌性肺炎', '正常', '病毒性肺炎']
    
    # 每类生成多少张热力图
    num_samples_per_class = 10
    
    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 图像预处理
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # 反标准化（用于显示）
    inv_normalize = transforms.Normalize(
        mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
        std=[1/0.229, 1/0.224, 1/0.225]
    )

config = Config()

# ==================== 加载模型（修正版） ====================
def load_model():
    """加载训练好的ResNet50模型（自动适配分类头结构）"""
    
    print(f"   Loading model from: {config.model_path}")
    
    # 检查模型文件
    if not os.path.exists(config.model_path):
        print(f"   ❌ Model file not found!")
        print(f"   Current directory: {os.getcwd()}")
        print(f"   Looking for: {config.model_path}")
        print(f"   Files in current dir: {os.listdir('.')}")
        return None
    
    # 创建基础模型
    model = models.resnet50(pretrained=False)
    
    # 加载checkpoint
    checkpoint = torch.load(config.model_path, map_location=config.device)
    
    # 提取state_dict
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
        print("   Found checkpoint with 'model_state_dict' key")
    elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
        print("   Found checkpoint with 'state_dict' key")
    else:
        state_dict = checkpoint
        print("   Direct state_dict loading")
    
    # 检查分类头的结构
    fc_keys = [k for k in state_dict.keys() if k.startswith('fc.')]
    print(f"   Detected classifier keys: {fc_keys[:5]}...")
    
    in_features = model.fc.in_features
    
    if 'fc.1.weight' in state_dict and 'fc.4.weight' in state_dict:
        # 4层结构：fc.0, fc.1, fc.2, fc.3, fc.4
        print("   Building 4-layer classifier (Linear->ReLU->Dropout->Linear->ReLU->Linear)")
        model.fc = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, len(config.class_names))
        )
    elif 'fc.1.weight' in state_dict:
        # 2层结构：Linear->ReLU->Dropout->Linear
        print("   Building 2-layer classifier (Linear->ReLU->Dropout->Linear)")
        model.fc = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, len(config.class_names))
        )
    else:
        # 标准单层
        print("   Building single-layer classifier")
        model.fc = nn.Linear(in_features, len(config.class_names))
    
    # 加载权重（忽略形状不匹配的键）
    try:
        model.load_state_dict(state_dict, strict=False)
        print("   ✓ Model loaded successfully (strict=False)")
    except Exception as e:
        print(f"   Warning: {e}")
        # 手动加载
        model_dict = model.state_dict()
        filtered_dict = {k: v for k, v in state_dict.items() if k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(filtered_dict)
        model.load_state_dict(model_dict)
        print(f"   ✓ Loaded {len(filtered_dict)}/{len(model_dict)} layers")
    
    model = model.to(config.device)
    model.eval()
    
    return model

# ==================== 数据集类 ====================
class PneumoniaDataset(Dataset):
    """自定义数据集类"""
    def __init__(self, root_dir, class_name, transform=None):
        self.class_path = os.path.join(root_dir, class_name)
        
        # 检查路径是否存在
        if not os.path.exists(self.class_path):
            print(f"   Warning: Path not found: {self.class_path}")
            # 尝试其他可能的目录名
            alternatives = {
                'bacterial_pneumonia': ['BACTERIA', 'bacteria', 'PNEUMONIA_BACTERIA'],
                'normal': ['NORMAL', 'normal'],
                'viral_pneumonia': ['VIRUS', 'virus', 'PNEUMONIA_VIRUS']
            }
            for alt in alternatives.get(class_name, []):
                alt_path = os.path.join(root_dir, alt)
                if os.path.exists(alt_path):
                    self.class_path = alt_path
                    print(f"   Using alternative path: {self.class_path}")
                    break
        
        self.image_paths = [os.path.join(self.class_path, f) 
                           for f in os.listdir(self.class_path) 
                           if f.endswith(('.jpeg', '.jpg', '.png'))]
        self.transform = transform
        self.class_idx = config.class_names.index(class_name)
        
        print(f"   Found {len(self.image_paths)} images for {class_name}")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, img_path

# ==================== 生成热力图 ====================
def generate_heatmaps(model, dataset, class_idx, class_name, class_name_ch):
    """为指定类别的所有图像生成热力图"""
    
    # 选择目标层（ResNet50的最后一个卷积层）
    target_layers = [model.layer4[-1]]
    
    # 创建Grad-CAM对象
    cam = GradCAM(model=model, target_layers=target_layers)
    
    # 输出子文件夹
    class_output_dir = os.path.join(config.output_dir, class_name)
    os.makedirs(class_output_dir, exist_ok=True)
    
    results = []
    
    for i in range(min(len(dataset), config.num_samples_per_class)):
        try:
            # 获取图像
            tensor_img, img_path = dataset[i]
            img_name = os.path.basename(img_path)
            
            # 添加batch维度
            input_tensor = tensor_img.unsqueeze(0).to(config.device)
            
            # 前向传播
            with torch.no_grad():
                output = model(input_tensor)
                pred_class = torch.argmax(output, dim=1).item()
                confidence = torch.softmax(output, dim=1)[0, class_idx].item()
            
            # 生成Grad-CAM热力图
            grayscale_cam = cam(input_tensor=input_tensor, target_category=class_idx)
            grayscale_cam = grayscale_cam[0, :]
            
            # 反标准化图像用于显示
            img_display = config.inv_normalize(tensor_img).permute(1, 2, 0).cpu().numpy()
            img_display = np.clip(img_display, 0, 1)
            
            # 生成叠加图
            visualization = show_cam_on_image(img_display, grayscale_cam, use_rgb=True)
            
            # 保存图像
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            # 原始图像
            axes[0].imshow(img_display)
            axes[0].set_title(f'Original - {class_name_ch}\n{img_name[:20]}')
            axes[0].axis('off')
            
            # 热力图
            axes[1].imshow(grayscale_cam, cmap='jet')
            axes[1].set_title(f'Grad-CAM Heatmap\nConfidence: {confidence:.3f}')
            axes[1].axis('off')
            
            # 叠加图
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
            
            print(f"  Generated {i+1}/{config.num_samples_per_class}: {img_name[:30]}...")
            
        except Exception as e:
            print(f"  Error on sample {i}: {e}")
            continue
    
    return results

# ==================== 主函数 ====================
def main():
    print("="*60)
    print("Step 1: Generating Grad-CAM Heatmaps")
    print("="*60)
    
    # 打印路径信息
    print(f"\n[Debug] Current directory: {os.getcwd()}")
    print(f"[Debug] Model path: {config.model_path}")
    print(f"[Debug] Data path: {config.data_dir}")
    
    # 加载模型
    print("\n[1/4] Loading model...")
    model = load_model()
    if model is None:
        print("\n❌ Failed to load model. Exiting.")
        print("\nPossible solutions:")
        print("1. Check if model file exists: ls -la ../*.pth")
        print("2. Train a model first using train_quick.py")
        return
    
    print(f"   Model loaded on {config.device}")
    
    # 检查数据路径
    print("\n[2/4] Checking data directory...")
    if not os.path.exists(config.data_dir):
        print(f"   ❌ Data directory not found: {config.data_dir}")
        print("   Please update config.data_dir to correct path")
        return
    print(f"   ✓ Data directory found")
    
    # 为每个类别生成热力图
    all_results = {}
    
    for idx, (class_name, class_name_ch) in enumerate(zip(config.class_names, config.class_names_ch)):
        print(f"\n[3/4] Processing {class_name_ch}...")
        
        # 创建数据集
        dataset = PneumoniaDataset(config.data_dir, class_name, config.transform)
        if len(dataset) == 0:
            print(f"   ⚠️ No images found for {class_name}, skipping...")
            continue
        
        # 生成热力图
        results = generate_heatmaps(model, dataset, idx, class_name, class_name_ch)
        all_results[class_name] = results
    
    # 打印统计
    print("\n[4/4] Summary:")
    for class_name, results in all_results.items():
        if results:
            correct = sum([r['pred_correct'] for r in results])
            print(f"  {class_name}: {correct}/{len(results)} correct predictions")
        else:
            print(f"  {class_name}: No results generated")
    
    print(f"\n✅ Heatmaps saved to: {config.output_dir}")

if __name__ == "__main__":
    main()