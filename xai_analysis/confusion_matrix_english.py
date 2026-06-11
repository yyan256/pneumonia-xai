import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# 混淆矩阵数据
cm = np.array([[430, 3, 73],
               [0, 267, 2],
               [65, 8, 196]])

class_names = ['Bacterial', 'Normal', 'Viral']

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names,
            annot_kws={'size': 14})
plt.xlabel('Predicted', fontsize=12)
plt.ylabel('True', fontsize=12)
plt.title('Confusion Matrix of Pneumonia Classification', fontsize=14)
plt.tight_layout()
plt.savefig('confusion_matrix_english.png', dpi=300)
print("✅ Saved confusion_matrix_english.png")
