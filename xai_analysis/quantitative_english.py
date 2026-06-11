import json
import matplotlib.pyplot as plt
import numpy as np

# 读取之前计算的定量结果
with open('quantitative_results.json', 'r') as f:
    results = json.load(f)

classes = ['Bacterial', 'Normal', 'Viral']
# 顺序对应 bacterial, normal, viral
del_vals = [results['bacterial']['deletion_score'], 
            results['normal']['deletion_score'], 
            results['viral']['deletion_score']]
del_err = [results['bacterial']['deletion_std'], 
           results['normal']['deletion_std'], 
           results['viral']['deletion_std']]
ins_vals = [results['bacterial']['insertion_score'], 
            results['normal']['insertion_score'], 
            results['viral']['insertion_score']]
ins_err = [results['bacterial']['insertion_std'], 
           results['normal']['insertion_std'], 
           results['viral']['insertion_std']]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12,5))

# Deletion Score (lower is better)
bars1 = ax1.bar(classes, del_vals, yerr=del_err, capsize=5, color='#FF6B6B')
ax1.set_ylabel('Deletion Score (↓ better)', fontsize=12)
ax1.set_title('Deletion Score', fontsize=14)
ax1.set_ylim(0, 1.2)
for bar, v in zip(bars1, del_vals):
    ax1.text(bar.get_x() + bar.get_width()/2, v + 0.05, f'{v:.3f}', ha='center', fontsize=10)

# Insertion Score (higher is better)
bars2 = ax2.bar(classes, ins_vals, yerr=ins_err, capsize=5, color='#4ECDC4')
ax2.set_ylabel('Insertion Score (↑ better)', fontsize=12)
ax2.set_title('Insertion Score', fontsize=14)
ax2.set_ylim(0, 1.1)
for bar, v in zip(bars2, ins_vals):
    ax2.text(bar.get_x() + bar.get_width()/2, v + 0.05, f'{v:.3f}', ha='center', fontsize=10)

plt.tight_layout()
plt.savefig('quantitative_comparison_english.png', dpi=300)
print("✅ Saved quantitative_comparison_english.png")
