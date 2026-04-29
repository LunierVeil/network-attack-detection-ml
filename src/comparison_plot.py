import matplotlib.pyplot as plt
import numpy as np

# Данные из таблицы
models = ["xgboost", "lightgbm", "catboost", "random_forest"]
accuracy = [0.850018, 0.849385, 0.846667, 0.820488]
macro_f1 = [0.879382, 0.873854, 0.796356, 0.656897]
roc_auc_ovr = [0.993338, 0.993269, 0.993238, 0.991741]
training_time = [54000, 1200, 10800, 600]
inference_time = [63.981775, 771.007435, 3.754474, 15.313316]

# Настройка фигуры с несколькими подграфиками
fig, axs = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Model Comparison', fontsize=16)

# Подграфик 1: Accuracy
axs[0, 0].bar(models, accuracy, color='skyblue')
axs[0, 0].set_title('Accuracy')
axs[0, 0].set_ylim(0.8, 0.9)
for i, v in enumerate(accuracy):
    axs[0, 0].text(i, v + 0.005, f'{v:.3f}', ha='center')

# Подграфик 2: Macro F1
axs[0, 1].bar(models, macro_f1, color='lightgreen')
axs[0, 1].set_title('Macro F1')
axs[0, 1].set_ylim(0.6, 0.9)
for i, v in enumerate(macro_f1):
    axs[0, 1].text(i, v + 0.005, f'{v:.3f}', ha='center')

# Подграфик 3: ROC AUC (OVR)
axs[1, 0].bar(models, roc_auc_ovr, color='salmon')
axs[1, 0].set_title('ROC AUC (OVR)')
axs[1, 0].set_ylim(0.99, 0.995)
for i, v in enumerate(roc_auc_ovr):
    axs[1, 0].text(i, v + 0.0005, f'{v:.3f}', ha='center')

# Подграфик 4: Training and Inference Time
bar_width = 0.35
x = np.arange(len(models))
axs[1, 1].bar(x - bar_width/2, training_time, bar_width, label='Training Time (s)', color='lightcoral')
axs[1, 1].bar(x + bar_width/2, inference_time, bar_width, label='Inference Time (s)', color='lightblue')
axs[1, 1].set_title('Training vs Inference Time')
axs[1, 1].set_xticks(x)
axs[1, 1].set_xticklabels(models)
axs[1, 1].legend()
axs[1, 1].set_yscale('log') # Логарифмическая шкала для удобства отображения больших значений

for i, (t, inf) in enumerate(zip(training_time, inference_time)):
    axs[1, 1].text(i - bar_width/2, t, f'{t:.0f}', ha='center', va='bottom')
    axs[1, 1].text(i + bar_width/2, inf, f'{inf:.1f}', ha='center', va='bottom')

# Настройка макета
plt.tight_layout()
plt.savefig('comparison_plot.png', dpi=300)
plt.show()