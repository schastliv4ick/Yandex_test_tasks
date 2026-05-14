import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Загрузка данных
train = pd.read_csv('train_with_target.csv')
test = pd.read_csv('test_without_target.csv')

# График для обучающих данных (с метками)
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
for target in [1, 2]:
    subset = train[train['target'] == target]
    plt.scatter(subset['feature_1'], subset['feature_2'], 
                label=f'Class {target}', alpha=0.6, s=20)
plt.xlabel('feature_1')
plt.ylabel('feature_2')
plt.title('Train data (labeled)')
plt.legend()
plt.grid(True, alpha=0.3)

# График для тестовых данных (без меток)
plt.subplot(1, 2, 2)
plt.scatter(test['feature_1'], test['feature_2'], 
            c='gray', alpha=0.6, s=20)
plt.xlabel('feature_1')
plt.ylabel('feature_2')
plt.title('Test data (unlabeled)')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('data_distribution.png', dpi=150)
plt.show()

# Гистограммы для каждого признака
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

# feature_1
axes[0,0].hist(train['feature_1'], bins=30, alpha=0.5, label='Train', color='blue')
axes[0,0].hist(test['feature_1'], bins=30, alpha=0.5, label='Test', color='orange')
axes[0,0].set_title('feature_1 distribution')
axes[0,0].legend()

# feature_2
axes[0,1].hist(train['feature_2'], bins=30, alpha=0.5, label='Train', color='blue')
axes[0,1].hist(test['feature_2'], bins=30, alpha=0.5, label='Test', color='orange')
axes[0,1].set_title('feature_2 distribution')
axes[0,1].legend()

# Для train: разделение по классам (feature_1)
for target in [1,2]:
    subset = train[train['target'] == target]
    axes[1,0].hist(subset['feature_1'], bins=30, alpha=0.5, label=f'Class {target}')
axes[1,0].set_title('feature_1 by class in train')
axes[1,0].legend()

# Для train: разделение по классам (feature_2)
for target in [1,2]:
    subset = train[train['target'] == target]
    axes[1,1].hist(subset['feature_2'], bins=30, alpha=0.5, label=f'Class {target}')
axes[1,1].set_title('feature_2 by class in train')
axes[1,1].legend()

plt.tight_layout()
plt.savefig('histograms.png', dpi=150)
plt.show()

print("Статистики:")
print("Train mean:", train[['feature_1','feature_2']].mean())
print("Train std:", train[['feature_1','feature_2']].std())
print("Test mean:", test[['feature_1','feature_2']].mean())
print("Test std:", test[['feature_1','feature_2']].std())