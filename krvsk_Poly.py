#多项式核
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split,cross_val_score
from sklearn.metrics import confusion_matrix, roc_curve, auc

data=pd.read_csv("krkopt.data",header=None)
data.dropna(inplace=True)
#样本数值化
for i in [0,2,4]:
    data.loc[data[i]=='a',i]=1
    data.loc[data[i]=='b',i]=2
    data.loc[data[i]=='c',i]=3
    data.loc[data[i]=='d',i]=4
    data.loc[data[i]=='e',i]=5
    data.loc[data[i]=='f',i]=6
    data.loc[data[i]=='g',i]=7
    data.loc[data[i]=='h',i]=8
#标签数值化
data.loc[data[6]!="draw",6]=-1
data.loc[data[6]=="draw",6]=1

for i in [0, 2, 4, 6]:
    data[i] = pd.to_numeric(data[i], errors='coerce')

X_train, X_test, y_train, y_test = train_test_split(data.iloc[:,:6], data[6], train_size=5000)

# 用训练集的均值和标准差归一化（避免数据泄露）
for i in range(6):
    # 计算训练集的均值和标准差
    train_mean = X_train[i].mean()
    train_std = X_train[i].std()
    # 用训练集的统计量归一化训练集、测试集
    X_train[i] = (X_train[i] - train_mean) / train_std 
    X_test[i] = (X_test[i] - train_mean) / train_std
    
#搜索degree、C
degrees=[i for i in range(2,11,2)]
Cs_power=[i for i in range(-5,11,1)]
best_score=0
# 存储所有参数组合的准确率
accuracy_matrix = np.zeros((len(degrees), len(Cs_power)))

for idx_i, degree in enumerate(degrees):
    for idx_j, C_power in enumerate(Cs_power):
        C_value = 2 ** C_power
        print(f"degree={degree}, C=2^{C_power}={C_value:.6f}")
        
        model = SVC(kernel="poly", degree=degree, C=C_value, random_state=42)
        scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
        current_score = scores.mean()
        accuracy_matrix[idx_i, idx_j] = current_score
        
        if current_score > best_score:
            best_score = current_score
            degree_best = degree
            C_best_power = C_power
            C_best_value = C_value
            print(f"update: degree={degree}, C=2^{C_power}={C_value:.6f}, accuracy={best_score:.4f}")

print(f"\n最佳参数: degree={degree_best}, C=2^{C_best_power}={C_best_value:.6f}")
print(f"最佳交叉验证准确率: {best_score:.4f}")

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
# 创建图形
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# 方法1：使用pcolormesh创建正确的热力图
C_values_log = Cs_power  # 使用log2尺度

# 创建网格（注意坐标的偏移）
X_plot = np.arange(len(C_values_log) + 1) - 0.5
Y_plot = np.arange(len(degrees) + 1) - 0.5

# 热力图
im = ax1.pcolormesh(X_plot, Y_plot, accuracy_matrix, cmap='viridis', shading='flat')
ax1.set_xlabel('C (2^power)')
ax1.set_ylabel('Degree')
ax1.set_title('SVM参数搜索热力图\n(多项式核)')

# 设置正确的刻度标签
ax1.set_xticks(np.arange(len(C_values_log)))
ax1.set_xticklabels([f'2^{p}' for p in Cs_power], rotation=45)
ax1.set_yticks(np.arange(len(degrees)))
ax1.set_yticklabels(degrees)

# 添加颜色条
cbar = plt.colorbar(im, ax=ax1)
cbar.set_label('交叉验证准确率')

# 在热力图上标注数值（只在准确率较高时显示，避免过于拥挤）
for i in range(len(degrees)):
    for j in range(len(Cs_power)):
        if accuracy_matrix[i, j] > best_score - 0.1:  # 只显示接近最佳准确率的值
            text = ax1.text(j, i, f'{accuracy_matrix[i, j]:.3f}',
                           ha="center", va="center", 
                           color="white" if accuracy_matrix[i, j] < best_score - 0.05 else "black",
                           fontsize=8, fontweight='bold')

# 标记最佳参数点
best_degree_idx = degrees.index(degree_best)
best_C_idx = Cs_power.index(C_best_power)
ax1.plot(best_C_idx, best_degree_idx, 'ro', markersize=12, markeredgecolor='white', 
         label=f'最佳参数\n(degree={degree_best}, C=2^{C_best_power})')
ax1.legend()

# 等高线图
X_contour, Y_contour = np.meshgrid(C_values_log, degrees)
contour = ax2.contourf(X_contour, Y_contour, accuracy_matrix, levels=20, cmap='viridis', alpha=0.8)
ax2.contour(X_contour, Y_contour, accuracy_matrix, levels=10, colors='black', linewidths=0.5)

# 标记最佳参数点
ax2.plot(C_best_power, degree_best, 'ro', markersize=12, markeredgecolor='white', 
         label=f'最佳参数 (degree={degree_best}, C=2^{C_best_power})')

ax2.set_xlabel('C (2^power)')
ax2.set_ylabel('Degree')
ax2.set_title('SVM参数搜索等高线图\n(多项式核)')
ax2.legend()

# 设置x轴刻度
ax2.set_xticks(C_values_log[::2])
ax2.set_xticklabels([f'2^{p}' for p in Cs_power[::2]])

# 添加颜色条
cbar2 = plt.colorbar(contour, ax=ax2)
cbar2.set_label('交叉验证准确率')

plt.tight_layout()
plt.show()

#细搜C
C_fine=[i for i in np.arange(C_best_power-1,C_best_power+1.1,0.05)]
for j in C_fine:
    print(f"j={j}")
    model=SVC(kernel="poly",degree=degree_best,C=2**j)
    scores=cross_val_score(model,X_train,y_train,cv=5,scoring="accuracy")
    if scores.mean()>best_score:
        best_score=scores.mean()
        C_best=2**j
        print(f"update: degree={degree_best}, C=2^{j}={C_best:.4f}")

print(f"Final: degree={degree_best}, C={C_best}")
model=SVC(kernel="poly",degree=degree_best,C=C_best,probability=True)
model.fit(X_train,y_train)
#计算准确率
y_pred = model.predict(X_test)
print(model.score(X_test,y_test))

# 计算支持向量占比
n_support_vectors = len(model.support_vectors_)
n_total_samples = len(X_train)
support_ratio = n_support_vectors / n_total_samples

print(f"支持向量数量: {n_support_vectors}")
print(f"总训练样本数: {n_total_samples}")
print(f"支持向量占比: {support_ratio:.2%}")

#混淆矩阵
cm = confusion_matrix(y_test, y_pred)
print("混淆矩阵:")
print(cm)

#ROC曲线
# 设置样式
sns.set_style("whitegrid")

# 计算ROC
y_score = model.predict_proba(X_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_score)
roc_auc = auc(fpr, tpr)

# 绘制
# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

plt.figure(figsize=(10, 8))
plt.plot(fpr, tpr, color='#e74c3c', lw=3, alpha=0.8, 
         label=f'ROC曲线 (AUC = {roc_auc:.4f})')
plt.fill_between(fpr, tpr, alpha=0.2, color='#e74c3c')
plt.plot([0, 1], [0, 1], color='#3498db', lw=2, linestyle='--', 
         label='随机分类器 (AUC = 0.5)')

plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('假正率 (False Positive Rate)', fontsize=12)
plt.ylabel('真正率 (True Positive Rate)', fontsize=12)
plt.title('接收者操作特征曲线 (ROC Curve)', fontsize=14)
plt.legend(loc="lower right", fontsize=12)
plt.tight_layout()
plt.show()