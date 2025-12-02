#高斯核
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
    
#粗搜γ、C
C_raw=[i for i in range(-5,16,1)]
gamma_raw=[i for i in range(-15,4,1)]
best_score=0
# 存储所有结果的矩阵
accuracy_matrix = np.zeros((len(gamma_raw), len(C_raw)))
best_score = 0
best_scores = []  # 存储每次迭代的最佳分数

for idx_i,i in enumerate(C_raw):
    for idx_j,j in enumerate(gamma_raw):
        print(f"i={i}, j={j}")
        model=SVC(kernel="rbf",C=2**i,gamma=2**j)
        #五折交叉验证
        scores=cross_val_score(model,X_train,y_train,cv=5,scoring="accuracy")
        mean_score = scores.mean()
        accuracy_matrix[idx_j, idx_i] = mean_score  # 注意索引顺序
        if mean_score>best_score:
            best_score=mean_score
            C_besti=i; gamma_bestj=j
            C_best_raw=2**i; gamma_best_raw=2**j
            print(f"update: C=2^{i}={C_best_raw:.4f}, gamma=2^{j}={gamma_best_raw:.4f}, score={best_score}")
print(f"Raw:   C=2^{C_besti}={C_best_raw:.4f}, gamma=2^{gamma_bestj}={gamma_best_raw:.4f}")

#绘制等高线图
def plot_contour_map(C_raw, gamma_raw, accuracy_matrix, best_C, best_gamma, best_score):
    """绘制参数搜索的等高线图"""
    
    # 创建网格
    C_grid, gamma_grid = np.meshgrid(C_raw, gamma_raw)
    
    # 创建图形
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # 子图1：等高线图
    contour = ax1.contourf(C_grid, gamma_grid, accuracy_matrix, levels=20, cmap='viridis')
    ax1.contour(C_grid, gamma_grid, accuracy_matrix, levels=10, colors='black', alpha=0.3, linewidths=0.5)
    
    # 标记最佳点
    ax1.scatter(best_C, best_gamma, color='red', s=100, marker='*', 
               label=f'最佳点: C=2^{best_C}, γ=2^{best_gamma}\n准确率: {best_score:.4f}')
    
    ax1.set_xlabel('C的指数 (C=2^x)')
    ax1.set_ylabel('γ的指数 (γ=2^y)')
    ax1.set_title('细搜准确率等高线图')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    plt.colorbar(contour, ax=ax1, label='准确率')
    
    # 子图2：热力图
    im = ax2.imshow(accuracy_matrix, extent=[min(C_raw), max(C_raw), min(gamma_raw), max(gamma_raw)], 
                   aspect='auto', cmap='YlOrRd', origin='lower')
    
    # 标记最佳点在热力图上
    best_idx_C = C_raw.index(best_C)
    best_idx_gamma = gamma_raw.index(best_gamma)
    ax2.scatter(best_C, best_gamma, color='blue', s=100, marker='s', 
               label=f'最佳参数组合')
    
    ax2.set_xlabel('C的指数 (C=2^x)')
    ax2.set_ylabel('γ的指数 (γ=2^y)')
    ax2.set_title('细搜准确率热力图')
    ax2.legend()
    plt.colorbar(im, ax=ax2, label='准确率')
    
    # 设置热力图的刻度
    ax2.set_xticks(np.arange(min(C_raw), max(C_raw)+1, 2))
    ax2.set_yticks(np.arange(min(gamma_raw), max(gamma_raw)+1, 2))
    
    plt.tight_layout()
    plt.show()
    
    return fig

# 绘制等高线图
# 设置中文字体
# plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 用来正常显示中文标签
# plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
# fig = plot_contour_map(C_raw, gamma_raw, accuracy_matrix, C_besti, gamma_bestj, best_score)

#细搜γ、C
C_besti=11; gamma_bestj=-5
C_fine=[i for i in np.arange(C_besti-1,C_besti+1.1,0.1)]
gamma_fine=[i for i in np.arange(gamma_bestj-1,gamma_bestj+1.1,0.1)]
# 存储所有结果的矩阵
accuracy_matrix = np.zeros((len(gamma_fine), len(C_fine)))
best_score = 0
best_scores = []  # 存储每次迭代的最佳分数

for idx_i,i in enumerate(C_fine):
    for idx_j,j in enumerate(gamma_fine):
        print(f"i={i}, j={j}")
        model=SVC(kernel="rbf",C=2**i,gamma=2**j)
        #五折交叉验证
        scores=cross_val_score(model,X_train,y_train,cv=5,scoring="accuracy")
        mean_score = scores.mean()
        accuracy_matrix[idx_j, idx_i] = mean_score  # 注意索引顺序
        if mean_score>best_score:
            best_score=mean_score
            C_bestii=i; gamma_bestjj=j
            C_best=2**i; gamma_best=2**j
            print(f"update: C=2^{i}={C_best:.4f}, gamma=2^{j}={gamma_best:.4f}, score={best_score}")

# 绘制等高线图
# 设置中文字体
# plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 用来正常显示中文标签
# plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
# fig = plot_contour_map(C_fine, gamma_fine, accuracy_matrix, C_bestii, gamma_bestjj, best_score)           

#训出最后模型
# C_best=2**11.8
# gamma_best=2**(-4.9)
print(f"Raw:   C=2^{C_besti}={C_best_raw:.4f}, gamma=2^{gamma_bestj}={gamma_best_raw:.4f}")
print(f"Final: C=2^{C_bestii}={C_best:.4f}, gamma=2^{gamma_bestjj}={gamma_best:.4f}")
model=SVC(kernel="rbf",C=C_best,gamma=gamma_best,probability=True)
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
plt.xlabel('假正率 (FPR)', fontsize=12)
plt.ylabel('真正率 (TPR)', fontsize=12)
plt.title('接收者操作特征曲线 (ROC Curve)', fontsize=14)
plt.legend(loc="lower right", fontsize=12)
plt.tight_layout()
plt.show()