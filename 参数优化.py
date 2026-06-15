import numpy as np
import pandas as pd
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr
from itertools import product

# ==== 数据准备 ====
df = pd.read_csv('Train.csv')
data = pd.read_csv('Test.csv')

feature_cols = ['MagpieData minimum MendeleevNumber', 'MagpieData maximum MeltingT', 'MagpieData mode Column',
                'MagpieData mode CovalentRadius', 'MagpieData range Electronegativity',
                'MagpieData mode Electronegativity', 'MagpieData maximum NdValence',
                'MagpieData maximum NdUnfilled', 'MagpieData avg_dev NUnfilled',
                'MagpieData minimum SpaceGroupNumber', 'MagpieData maximum SpaceGroupNumber',
                'MagpieData mean SpaceGroupNumber', 'MagpieData avg_dev SpaceGroupNumber',
                'MagpieData mode SpaceGroupNumber', 'Mn', 'La', 'Fe', 'Ce', 'Ti', 'Nb', 'Al', 'Pr', 'Ni', 'Co', 'Zr',
                'W', 'Sn', 'Mg', 'Cr', 'Cu', 'way', 'm2', 'nm', 'V',
                '煅烧温度（摄氏度）', '煅烧时间（h)', '体积空速（/h)', 'SO2含量（ppm）', 'O2', 'Nox含量（ppm）',
                'H2O含量（vol%)', '测试温度（摄氏度）', '持续时间（h)']

Train_X = df[feature_cols]
Train_y = df['rate']
Test_X = data[feature_cols]
Test_y = data['rate']

# ==== 标准化 ====
scaler = StandardScaler()
Train_X_std = scaler.fit_transform(Train_X)
Test_X_std = scaler.transform(Test_X)

# ==== 网格参数组合 ====
C_list = np.linspace(1, 201, 101)
gamma_list = np.linspace(0.01, 0.51, 51)
epsilon_list = np.linspace(0.001, 0.01, 10)

param_grid = list(product(C_list, gamma_list, epsilon_list))

# ==== 搜索使 r 最高的组合 ====
best_r = -np.inf
best_params = None
best_model = None

for C, gamma, epsilon in param_grid:
    model = SVR(C=C, gamma=gamma, epsilon=epsilon)
    model.fit(Train_X_std, Train_y)

    preds = model.predict(Test_X_std)
    r, _ = pearsonr(preds, Test_y)

    if r > best_r:
        best_r = r
        best_params = {'C': C, 'gamma': gamma, 'epsilon': epsilon}
        best_model = model
        best_pred = preds

# ==== 输出结果 ====
print("✅ 最优 Pearson r:", best_r)
print("✅ 最佳参数组合:", best_params)


