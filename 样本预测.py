import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import copy
import numpy as np
from sklearn.svm import SVR
from sklearn.linear_model import Ridge
from sklearn.linear_model import Lasso
from sklearn.linear_model import LinearRegression
import lightgbm as lgb
from sklearn.svm import SVR
import keras
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor,  ExtraTreesRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import cross_val_score as CVS
from sklearn.model_selection import cross_val_predict as CVP
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import LeaveOneOut
from mycode.util import  Evaluate, Evaluate_one
import xgboost as xgb
import joblib
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from keras.optimizers import Adam
from keras.metrics import MeanSquaredError, MeanAbsoluteError


# 输出显示不限制长度
np.set_printoptions(threshold=np.inf)
pd.set_option('display.width', 1000)
pd.set_option('display.max_rows', None)

def main():
    # 读取数据文件
    file_path = '文件.csv'  # 请替换为你的文件路径
    df = pd.read_csv(file_path,sep=',')
    # X = df.drop(columns=['rate', 'formula'])  # 去掉目标变量列 'MagpieData mode NsUnfilled','MagpieData range Electronegativity',
    X = df[['MagpieData minimum MendeleevNumber', 'MagpieData maximum MeltingT', 'MagpieData mode Column',
                   'MagpieData mode CovalentRadius', 'MagpieData range Electronegativity', 'MagpieData mode Electronegativity',
                   'MagpieData maximum NdValence', 'MagpieData maximum NdUnfilled', 'MagpieData avg_dev NUnfilled',
                   'MagpieData minimum SpaceGroupNumber', 'MagpieData maximum SpaceGroupNumber', 'MagpieData mean SpaceGroupNumber',
                   'MagpieData avg_dev SpaceGroupNumber', 'MagpieData mode SpaceGroupNumber', 'Mn', 'La', 'Fe', 'Ce',
                   'Ti', 'Nb', 'Al', 'Pr', 'Ni', 'Co', 'Zr', 'W', 'Sn', 'Mg', 'Cr', 'Cu', 'way', 'm2', 'nm', 'V',
                   '煅烧温度（摄氏度）', '煅烧时间（h)', '体积空速（/h)', 'SO2含量（ppm）', 'O2', 'Nox含量（ppm）', 'H2O含量（vol%)',
                   '测试温度（摄氏度）', '持续时间（h)']]
    y = df['rate']  # 目标变量

    Train_r2 = []
    Train_rmse = []
    Test_r2 = []
    Test_rmse = []
    # 数据划分：80%训练集，20%测试集
    Train_X, Test_X, Train_y, Test_y = train_test_split(X, y, test_size=0.2)
    Train_X.reset_index(drop=True, inplace=True)
    Test_X.reset_index(drop=True, inplace=True)
    Train_y.reset_index(drop=True, inplace=True)
    Test_y.reset_index(drop=True, inplace=True)

    print('Original set  ---> ', X.shape, y.shape, '\nTraining set  ---> ', Train_X.shape, Train_y.shape,
    '\nTesting set   ---> ', Test_X.shape, '', Test_y.shape)

    std = StandardScaler()

    # 对训练集进行标准化
    print('\033[1mStandardardization on Training set'.center(120))
    Train_X_std = std.fit_transform(Train_X)  # 使用 fit_transform 来学习训练集的均值和标准差
    Train_X_std = pd.DataFrame(Train_X_std, columns=X.columns)

    # 对测试集进行标准化（使用训练集的均值和标准差）
    print('\n', '\033[1mStandardardization on Testing set'.center(120))
    Test_X_std = std.transform(Test_X)  # 使用训练集的均值和标准差进行标准化
    Test_X_std = pd.DataFrame(Test_X_std, columns=X.columns)

    print('\n', '\033[1mSVR模型构建'.center(120))
    SVR1 = SVR(kernel='rbf', C=185, gamma=0.05, epsilon=0.001)#C=0.5, epsilon=0.01, gamma=0.030000000000000006 'C': 1.2222222222222223, 'epsilon': 0.01, 'gamma': 0.01

    Evaluate(SVR1, Train_X_std, Train_y)  # 使用标准化后的数据
    Evaluate_one(SVR1, Train_X_std, Train_y, Test_X_std, Test_y, Train_r2, Train_rmse, Test_r2, Test_rmse)

    # ==================== 预测新文件 ====================
    # 将这里改成你需要预测的新数据文件路径
    # 新文件中必须包含和 X.columns 完全一致的特征列；可以不包含 rate 列
    new_file_path = '新文件.csv'

    if os.path.exists(new_file_path):
        new_df = pd.read_csv(new_file_path, sep=',')

        # 检查新文件是否缺少训练时使用的特征列
        missing_cols = [col for col in X.columns if col not in new_df.columns]
        if missing_cols:
            raise ValueError(f'新文件缺少以下特征列：{missing_cols}')

        # 按训练时完全相同的特征顺序取新数据
        New_X = new_df[X.columns]

        # 使用训练集拟合好的标准化器进行转换，不能重新 fit
        New_X_std = std.transform(New_X)
        New_X_std = pd.DataFrame(New_X_std, columns=X.columns)

        # 为了保证预测前模型已经拟合，这里用全部训练集重新拟合一次最终模型
        SVR1.fit(Train_X_std, Train_y)

        # 预测并保存结果
        new_df['SVR预测rate'] = SVR1.predict(New_X_std)
        new_df.to_csv(output_file_path, index=False, encoding='utf-8-sig')

        print('\n新文件预测完成，结果已保存至：', output_file_path)
        print(new_df[['SVR预测rate']].head())
    else:
        print('\n未找到新文件：', new_file_path)
        print('如需预测新数据，请将 new_file_path 改为实际 CSV 文件路径。')

if __name__ == "__main__":
    main()
