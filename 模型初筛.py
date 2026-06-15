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
    X = df[[
        'MagpieData mode NsUnfilled', 'MagpieData avg_dev NUnfilled',
        'MagpieData mode GSvolume_pa', 'MagpieData minimum GSmagmom',
        'MagpieData range GSmagmom', 'MagpieData avg_dev GSmagmom',
        'MagpieData mode GSmagmom', 'MagpieData minimum SpaceGroupNumber',
        'MagpieData maximum SpaceGroupNumber', 'MagpieData range SpaceGroupNumber',
        'MagpieData mean SpaceGroupNumber', 'MagpieData avg_dev SpaceGroupNumber',
        'APE mean', 'Total weight', 'Lambda entropy', 'Electronegativity delta',
        'Mixing enthalpy', 'Mean cohesive energy', 'Interant d electrons',
        'Shear modulus mean', 'Shear modulus delta', 'Shear modulus local mismatch', 'way',
        '煅烧温度（摄氏度）', '煅烧时间（h)', 'm2', '体积空速（/h)', 'nm', 'V',
        'SO2含量（ppm）', 'O2', 'Nox含量（ppm）', 'H2O含量（vol%)', '测试温度（摄氏度）', '持续时间（h)' ]]
    #"m", "nm", "c", "h", "/h", "ppm", "ppm.1", "H2Ovol%", "T"
    # X = df.drop(columns=['rate', 'm2', 'nm', 'V']) # 去掉目标变量列
    # X = df[['Mn','La','Sb', 'Fe', 'Ce', 'Nb', 'Co', 'W', 'Sn', 'Mo', 'Mg', 'Cr', 'Cu',
    # 'm', 'nm', 'h', '/h', 'ppm', 'ppm.1', 'T', 'way']]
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

    #模型构建并评估：使用标准化后的训练数据
    print('\n', '\033[1m随机森林模型构建'.center(120))
    RF = RandomForestRegressor(bootstrap = True, max_depth=None, max_features= 'sqrt', min_samples_leaf=1, min_samples_split=2, n_estimators=200, random_state=42)
    # Evaluate(RF, Train_X_std, Train_y)  # 使用标准化后的数据
    Evaluate_one(RF, Train_X_std, Train_y, Test_X_std, Test_y, Train_r2, Train_rmse, Test_r2, Test_rmse)
    # #
    print('\n', '\033[1mSVR模型构建'.center(120))
    SVR1 = SVR(kernel='rbf',C= 100, epsilon=0.01, gamma=  0.030000000000000006)
    # Evaluate(SVR1, Train_X_std, Train_y)  # 使用标准化后的数据
    Evaluate_one(SVR1, Train_X_std, Train_y, Test_X_std, Test_y, Train_r2, Train_rmse, Test_r2, Test_rmse)

    print('\n', '\033[1mXGBoost回归模型构建'.center(120))
    xgboost_model = xgb.XGBRegressor(n_estimators=800,
    learning_rate=0.02,
    max_depth=7,
    min_child_weight=1,
    subsample=0.75,
    colsample_bytree=0.8)
    # Evaluate(xgboost_model, Train_X_std, Train_y)  # 使用标准化后的数据
    Evaluate_one(xgboost_model, Train_X_std, Train_y, Test_X_std, Test_y, Train_r2, Train_rmse, Test_r2, Test_rmse)

    # ExtraTrees模型构建
    print('\n', '\033[1mExtra Trees模型构建'.center(120))
    ET = ExtraTreesRegressor(max_depth=21, max_features='sqrt', min_samples_leaf= 1, min_samples_split= 2, n_estimators= 56)
    # Evaluate(ET, Train_X_std, Train_y)  # 使用标准化后的数据
    Evaluate_one(ET, Train_X_std, Train_y, Test_X_std, Test_y, Train_r2, Train_rmse, Test_r2, Test_rmse)

    print('\n', '\033[1mLightGBM回归模型构建'.center(120))
    lgbm = lgb.LGBMRegressor(boosting_type='gbdt', objective='regression',
                             metric='rmse', random_state=100, verbosity=-1)
    # Evaluate(lgbm, Train_X_std, Train_y)  # 使用标准化后的数据
    Evaluate_one(lgbm, Train_X_std, Train_y, Test_X_std, Test_y, Train_r2, Train_rmse, Test_r2, Test_rmse)
    # # joblib.dump(ET, "extratree_model1.pkl")

if __name__ == "__main__":
    main()
