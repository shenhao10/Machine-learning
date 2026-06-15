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
    # 读取完整数据文件，并按 SVR.py 的方式随机划分训练集/测试集
    file_path = '文件.csv'
    df = pd.read_csv(file_path, sep=',')

    features = ['MagpieData maximum MeltingT',
     'MagpieData range MeltingT',
     'MagpieData minimum Column',
     'MagpieData mean NpValence',
     'MagpieData maximum NfValence',
     'MagpieData mode NsUnfilled',
     'MagpieData avg_dev NdUnfilled',
     'MagpieData range NUnfilled',
     'MagpieData mode GSmagmom',
     'MagpieData maximum SpaceGroupNumber',
     'MagpieData mean SpaceGroupNumber',
     'MagpieData avg_dev SpaceGroupNumber',
     'Mn',
     'La',
     'Fe',
     'Ce',
     'Ti',
     'Nb',
     'Al',
     'Pr',
     'Ni',
     'Co',
     'Zr',
     'W',
     'Sn',
     'Mg',
     'Cr',
     'Cu',
     'way',
     'm2',
     'nm',
     'V',
     '煅烧温度（摄氏度）',
     '煅烧时间（h)',
     '体积空速（/h)',
     'SO2含量（ppm）',
     'O2',
     'Nox含量（ppm）',
     'H2O含量（vol%)',
     '测试温度（摄氏度）',
     '持续时间（h)']
    X = df[features]
    y = df['rate']

    Train_r2 = []
    Train_rmse = []
    Test_r2 = []
    Test_rmse = []

    # 数据划分：80%训练集，20%测试集（与 SVR.py 保持一致，不固定 random_state）
    Train_X, Test_X, Train_y, Test_y = train_test_split(X, y, test_size=0.2)
    Train_X.reset_index(drop=True, inplace=True)
    Test_X.reset_index(drop=True, inplace=True)
    Train_y.reset_index(drop=True, inplace=True)
    Test_y.reset_index(drop=True, inplace=True)

    print('Original set  ---> ', X.shape, y.shape,
          '\nTraining set  ---> ', Train_X.shape, Train_y.shape,
          '\nTesting set   ---> ', Test_X.shape, '', Test_y.shape)

    std = StandardScaler()

    # 对训练集进行标准化
    print('\033[1mStandardardization on Training set'.center(120))
    Train_X_std = std.fit_transform(Train_X)
    Train_X_std = pd.DataFrame(Train_X_std, columns=X.columns)

    # 对测试集进行标准化（使用训练集的均值和标准差）
    print('\n', '\033[1mStandardardization on Testing set'.center(120))
    Test_X_std = std.transform(Test_X)
    Test_X_std = pd.DataFrame(Test_X_std, columns=X.columns)

    print('\n', '\033[1mXGBoost回归模型构建'.center(120))
    xgboost_model = xgb.XGBRegressor(n_estimators=650,
                                     learning_rate=0.02,
                                     max_depth=3,
                                     min_child_weight=1,
                                     subsample=0.75,
                                     colsample_bytree=0.8,
                                     random_state=100)
    xgboost_model.fit(Train_X_std, Train_y)
    # Evaluate(xgboost_model, Train_X_std, Train_y)  # 使用标准化后的数据
    Evaluate_one(xgboost_model, Train_X_std, Train_y, Test_X_std, Test_y, Train_r2, Train_rmse, Test_r2, Test_rmse)


if __name__ == "__main__":
    main()
