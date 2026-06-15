import pandas as pd
import matplotlib.pyplot as plt
from gmpy2 import random_state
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

import joblib

# 输出显示不限制长度
np.set_printoptions(threshold=np.inf)
pd.set_option('display.width', 1000)
pd.set_option('display.max_rows', None)

def main():
    # 读取数据文件
    file_path = '删除空缺（未归一化）.csv'  # 请替换为你的文件路径
    df = pd.read_csv(file_path, sep=',')
    # X = df.drop(columns=['rate', 'formula'])  # 去掉目标变量列
    X = df.drop(columns=['rate', 'm2', 'V','nm'])  # 去掉目标变量列
    # X = df[['Mn','La','Sb', 'Fe', 'Ce', 'Nb', 'Co', 'W', 'Sn', 'Mo', 'Mg', 'Cr', 'Cu',
    # 'm', 'nm', 'h', '/h', 'ppm', 'ppm.1', 'T', 'way']]
    y = df['m2']  # 目标变量
    #'MagpieData mode NpValence', 'MagpieData range NValence', 'MagpieData maximum NpUnfilled', 'MagpieData minimum NdUnfilled', 'MagpieData minimum GSvolume_pa', 'MagpieData range GSmagmom', 'MagpieData mode GSmagmom', 'MagpieData maximum SpaceGroupNumber', 'MagpieData range SpaceGroupNumber', 'Electronegativity local mismatch', 'Interant electrons', 'way', 'm2', 'V', '煅烧温度（摄氏度）', '煅烧时间（h)', '体积空速（/h)', 'SO2含量（ppm）', 'O2', 'Nox含量（ppm）', 'H2O含量（vol%)', '测试温度（摄氏度）', '持续时间（h)'
    Train_r2 = []
    Train_rmse = []
    Test_r2 = []
    Test_rmse = []
    # 数据划分：80%训练集，20%测试集
    Train_X, Test_X, Train_y, Test_y = train_test_split(X, y, test_size=0.2)#10
    Train_X.reset_index(drop=True, inplace=True)
    Test_X.reset_index(drop=True, inplace=True)
    Train_y.reset_index(drop=True, inplace=True)
    Test_y.reset_index(drop=True, inplace=True)
    plt.hist(Train_y)
    plt.hist(Test_y)
    plt.show()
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



    print('\n', '\033[1mXGBoost回归模型构建'.center(120))
    xgboost_model = xgb.XGBRegressor(n_estimators=500,
                                     learning_rate=0.02,
                                     max_depth=7,
                                     min_child_weight=1,
                                     subsample=0.75,
                                     colsample_bytree=0.8,
                                     random_state=100)
    xgboost_model.fit(Train_X_std, Train_y)
    # Evaluate(xgboost_model, Train_X_std, Train_y)  # 使用标准化后的数据
    Evaluate_one(xgboost_model, Train_X_std, Train_y, Test_X_std, Test_y, Train_r2, Train_rmse, Test_r2, Test_rmse)
    # 预测训练集和测试集
    # 预测训练集和测试集
    # 预测训练集和测试集
    train_predictions = xgboost_model.predict(Train_X_std)
    test_predictions = xgboost_model.predict(Test_X_std)

    # 创建散点图
    plt.figure(figsize=(8, 8))
    plt.scatter(Train_y, train_predictions, color='#1A6EDF', alpha=1, label="Train ")
    plt.scatter(Test_y, test_predictions, color='#C7362D', alpha=1, label="Test ")

    # 计算实际数据的最大最小值，用来确定参考线的范围
    min_val = min(np.min(Train_y), np.min(Test_y))
    max_val = max(np.max(Train_y), np.max(Test_y))

    # 创建参考线，确保覆盖数据的范围
    x_ref = np.linspace(min_val, max_val, 100)  # 生成范围覆盖实际数据
    plt.plot(x_ref, x_ref, linestyle="--", color="black")

    # 设置图例、标题和轴标签
    plt.xlabel("Actual Value")
    plt.ylabel("Predicted Value")
    plt.title("m2 Actual vs Predicted ")
    plt.legend(loc=(0.02, 0.90))
    # 添加训练集和测试集的 R² 和 RMSE
    train_r2 = r2_score(Train_y, train_predictions)
    train_rmse = mean_squared_error(Train_y, train_predictions, squared=False)
    test_r2 = r2_score(Test_y, test_predictions)
    test_rmse = mean_squared_error(Test_y, test_predictions, squared=False)

    metrics_text = (
        f"Train R² = {train_r2:.3f}\n"
        f"Train RMSE = {train_rmse:.3f}\n"
        f"Test R² = {test_r2:.3f}\n"
        f"Test RMSE = {test_rmse:.3f}"
    )
    plt.text(0.02, 0.85, metrics_text, transform=plt.gca().transAxes,
             fontsize=12, verticalalignment='top')

    # 移除网格线
    plt.grid(False)

    # 强制横纵坐标从0开始
    plt.xlim(0, max(max_val, 0)+5)  # 横坐标从0到最大值，确保为非负
    plt.ylim(0, max(max_val, 0)+5)  # 纵坐标从0到最大值，确保为非负



    # 显示图表
    plt.show()
    # joblib.dump(xgboost_model, "xgboost_model(m2).pkl")
    # X_std_all = std.transform(X)  # 使用训练集的均值和标准差进行归一化
    # m2_pred = xgboost_model.predict(X_std_all)  # 进行预测
    # # **将预测值加入原始数据**
    # df['m2_pred'] = m2_pred  # 添加预测值列
    # # **保存结果**
    # df.to_csv('m2预测结果.csv', index=False, encoding='utf-8-sig')
    train_result_df = pd.DataFrame({
        'Actual_Train': Train_y,
        'Predicted_Train': train_predictions,
        'Error_Train': Train_y - train_predictions
    })

    test_result_df = pd.DataFrame({
        'Actual_Test': Test_y,
        'Predicted_Test': test_predictions,
        'Error_Test': Test_y - test_predictions
    })

    print('\n训练集实际值与预测值对照表：')
    print(train_result_df)

    print('\n测试集实际值与预测值对照表：')
    print(test_result_df)

    # train_result_df.to_csv('M2训练集实际值与预测值.csv', index=False, encoding='utf-8-sig')
    # test_result_df.to_csv('M2测试集实际值与预测值.csv', index=False, encoding='utf-8-sig')


if __name__ == "__main__":
    main()