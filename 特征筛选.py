import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import copy
from sklearn.feature_selection import VarianceThreshold
from CorrDeleteFeature import corrDeleteFeature
import numpy as np
from sklearn.svm import SVR
from matplotlib.pyplot import MultipleLocator
# 注意这里用的包是sklearn-genetic，不是genetic_selection
from genetic_selection import GeneticSelectionCV
import warnings
warnings.simplefilter('ignore', category=FutureWarning)
from sklearn.ensemble import RandomForestRegressor
from mlxtend.feature_selection import SequentialFeatureSelector as SFS
from genetic_selection import GeneticSelectionCV
from sklearn.ensemble import RandomForestRegressor,  ExtraTreesRegressor
from time import time
import xgboost as xgb
from mycode.util import  Evaluate, Evaluate_one
import lightgbm as lgb
# 输出显示不限制长度
np.set_printoptions(threshold=np.inf)
pd.set_option('display.width', 1000)
pd.set_option('display.max_rows', None)


def main():
    file_path = '文件.csv'  # 请替换为你的文件路径
    df = pd.read_csv(file_path)

    # 提取特征变量和目标变量
    X = df.drop(columns=['chemical_formula', 'Weight Fraction', 'Atomic Fraction','rate','rate1','差值'])  # 去掉目标变量列
    y = df['rate']  # 目标变量

    # 数据划分：80%训练集，20%测试集
    Train_X, Test_X, Train_y, Test_y = train_test_split(X, y, test_size=0.2,random_state=11270)
    Train_X.reset_index(drop=True, inplace=True)
    Test_X.reset_index(drop=True, inplace=True)
    Train_y.reset_index(drop=True, inplace=True)
    Test_y.reset_index(drop=True, inplace=True)
    print('Original set  ---> ', X.shape, y.shape, '\nTraining set  ---> ', Train_X.shape, Train_y.shape,
          '\nTesting set   ---> ', Test_X.shape, '', Test_y.shape)
    # Feature Scaling (Standardization)

    std = StandardScaler()

    print('\033[1mStandardardization on Training set'.center(120))
    Train_X_std = std.fit_transform(Train_X)
    Train_X_std = pd.DataFrame(Train_X_std, columns=X.columns,index=Train_X.index)
    # print(Train_X_std.describe())

    print('\n', '\033[1mStandardardization on Testing set'.center(120))
    Test_X_std = std.transform(Test_X)
    Test_X_std = pd.DataFrame(Test_X_std, columns=X.columns,index=Test_X.index)
    reserved_columns = Train_X_std.columns[161:173]
    # 从Train_X_std和Test_X_std中移除这些列
    Train_X_std = Train_X_std.drop(columns=reserved_columns)
    Test_X_std = Test_X_std.drop(columns=reserved_columns)

    # 阈值取0
    def variance_threshold_selector(data, threshold=0):
        selector = VarianceThreshold(threshold)
        selector.fit(data)
        return data[data.columns[selector.get_support(indices=True)]]


    FeatureNum = len(Train_X_std.columns)
    Train_X_std = variance_threshold_selector(Train_X_std)
    VFeatureNum = len(Train_X_std.columns)
    features = Train_X_std.columns
    Test_X_std = Test_X_std[features]
    # VarianceThreshold deleted feature num  --->  16
    print('Original feature num  ---> ', FeatureNum, '\nVarianceThreshold deleted feature num  ---> ',
          FeatureNum - VFeatureNum)

    print('\n', '\033[1m相关系数特征选择1'.center(120))
    # 先把特征和目标变量拼成一个dataframe
    data_Train_X_Y = pd.concat([Train_y, Train_X_std], axis=1)
    # 使用我在CorrDeleteFeature.py编写的函数实现相关系数筛选特征，['deletedFeatures:', ['A', 'B']]，返回的特征名索引是1
    deletedFeatureName = corrDeleteFeature(data_Train_X_Y, 0.9)
    # Original feature num  --->  145
    # After PearsonCorrelationThreshold deleting feature num  --->  86
    # 皮尔逊相关系数法删除了59个特征
    print('Original feature num  ---> ', VFeatureNum, '\nAfter PearsonCorrelationThreshold deleting feature num  ---> ',
          VFeatureNum - len(deletedFeatureName[1]))
    features = [x for x in features if x not in deletedFeatureName[1]]
    Train_X_std = Train_X_std[features]
    Test_X_std = Test_X_std[features]
    VFeatureNum = len(Train_X_std.columns)

    # 包装法特征筛选，得到最佳特征子集的数量为28
    print('\n', '\033[1m结合随机森林模型特征筛选'.center(120))

    # 使用随机森林模型替换 SVR
    xgbr = xgb.XGBRegressor(n_estimators=800,
                                     learning_rate=0.02,
                                     max_depth=7,
                                     min_child_weight=1,
                                     subsample=0.75,
                                     colsample_bytree=0.8)
    rf = RandomForestRegressor(bootstrap = True, max_depth=None, max_features= 'sqrt', min_samples_leaf=1, min_samples_split=2, n_estimators=200, random_state=42)
    SVR1 = SVR(kernel='rbf', C=2.0, epsilon=0.01, gamma=0.01818181818181818)
    lgbm = lgb.LGBMRegressor(boosting_type='gbdt', objective='regression',
                             metric='rmse', random_state=100, verbosity=-1)
    ET = ExtraTreesRegressor(max_depth=21, max_features='sqrt', min_samples_leaf=1, min_samples_split=2,
                             n_estimators=56)
    select_feature_all_times = []
    rf_avg_r2 = []
    tic_fwd = time()
    sfs_forward = SFS(SVR1, k_features=len(features), forward=True,
                      cv=10, scoring='r2')
    sfs_forward.fit(Train_X_std, Train_y)
    sfs_results = sfs_forward.subsets_

    for i in range(len(features)):
        select_feature_all_times.append(sfs_results[i + 1]['feature_names'])
        rf_avg_r2.append(sfs_results[i + 1]['avg_score'])

    toc_fwd = time()


    print(f"Done in {toc_fwd - tic_fwd:.3f}s")

    # 绘制不同特征数量对应的分数图
    x = range(1, len(features) + 1)
    # plt.plot(x, rf_avg_r2, linestyle='-.', marker='*', color='#1a6fdf', markerfacecolor='#f14040',
    #          markeredgecolor='#f14040',
    #          alpha=0.5, linewidth=1, ms=10)
    max_indx = np.argmax(rf_avg_r2)  # 找到最低点的索引
    best_features = select_feature_all_times[max_indx]
    best_features = list(select_feature_all_times[max_indx])
    final_features = select_feature_all_times[max_indx] + tuple(reserved_columns)
    print('SFS Random Forest 最佳特征子集-------> ', final_features, '\n最佳特征子集数量-------> ', max_indx + 11)
    # 标记最低点
    # plt.plot(x[max_indx], rf_avg_r2[max_indx], marker='*', markerfacecolor='g', markeredgecolor='g',
    #          alpha=0.5, ms=10)
    # show_min = f"[{x[max_indx]},{round(rf_avg_r2[max_indx], 2)}]"
    # plt.annotate(show_min, xytext=(x[max_indx], rf_avg_r2[max_indx] + 0.2), xy=(x[max_indx], rf_avg_r2[max_indx]))
    # plt.show()
    Train_r2 = []
    Train_rmse = []
    Test_r2 = []
    Test_rmse = []
    Test_X_std_sfs = Test_X_std[best_features]
    Train_X_sfs = Train_X_std[best_features]
    Evaluate(SVR1, Train_X_sfs, Train_y)  # 使用标准化后的数据
    Evaluate_one(SVR1, Train_X_sfs, Train_y, Test_X_std_sfs, Test_y, Train_r2, Train_rmse, Test_r2, Test_rmse)
    Train_X_sfs = Train_X_std[best_features]


if __name__ == "__main__":
    main()
