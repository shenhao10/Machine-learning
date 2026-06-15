from matplotlib import pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import LeaveOneOut
from sklearn.model_selection import cross_val_score as CVS
from sklearn.model_selection import cross_val_predict as CVP
import numpy as np
from scipy.stats import pearsonr
import pandas as pd
# def draw(y_predict,Y,label="qq"):
#     """
#
#     :return:
#     """
#     plt.figure(figsize=(8, 8))
#     # 绘制第一个散点图 (y_inter_true 和 y_inter_predict)
#     plt.scatter(y_predict, Y, alpha=0.5, color='blue', label=label)
#     min1 = min(y_predict)
#     max1 = max(y_predict)
#     plt.plot([min1,max1],[min1,max1])
#     plt.show()

def Evaluate(model, X, Y):
    # 计算10折交叉验证的预测值
    y_pred = CVP(model, X, Y, cv=10)

    # 计算整体的R²
    r = np.corrcoef(Y, y_pred)[0, 1]
    overall_r2 = r2_score(Y, y_pred)
    overall_rmse = round(np.sqrt(mean_squared_error(Y, y_pred)), 2)
    # 计算10折交叉验证的单折R²、MSE、MAE
    model_r2 = CVS(model, X, Y, scoring='r2', cv=10)
    model_mse = CVS(model, X, Y, scoring='neg_mean_squared_error', cv=10)
    model_mae = CVS(model, X, Y, scoring='neg_mean_absolute_error', cv=10)

    # 计算平均值
    model_mse_mean = model_mse.mean()
    model_rmse_mean = np.sqrt(-1 * model_mse_mean)
    model_mae_mean = np.abs(model_mae.mean())

    print("10折交叉验证单折r2:", model_r2)
    print("10折交叉验证均值r2:", model_r2.mean())
    print("10折交叉验证rmse:", model_rmse_mean)
    print("10折交叉验证mae:", model_mae_mean)
    print("整体R²（所有折的实际值 vs 预测值）:", overall_r2)
    print("整体R（所有折的实际值 vs 预测值）:", r)
    print("整体RMSE（所有折的实际值 vs 预测值）:", overall_rmse)

    plt.figure(figsize=(8, 8))
    plt.scatter(Y, y_pred, color='#1A6EDF', marker='*', alpha=1)

    # 计算最大值（取整到10的倍数）
    raw_max = max(np.max(Y), np.max(y_pred))
    max_val = int(np.ceil(raw_max / 10.0)) * 10

    # 设置坐标轴范围
    plt.xlim(0, max_val)
    plt.ylim(0, max_val)

    # 设置间距为10的刻度
    yticks = np.arange(0, max_val + 10, 10)

    # 移除最高的那个 y 刻度（不显示 max_val）
    xticks = np.arange(0, max_val + 10, 10)
    yticks = np.arange(0, max_val + 10, 10)
    xticks = xticks[xticks < max_val]  # 去掉最大值刻度
    yticks = yticks[yticks < max_val]
    plt.yticks(yticks)
    plt.xticks(xticks)  # x 轴正常

    # 绘制参考线
    x_ref = np.linspace(0, max_val, 100)
    plt.plot(x_ref, x_ref, linestyle="--", color="black")

    # 轴标签
    plt.xlabel("Actual Value")
    plt.ylabel("Predicted Value")

    # 添加文本，底部对齐 y=90
    metrics_text = (
        f"R = {r:.3f}\n"
        f"Train RMSE = {overall_rmse:.3f}"
    )
    plt.text(2, 90, metrics_text, fontsize=12,
             verticalalignment='bottom')  # 文本底部对齐 y=90

    # 不显示网格
    plt.grid(False)

    # 显示图
    plt.show()
    # draw(y_predict, Y,label="pred&test")

    loo = LeaveOneOut()
    y_true_all = []
    y_pred_all = []

    for train_index, test_index in loo.split(X):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        Y_train, Y_test = Y.iloc[train_index], Y.iloc[test_index]

        model.fit(X_train, Y_train)
        Y_pred = model.predict(X_test)

        y_true_all.append(Y_test.values[0])
        y_pred_all.append(Y_pred[0])

    # 转换为 NumPy 数组
    y_true_all = np.array(y_true_all)
    y_pred_all = np.array(y_pred_all)

    # 计算整体的 R2, RMSE, 和 Pearson 相关系数 R
    r2 = r2_score(y_true_all, y_pred_all)
    rmse = np.sqrt(mean_squared_error(y_true_all, y_pred_all))
    mae = mean_absolute_error(y_true_all, y_pred_all)
    r, _ = pearsonr(y_true_all, y_pred_all)

    print("留一法验证 R²:", r2)
    print("留一法验证 RMSE:", rmse)
    print("留一法验证 MAE:", mae)
    print("留一法验证 相关系数 R:", r)

def Evaluate_one(model, Train_X_std, Train_y, Test_X_std, Test_y, Train_r2, Train_rmse, Test_r2, Test_rmse):
    # 训练模型
    model.fit(Train_X_std, Train_y)

    # 在训练集上进行预测
    pred1 = model.predict(Train_X_std)

    # 在测试集上进行预测
    pred2 = model.predict(Test_X_std)

    # 训练集指标
    Train_r2 = round(r2_score(Train_y, pred1), 2)
    Train_rmse = round(np.sqrt(mean_squared_error(Train_y, pred1)), 2)
    Train_mae = round(mean_absolute_error(Train_y, pred1), 2)
    Train_r = np.corrcoef(Train_y, pred1)[0, 1]

    # 测试集指标
    Test_r2 = round(r2_score(Test_y, pred2), 2)
    Test_rmse = round(np.sqrt(mean_squared_error(Test_y, pred2)), 2)
    Test_mae = round(mean_absolute_error(Test_y, pred2), 2)
    Test_r = np.corrcoef(Test_y, pred2)[0, 1]

    print("训练集R²:", Train_r2)
    print("训练集R:", round(Train_r, 2))
    print("训练集RMSE:", Train_rmse)
    print("训练集MAE:", Train_mae)

    print("测试集R²:", Test_r2)
    print("测试集R:", round(Test_r, 2))
    print("测试集RMSE:", Test_rmse)
    print("测试集MAE:", Test_mae)

    # 创建散点图
    plt.figure(figsize=(8, 8))
    plt.scatter(Train_y, pred1, color='#1A6EDF', marker='*', alpha=1, label="Train")
    plt.scatter(Test_y, pred2, color='#C7362D', marker='*', alpha=1, label="Test")

    # 计算实际数据范围
    min_val = min(np.min(Train_y), np.min(Test_y))
    raw_max = max(np.max(Train_y), np.max(Test_y))
    max_val = int(np.ceil(raw_max / 10.0)) * 10  # 向上取整为10的倍数

    # 设置坐标轴范围
    plt.xlim(0, max_val)
    plt.ylim(0, max_val)

    # 设置间隔为10的刻度
    xticks = np.arange(0, max_val + 10, 10)
    yticks = np.arange(0, max_val + 10, 10)
    xticks = xticks[xticks < max_val]  # 去掉最大值刻度
    yticks = yticks[yticks < max_val]
    plt.yticks(yticks)
    plt.xticks(np.arange(0, max_val + 10, 10))  # x轴正常

    # 绘制参考线
    x_ref = np.linspace(0, max_val, 100)
    plt.plot(x_ref, x_ref, linestyle="--", color="black")

    # 坐标轴标签
    plt.xlabel("Actual Value")
    plt.ylabel("Predicted Value")

    # 添加 legend，底部对齐 y=90 的位置（以数据坐标定位）
    # 将图例以框的形式放置，设置坐标方式为 data 坐标
    legend = plt.legend(loc='lower left',
                        bbox_to_anchor=(1, 90),
                        bbox_transform=plt.gca().transData,
                        frameon=True, borderpad=0.4)
    # 使用 'data' 坐标系（默认是 'axes fraction'）
    plt.gca().add_artist(legend)

    # 添加评估指标文字，位置可以稍微下调，避免和 legend 重叠
    metrics_text = (
        f"Train R = {Train_r:.3f}\n"
        f"Train RMSE = {Train_rmse:.3f}\n"
        f"Test R = {Test_r:.3f}\n"
        f"Test RMSE = {Test_rmse:.3f}"
    )
    plt.text(2, 90, metrics_text, fontsize=12,
             verticalalignment='top')  # 可调成 bottom/top 具体看排版效果

    # 去除网格
    plt.grid(False)

    # 显示图
    plt.show()
    df_train = pd.DataFrame({
        'Set': 'Train',
        'Actual': Train_y,
        'Predicted': pred1
    })

    df_test = pd.DataFrame({
        'Set': 'Test',
        'Actual': Test_y,
        'Predicted': pred2
    })

    # 合并为一个文件
    result_df = pd.concat([df_train, df_test], ignore_index=True)

    # 保存为 CSV 文件
    # result_df.to_csv("prediction_results.csv", index=False, encoding='utf-8-sig')
    print("预测结果已保存为 prediction_results.csv")