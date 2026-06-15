import pandas as pd
import numpy as np
from random import randint
import random
import matplotlib.pyplot as plt

# 生成虚拟样本
# HV_elements=["C", "Al", "Si", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Y", "Zr", "Nb", "Mo", "Sn", "Nd", "Hf", "Ta", "W", "Re"]
# HV_count=[4, 336, 7, 2, 107, 58, 369, 45, 404, 328, 382, 209, 2, 34, 49, 78, 2, 1, 28, 27, 13, 5]
# EL_elements=["C", "Al", "Si", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Y", "Zr", "Nb", "Mo", "Pd", "Sn", "Hf", "Ta", "W", "Re"]
# EL_count=[4, 85, 6, 2, 85, 44, 107, 26, 122, 91, 115, 46, 2, 30, 52, 47, 4, 4, 25, 20, 14, 5]
all_elements = ['Mn', 'La', 'Fe', 'Ce', 'Ti', 'Nb', 'Al', 'Pr', 'Ni', 'Co', 'Zr', 'W', 'Sn', 'Mg', 'Cr', 'Cu']
RATE_count = [237, 10, 45, 90, 98, 3, 40, 4, 17, 32, 19, 8, 15, 11, 10, 16]

# 计算各个元素出现的概率
all_elements_prob = [x / sum(RATE_count ) for x in RATE_count]
print([str(round(all_elements_prob[i]*100,1))+'%' for i in range(len(all_elements))])
print(all_elements_prob)

# 绘制饼图，准备数据
labels = all_elements.copy()
sizes = all_elements_prob
# 设置随机种子，以确保每次生成相同的颜色
np.random.seed(0)
# 生成23种暖色、清新颜色
colors = []
num_colors = len(all_elements)

for _ in range(num_colors):
    # 生成RGB颜色值
    r = np.random.uniform(0.7, 1)  # 红色通道范围：0.7-1
    g = np.random.uniform(0.8, 1)  # 绿色通道范围：0.8-1
    b = np.random.uniform(0.8, 1)  # 蓝色通道范围：0.9-1

    colors.append((r, g, b))
# 绘制饼图
for i in range(len(labels)):
    if sizes[i] > 0.01:
        labels[i] = all_elements[i]
    else:
        labels[i] = ''
plt.pie(sizes, labels=labels, colors=colors, autopct=lambda x: '%1.1f%%' % x if x >= 3 else '', startangle=90,pctdistance=0.95)
#plt.legend()
plt.axis('equal')

# 设置图表标题
#plt.title('Fruit distribution')

# 显示图表
plt.savefig('original_el_pie.png', dpi=500)
plt.show()


# 轮盘赌选择元素
def roulette(probability, num):
    """

    :param probability: 对应的每个元素出现的概率
    :param num: 运行次数，选择多少个元素
    :return:
    """
    result = []
    probabilityTotal = np.zeros(len(probability))
    probabilityTmp = 0
    # 计算每一个元素的截止概率值，每个元素都对应一个概率区间
    for i in range(len(probability)):
        probabilityTmp += probability[i]
        probabilityTotal[i] = probabilityTmp
    while len(result) < num:
        randomNumber = np.random.rand()
        for i in range(1, len(probabilityTotal)):
            if randomNumber < probabilityTotal[0]:
                result.append(0)
                # print("random number:", randomNumber, "<index 0:", probabilityTotal[0])
                break
            elif probabilityTotal[i - 1] < randomNumber <= probabilityTotal[i]:
                result.append(i)
                # print("index ", i - 1, ":", probabilityTotal[i - 1], "<random number:", randomNumber, "<index ", i, ":",
                # probabilityTotal[i])
        result = list(set(result))
    return result

RATE_fenweishu = [[0.011,0.125,0.286,0.5,1.0], [0,0.05,0.329,0.41125,0.5],
                [0.032,0.089,0.29,0.36,0.858],
                [0.022,0.0681,0.14245,0.4375,0.9],  [0.077,0.6020625,0.689,0.84925,1.0],
                [0.06,0.07139999999999999,0.0828,0.0874,0.092],
                [0.12015,0.3333,0.4125,0.907,0.989], [0.01,0.04,0.07500000000000001,0.125,0.2],
                [0.0045,0.036,0.1,0.333,0.6], [0.005,0.09875,0.10555,0.30832499999999996,0.7],
                [0.031,0.1565,0.2,0.4255,0.955], [0.0298,0.0298,0.098,0.125,0.3],
                [0.007,0.095,0.1,0.2,0.451], [0.058,0.07905000000000001,0.15,0.25,0.3333],
                [0.1,0.251025,0.333,0.3333,0.4], [0.035,0.08,0.094,0.3333,0.53]]

elements_range = RATE_fenweishu
print(elements_range)

def elements_fraction(elements_range,index):
    """

    :param elements_range: 传入每个元素的范围
    :param index: 传入选择的元素索引，可以是一个列表
    :return:
    """
    result=np.ones(len(index))
    for i in range(len(index)):
        index_temp=index[i]
        result[i]=elements_range[index_temp][0]+(elements_range[index_temp][4]-elements_range[index_temp][0])*random.random()
    result=[round(i/sum(result),2) for i in result]

    return result


def generate_virture_samples(elements_list, elements_range, elements_prob, num):
    """
    :param elements_list: 待选择的元素集合
    :param elements_range: 元素范围
    :param elements_prob: 元素的概率
    :param num: 需要生成虚拟样本的个数
    :return:
    """
    # 用来存储所有的配方
    formula_list = []

    # 对于每个虚拟样本
    for i in range(num):
        yuan_num = randint(2, 5)  # 随机选择 2 到 5 个元素
        index = roulette(elements_prob, yuan_num)  # 轮盘赌选择元素
        elements = [elements_list[idx] for idx in index]  # 选择的元素
        elements_frac = elements_fraction(elements_range, index)  # 计算每个元素的比例

        # 创建一个包含所有元素的字典，初始值为 0
        formula = {element: 0 for element in elements_list}

        # 更新选择的元素的比例
        for k in range(yuan_num):
            formula[elements[k]] = round(elements_frac[k], 2)

        # 添加 formula 列，并记录配方的字符串
        formula["formula"] = "".join([f"{elements[k]}{round(elements_frac[k], 2)}" for k in range(yuan_num)])
        formula_list.append(formula)

    # 将 formula_list 转换为 DataFrame
    formula_df = pd.DataFrame(formula_list)

    # 将 formula 列放到第一列
    formula_df = formula_df[["formula"] + [col for col in formula_df.columns if col != "formula"]]

    return formula_df


# 使用上述方法生成虚拟样本
df = generate_virture_samples(all_elements, elements_range, elements_prob=all_elements_prob, num=100000)

# 打印生成的 DataFrame（查看部分数据）
print(df.head())

# 将 DataFrame 保存为 Excel 文件
df.to_csv("Virture_samples_with_components.csv", index=False)




