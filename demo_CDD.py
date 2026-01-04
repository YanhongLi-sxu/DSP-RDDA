import pandas as pd
import numpy as np
import SPADC_CDD as SP_ADC
import os
import time

def exp2_evaluation(the_k, datasetName, nmin,mtest,header = 0,alpha=0.05):
    N1 = 2000  # 训练样本数
    m_test = mtest  # 检测样本数
    the_alpha = alpha  # 显著性水平
    dataFolderPath_Main = "data/"  # 数据流的路径

    status = pd.DataFrame(columns=["block", "state"])  # 用于保存每个数据流的检测结果

    # 读取数据流df

    df = pd.read_csv(
        dataFolderPath_Main + datasetName, header=header
    )  # header=0 表示第一行为列名
    total_samples = len(df)  # 确认样本数为10000
    data = df.iloc[:total_samples].drop(df.columns[-1], axis=1).copy()
    # 将 data转换为 numpy 数组
    data_array = data.values
    # 保存前2000行作为训练数据
    data_N1 = data_array[:N1]

    # 训练参考直方图
    cp_inst = SP_ADC.CP_DEDM(the_k, datasetName)
    cp_inst.build_partition(data_N1, m_test,nmin)
    # 从第2000行开始，每次取200行更新 W0_test
    start_index = N1
    block_idx = 0

    while start_index < total_samples:
        result = None
        block_idx = block_idx + 1
        end_index = start_index + m_test - 1
        if end_index > total_samples:
            end_index = total_samples
        W0_test = data_array[start_index:end_index]  # 检测数据块W0_test
        result = cp_inst.drift_detection(W0_test, the_alpha)

        if result[0] == 1:
            status = pd.concat(
                [status, pd.DataFrame({"block": [int(block_idx)], "state": ["Drift"]})],
                axis=0,
                ignore_index=True,
            )
            # result_N1.append([result[0], block_idx])
            # 训练参考直方图,
            
            cp_inst = SP_ADC.CP_DEDM(the_k, datasetName)
            data_train = data_array[start_index : start_index + N1]
            cp_inst.build_partition(data_train, m_test,nmin)
        start_index = end_index + 1

    return status


if __name__ == "__main__":


    ##########数据流合成##############
    n_classes = 10  # 类别数
    n_features = 20  # 特征维数
    drifttype = "incre"  #  "grad", "recur", "incre"]

    ##########检测
    # 初始化 status_list 为空列表
    status_list = []  # 结果列表
    #datasetNameSet = ["data_sudd_10w_4drift.csv"]   #数据流
    datasetNameSet = [
        f"{drifttype}driftc{n_classes}a{n_features}.csv",
    ]


    # 当 datasetNameSet 只有一个元素时，将其重复 n 次
    n = 1
    if len(datasetNameSet) == 1:
        datasetNameSet = datasetNameSet * n

    K_dyn = 40
    K_Sta = 32
    alpha = 0.05
    target_sKL = 1
    header = 0
    mtest = 200
    # 创建 ExcelWriter 对象
    file_path = os.path.join(
        "increresult", f"SPADC_result.xlsx"
    )
    datasetName = "incredrift_syn2.csv"
    
    start_time = time.time()
    SPAD_result = exp2_evaluation(K_dyn, datasetName,mtest,header, alpha)
    end_time = time.time()
    print(f"{datasetName},运行时间：{(start_time-end_time)/60}分钟。")
    print(SPAD_result)
    #file_path = os.path.join("results", "Result.xlsx")
    # with pd.ExcelWriter(file_path) as writer:
    #     for i, datasetName in enumerate(datasetNameSet, start=1):
    #         start_time = time.time()
    #         SPAD_result = exp2_evaluation(K_dyn, datasetName,mtest,header, alpha)
    #         end_time = time.time()
    #         elapsed_time = (end_time - start_time) / 60
    #         SPAD_result.to_excel(writer, sheet_name=f"result_{i}", index=False)
    #         print(f"{datasetNameSet[0]}第{i}次运行，时间: {elapsed_time:.2f} 分钟")


