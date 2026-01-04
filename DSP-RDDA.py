# -*- coding: utf-8 -*-
"""
提出的基于聚类分区的概念漂移和概念演化检测方法
CP_DEDM.py  我的算法实现
EIkMeans_lib.py  lu jie的方法实现


"""
# -*- coding: utf-8 -*-

from sklearn.cluster import KMeans
import numpy as np
import os
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.neighbors import NearestNeighbors
from scipy.stats import combine_pvalues
import math
import max_min_center as mmc


class CP_DEDM:

    def __init__(
        self,
        k,
        datasetName=None,
        lambdas=None,
        C=None,
        amplify_coe=None,
        train_size=None,
        C_Rid=None,
    ):

        self.k = k
        self.datasetName = datasetName
        self.lambdas = lambdas
        self.theta = np.arange(0.0, 1.0, 0.05)
        self.C = C
        self.train = train_size
        self.amplify_coe = amplify_coe
        self.C_Rid = C_Rid

    def get_copy(self):
        new_copy = CP_DEDM(self.k, self.lambdas, C=self.C, amplify_coe=self.amplify_coe)
        return new_copy

    def fill_lambda(self, data):

        C = self.C
        amplify_coe = self.amplify_coe
        dist_mat = euclidean_distances(C, data)
        C_idx = self.train_amplify_cluster(dist_mat, amplify_coe)
        k_list, unique_count = np.unique(C_idx, return_counts=True)
        # ===========#
        # plot test #
        # ===========#
        """
        #绘制并保存训练集分区图#
        save_dir =self.datasetName
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
         
        for i in np.flip(k_list):
            idx = np.where(C_idx == i)
            plt.scatter(data[idx[0], 0], data[idx[0], 1])
        #plt.savefig(save_dir+'train.png')
        #plt.close()
        plt.show()             
        """
        k_list, unique_count = np.unique(C_idx, return_counts=True)
        self.lambdas = np.zeros(k_list.max() + 1)
        self.lambdas[k_list.astype(int)] = unique_count

    def build_partition(self, data_train, test_size,nmin=50):

        ini_size = 2000
        min_k_ratio = 0
        min_num_sample = 50

        m = data_train.shape[0]
        if m > ini_size:
            data_ini = data_train[:ini_size]
        else:
            data_ini = data_train

        m_ini = data_ini.shape[0]
        min_5 = test_size / 5
        min_50 = m / 50
        min_num_p = int(np.min([min_5, min_50]))
        self.k = np.min([min_num_p, self.k])
        k = self.k
        min_part_num = np.full(k, nmin)
        unique_count = np.full(k, 0)
        C_idx = np.zeros(m_ini)

        k += 1

        #num_insts_part = int(np.max([m_ini / (k - 1) * min_k_ratio, min_num_sample]))

        # 全局离散度
        ls = np.sum(data_ini, axis=0)
        ss = np.sum(data_ini**2, axis=0)
        global_radius = np.sqrt(np.sum(ss / m_ini) - np.sum((ls / m_ini) ** 2))

        while np.any(unique_count < min_part_num):
            # np.min(unique_count)< num_insts_part:

            k -= 1
            min_part_num = np.full(k, nmin)
            # print(min_part_num)
            if k == 1:
                # protection
                initial_medoids = self.greed_compact_partition(data_ini, self.k)
                kmeans = KMeans(
                    n_clusters=self.k, n_init=1, init=data_ini[initial_medoids]
                ).fit(data_ini)
                C = kmeans.cluster_centers_
                amplify_coe = np.ones(self.k)
                break

            # num_insts_part = int(np.max([m_ini/(k-1)*min_k_ratio, min_num_sample]))

            kmeans = KMeans(n_clusters=k, n_init=10, init="k-means++").fit(data_ini)
            C_idx = kmeans.labels_
            C = kmeans.cluster_centers_

            k_list, unique_count = np.unique(C_idx, return_counts=True)

            dr = unique_count / (m_ini / k)
            cluster_radii = self.compute_cluster_radii(data_ini, C_idx, C)
            indices = np.where(unique_count < min_part_num)[0]
            # min_part_num[indices] = np.round(min_part_num[indices] * (cluster_radii[indices]+0.3)).astype(int)
            w = 0
            for _theta in self.theta:

                if (dr.shape[0]) < k:
                    break

                if _theta == 0:
                    amplify_coe = np.ones(k)
                    # min_part = np.full(k, 50)
                    # if np.all(unique_count >= min_part):
                    # print("_theta",_theta)
                    #    break
                else:
                    amplify_coe = _theta * np.exp(
                        dr * ((cluster_radii / global_radius) - 1)
                    )  # 放大系数
                if np.all(unique_count >= min_part_num):
                    # print("_theta",_theta)
                    break

                C_idx = self.amplify_shrink_cluster(data_ini, C, amplify_coe)
                k_list, unique_count = np.unique(C_idx, return_counts=True)
                temp_unique_count = np.zeros(k)
                temp_unique_count[k_list.astype(int)] = unique_count
                unique_count = temp_unique_count

                dr = unique_count / int(m_ini / k)  # 强度比
                cluster_radii = self.compute_cluster_radii(data_ini, C_idx, C)  # 离散度
                """
                #更新簇中心
                new_centers = np.zeros((k, data_ini.shape[1]))
                for i in range(k):
                    cluster_points = data_ini[C_idx == i]
                    new_centers[i] = np.mean(cluster_points, axis=0)
                C = new_centers
                """

        # print(f"最终样本实际值和阈值：\n{unique_count}\n{min_part_num}")
        # ===========#
        # fine tune #
        # ===========#
        self.C = C

        self.train = m_ini
        self.amplify_coe = amplify_coe
        self.fill_lambda(data_train)
        # print("分区数：",k)

    def drift_detection(self, data_test, alpha):

        lambdas = self.lambdas
        k = len(lambdas)
        C = self.C
        h = 0
        h1 = 0
        p_values = []
        amplify_coe = self.amplify_coe

        dist_mat = euclidean_distances(C, data_test)
        C_idx = self.amplify_cluster(dist_mat, amplify_coe)
        observations = np.zeros(k)

        k_list, unique_count = np.unique(C_idx, return_counts=True)
        try:
            observations[k_list.astype(int)] = unique_count
        except IndexError as e:
            print("检测k的大小k_list和k：", k_list, k)
        contingency_table = np.array([lambdas, observations])
        try:
            chi_all, p1, dof, ex = chi2_contingency(contingency_table)
            if p1 < alpha:
                h1 = 1
        except ValueError as e:
            print("错误的列联表：\n", contingency_table)
        final_split_tables = self.split_table(C, contingency_table, Theta=0.5)
        for table in final_split_tables:

            if self.check_and_chi2_contingency(table):
                # h = 1
                # print("table\n",table)
                # print("某行或某罗列和为0")
                p = self.assign_x(table)
                p_values.append(p)
                # return h
            else:
                chi2, p, dof, ex = chi2_contingency(table)
                p_values.append(p)

        combined_p_value = combine_pvalues(p_values, method="fisher")[1]
        combined_chi = combine_pvalues(p_values, method="fisher")[0]
        if combined_p_value < alpha:
            h = 1

        return h, combined_chi

    def check_and_chi2_contingency(self, table):
        # 将输入转换为NumPy数组以便处理
        observed = np.asarray(table)
        # 计算行和与列和
        row_sums = observed.sum(axis=1)  # 行方向求和（每行的总和）
        col_sums = observed.sum(axis=0)  # 列方向求和（每列的总和）

        # 检查是否存在零和
        if np.any(row_sums == 0) or np.any(col_sums == 0):
            return True
        else:
            return False

    def assign_x(self, table):
        k = table.shape[1]
        #if 2 <= k <= 10:
            # 根据 k 的大小线性计算 x 的值
            # 这里使用线性插值的方式，k 越大，x 越小
        x = 0.01 + (0.05 - 0.01) * ((10 - k) / (10 - 2))
        return np.abs(x)
        #else:
        #    raise ValueError("列数 k 必须在 [2, 10] 范围内。")

    def split_table(self, C, contingency_table, Theta=0.5):
        final_split_tables = []  ##分组情况
        final_tables_Cidx = []  ##分组中心
        muli_tables = []
        single_element_count = 0  ##单分区分组数量
        classes, centerIndex = mmc.maxmin_distance_cluster(C, Theta=Theta)
        unique_classes = np.unique(classes)

        # print(classes,centerIndex,unique_classes)

        # print("列联表：\n",contingency_table)
        # 划分子列联表
        for cls in unique_classes:
            indices = np.where(classes == cls)[0]
            split_table = C[indices, :]
            final_split_tables.append(split_table)
            # cls_int = int(cls)
            # final_tables_Cidx.append(centerIndex[cls_int-1])

        single_element_arrays = []

        # 打印划分结果，并判断单分区分组
        for i, table in enumerate(final_split_tables):
            # print(f"第 {i + 1} 个划分的数组: {table}")
            # print(table.shape)
            if len(table) == 1:
                single_element_count += 1
                single_element_arrays.append(table)
            else:
                muli_tables.append(i)
        muli_tables = np.array(muli_tables)
        # print(muli_tables)
        # print(f"final_split_tables中仅包含1个元素的数组个数为: {single_element_count}")

        # 合并单元素分组
        # 计算添加的单元素二维数组与已知簇中心的距离，将其合并到已知簇中
        single_element_indices = []
        if muli_tables.size == 0:
            singleC = KMeans(n_clusters=3, n_init=10).fit(C)
            singCidx = singleC.labels_
            split_count_arrays = []
            for i in range(0, 3):
                singcidx = np.where(singCidx == i)
                split_count_array = contingency_table[:, singcidx]
                split_count_arrays.append(split_count_array)
                return split_count_arrays
        for i, single_element_array in enumerate(single_element_arrays):
            centerIndex1 = np.array(centerIndex)
            # print(f"muli_tables\n:{muli_tables}")
            # print(f"centerIndex1[muli_tables]\n:{centerIndex1[muli_tables]}")

            if centerIndex1.dtype.kind not in "iu":
                centerIndex1 = centerIndex1.astype(int)
            distances = np.linalg.norm(
                C[centerIndex1[muli_tables]] - single_element_array, axis=1
            )

            # print(f"第{i}个单组元素和多组质心：\n{single_element_array}\n{C[centerIndex1[muli_tables]]}")
            # print(distances)
            closest_cluster_index = np.argmin(distances)
            # 找到对应的簇类别
            closest_cluster_class = classes[
                centerIndex[muli_tables[closest_cluster_index]]
            ]
            # print(closest_cluster_class)

            # 找到final_split_tables中对应的数组索引
            for j, table in enumerate(final_split_tables):
                if (
                    j not in single_element_indices
                    and len(table) > 1
                    and classes[np.where(C == table[0])[0][0]] == closest_cluster_class
                ):

                    # 将单元素数组合并到对应的数组中
                    final_split_tables[j] = np.vstack(
                        (final_split_tables[j], single_element_array)
                    )
                    single_element_indices.append(len(final_split_tables) - 3 + i)
                    break

        # 删除原来final_split_tables中的单元素数组
        new_final_split_tables = []
        # new_final_tables_Cidx = []
        for table in final_split_tables:
            is_single_element = False
            for single_element in single_element_arrays:
                if np.array_equal(table, single_element):
                    is_single_element = True
                    break
            if not is_single_element:
                new_final_split_tables.append(table)
                # new_final_tables_Cidx.append(final_tables_Cidx[i])
        final_split_tables = new_final_split_tables
        # final_tables_Cidx = new_final_tables_Cidx

        single_element_count = 0
        # 打印划分结果，并判断单分区分组
        for i, table in enumerate(final_split_tables):
            # print(f"第 {i + 1} 个划分的数组{table.shape}:\n {table}")
            # print(table.shape)
            if len(table) == 1:
                single_element_count += 1

        # print(f"final_split_tables中仅包含1个元素的数组个数为: {single_element_count}")

        # 按照final_split_tables的分组情况对contingency_table进行划分
        split_count_arrays = []
        for table in final_split_tables:
            # 找到table中每个元素在C中的索引
            indices = []
            for element in table:
                index = np.where((C == element).all(axis=1))[0][0]
                indices.append(index)
            # 根据索引从contingency_table中提取对应的列
            split_count_array = contingency_table[:, indices]
            split_count_arrays.append(split_count_array)
        """ 
        # 打印划分结果
        for i, split_count_array in enumerate(split_count_arrays):
            print(f"第 {i + 1} 个划分的contingency_table{split_count_array.shape}:\n {split_count_array}")
        """
        return split_count_arrays

    def train_amplify_cluster(self, dist_mat, amplify_coe, medoids_index=None):

        k = amplify_coe.shape[0]
        if medoids_index is None:
            C_X_dist = dist_mat
            m = dist_mat.shape[1]
        else:
            C_X_dist = dist_mat[medoids_index]
            m = dist_mat.shape[0]
        amplify_coe_mat = np.repeat(amplify_coe, m, axis=0)
        amplify_coe_mat = amplify_coe_mat.reshape(k, m)
        C_X_dist_amplified = C_X_dist * amplify_coe_mat
        np.argmin(amplify_coe_mat, axis=0)
        C_idx = np.argmin(C_X_dist_amplified, axis=0)
        C_idx_dis = np.min(C_X_dist_amplified, axis=0)

        ##计算最终分区的簇半径（样本点到簇心的最大距离），并保存为cluster_radii_
        cluster_radii_ = []
        for i in np.unique(C_idx):
            cluster_samples = C_idx_dis[C_idx == i]
            max_distance = np.max(cluster_samples)  # 获取最大距离
            cluster_radii_.append(max_distance)

        self.C_Rid = cluster_radii_

        return C_idx

    def amplify_cluster(self, dist_mat, amplify_coe, medoids_index=None):

        k = amplify_coe.shape[0]
        c_r = self.C_Rid
        if medoids_index is None:
            C_X_dist = dist_mat
            m = dist_mat.shape[1]
        else:
            C_X_dist = dist_mat[medoids_index]
            m = dist_mat.shape[0]
        amplify_coe_mat = np.repeat(amplify_coe, m, axis=0)
        amplify_coe_mat = amplify_coe_mat.reshape(k, m)
        C_X_dist_amplified = C_X_dist * amplify_coe_mat
        np.argmin(amplify_coe_mat, axis=0)
        C_idx = np.argmin(C_X_dist_amplified, axis=0)
        C_idx_min = np.min(C_X_dist_amplified, axis=0)

        # 标记测试集中分区之外的样本点

        for i in range(0, C_idx.shape[0]):
            if (C_idx_min[i] - c_r[C_idx[i]]) > 0.2:
                C_idx[i] = -1

        return C_idx

    def amplify_shrink_cluster(self, data, C, amplify_coe):

        m = data.shape[0]
        k = C.shape[0]
        C_dist_mat = euclidean_distances(C, data)
        amplify_coe_mat = np.repeat(amplify_coe, m, axis=0)
        amplify_coe_mat = amplify_coe_mat.reshape(k, m)
        C_X_dist_amplified = C_dist_mat * amplify_coe_mat
        np.argmin(amplify_coe_mat, axis=0)
        C_idx = np.argmin(C_X_dist_amplified, axis=0)
        return C_idx

    def greed_compact_partition(self, data, k):

        m = data.shape[0]
        p_size = int(m / k)
        temp_data = np.array(data)
        C_idx = np.zeros(m) - 1
        idx_list = np.arange(m)
        for i in range(k - 1):
            nbrs = NearestNeighbors(n_neighbors=p_size, algorithm="ball_tree").fit(
                temp_data
            )
            distances, indices = nbrs.kneighbors(temp_data)
            greed_idx = np.argsort(distances[:, -1])[-1]
            C_idx[idx_list[indices[greed_idx]]] = int(i)
            temp_data = np.delete(temp_data, indices[greed_idx], axis=0)
            idx_list = np.delete(idx_list, indices[greed_idx])

        C_idx[np.where(C_idx == -1)[0]] = int(k - 1)
        initial_medoids = np.zeros(k) - 1
        for i in range(k):
            initial_medoids[i] = np.where(C_idx == i)[0][0]
        return initial_medoids.astype(int)

    def compute_cluster_radii(self, data_ini, C_idx, C):
        # 功能：build_partition函数中用于计算中间参数：离散度
        k = len(C)  # 簇的数量
        cluster_radii = np.zeros(k)

        for i in np.unique(C_idx):
            cluster_samples = data_ini[C_idx == i]
            SS = np.sum(cluster_samples**2, axis=0)
            LS = np.sum(cluster_samples, axis=0)
            N = len(cluster_samples)

            C_R = np.sqrt(np.sum(SS / N) - np.sum((LS / N) ** 2))
            cluster_radii[i] = C_R

        # 归一化离散度
        """ mean = np.mean(cluster_radii)
        std = np.std(cluster_radii)
        norm_CR = (cluster_radii-mean)/std 
        """
        C_R_max = np.max(cluster_radii)
        C_R_min = np.min(cluster_radii)
        cluster_radii = (cluster_radii - C_R_min) / (C_R_max - C_R_min)
        # for i in np.unique(C_idx):
        # """  """    cluster_radii[i] = (cluster_radii[i] - C_R_min) / (C_R_max - C_R_min)

        return cluster_radii
        # return cluster_radii
