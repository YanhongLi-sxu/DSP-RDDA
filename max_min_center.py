import numpy as np
from sklearn.metrics.pairwise import euclidean_distances


def maxmin_distance_cluster(data, Theta):
    '''
    :param data: 输入样本数据,每行一个特征
    :param Theta: 阈值，一般设置为0.5，阈值越小聚类中心越多
    :return: 样本分类，聚类中心
    '''
    data = np.array(data)
    dataNum = len(data)
    # 计算所有样本之间的欧氏距离矩阵
    distance_matrix = euclidean_distances(data)
    # 计算每个样本与其他所有样本的距离之和
    distance_sums = np.sum(distance_matrix, axis=1)
    # 找到距离和最小的样本，作为第一个质心
    first_center_index = np.argmin(distance_sums)
    first_center = data[first_center_index]

    # 在剩余样本中找到距离第一个质心最远的样本作为第二个质心
    remaining_indices = np.delete(np.arange(dataNum), first_center_index)
    distances_to_first_center = distance_matrix[first_center_index, remaining_indices]
    second_center_index = remaining_indices[np.argmax(distances_to_first_center)]
    second_center = data[second_center_index]

    maxDistance = euclidean_distances([first_center], [second_center])[0][0]
    # 将已确定的中心索引存放在Id_centers中
    Id_centers = [first_center_index, second_center_index]
    k = 2  # 中心点计数，也即是类别
    distance = np.zeros((dataNum,))
    minDistance = np.zeros((dataNum,))
    classes = np.zeros((dataNum,))

    while True:
        # 计算剩余样本与Id_centers中质心的距离的最小值
        remaining_sample_indices = np.setdiff1d(np.arange(dataNum), Id_centers)
        min_distances_to_centers = []
        for sample_index in remaining_sample_indices:
            distances_to_centers = distance_matrix[sample_index, Id_centers]
            min_distances_to_centers.append(np.min(distances_to_centers))
        # 找到以上最小值中的最大值d
        if len(min_distances_to_centers) == 0:
            break
        d = np.max(min_distances_to_centers)
        if d <= Theta * maxDistance or k>=8:
            break
        # 将d对应的样本作为下一个质心
        next_center_index = remaining_sample_indices[np.argmax(min_distances_to_centers)]
        Id_centers.append(next_center_index)
        k = k + 1
        #print(k)
        # 修改分类方式
        for i in range(dataNum):
            distances_to_centers = distance_matrix[i, Id_centers]
            closest_center_index = np.argmin(distances_to_centers)
            classes[i] = closest_center_index + 1

    return classes, Id_centers

""" 
if __name__ == '__main__':
    data = [[0, 0], [3, 8], [2, 2], [1, 1], [5, 3], [4, 8], [6, 3], [5, 4], [6, 4], [7, 5]]
    # data = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10], [11, 12], [13, 14], [15, 16], [17, 18], [19, 20]]
    Theta = 0.4
    classes, centerIndex = maxmin_distance_cluster(data, Theta)
    print(classes)
    print(centerIndex)
     """