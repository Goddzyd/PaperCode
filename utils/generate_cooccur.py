import numpy as np
import scipy.io as sio
import os

def generate_label_cooccurrence(label_path, save_path, field_key, dataset=''):
    data = sio.loadmat(label_path)
    if field_key not in data:
        raise KeyError(f"在 {label_path} 中找不到键 '{field_key}'，请检查 .mat 文件内容。")

    label_matrix = data[field_key]
    label_matrix = (label_matrix > 0).astype(np.float32)
    N, C = label_matrix.shape
    print(f"[{dataset}] 样本数: {N}, 类别数: {C}")

    co_matrix = np.zeros((C, C), dtype=np.float32)
    for i in range(N):
        idx = np.where(label_matrix[i] > 0)[0]
        for m in idx:
            for n in idx:
                co_matrix[m, n] += 1

    diag = np.diag(co_matrix)
    norm = np.sqrt(np.outer(diag, diag)) + 1e-6
    co_matrix = co_matrix / norm
    co_matrix = np.clip(co_matrix, 0, 1)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.save(save_path, co_matrix)
    print(f"已保存 {dataset} 共现矩阵: {save_path}")



generate_label_cooccurrence(
    label_path='./path/to/your/labels'
    save_path='./xxx.npy',
    field_key='category',
    dataset='flickr25k'
)


