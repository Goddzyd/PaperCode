import numpy as np

def get_noisylabels_sym(labels: np.ndarray, noisy_ratio: float, seed: int = 0):

    assert 0 <= noisy_ratio <= 1
    labels = (labels > 0).astype(np.int32)
    N, C = labels.shape

    rng = np.random.RandomState(seed)
    num_noise = int(round(noisy_ratio * N))
    noise_idx = rng.choice(N, size=num_noise, replace=False)
    noise_mask = np.zeros(N, dtype=bool)
    noise_mask[noise_idx] = True

    k_per = labels.sum(axis=1).astype(int)
    noisy = labels.copy()

    for i in noise_idx:
        k = int(k_per[i])
        if k <= 0:
            continue
        cls = rng.choice(C, size=k, replace=False)
        noisy[i, :] = 0
        noisy[i, cls] = 1

    return noisy
