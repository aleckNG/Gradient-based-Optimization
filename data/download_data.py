import os
import urllib.request
import bz2
from sklearn.datasets import load_svmlight_file
import scipy.sparse as sp
import numpy as np


DATA_DIR = os.path.dirname(os.path.abspath(__file__))

DATASETS = {
    "w8a": {
        "url": "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/w8a",
        "filename": "w8a",
        "description": "LIBSVM w8a sparse dataset (n=49,749, d=300)"
    },
    "a9a": {
        "url": "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/a9a",
        "filename": "a9a",
        "description": "LIBSVM a9a adult benchmark (n=32,561, d=123)"
    },
    "rcv1": {
        "url": "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/rcv1_train.binary.bz2",
        "filename": "rcv1_train.binary.bz2",
        "description": "Reuters RCV1 binary sparse text dataset"
    }
}


def download_dataset(name="w8a"):
    info = DATASETS[name]
    target_path = os.path.join(DATA_DIR, info["filename"])

    if not os.path.exists(target_path):
        print(f"Downloading {name} from {info['url']}...")
        urllib.request.urlretrieve(info["url"], target_path)
        print(f"Downloaded to {target_path}")

    # If compressed with bz2, decompress
    if target_path.endswith(".bz2"):
        decompressed_path = target_path[:-4]
        if not os.path.exists(decompressed_path):
            print(f"Decompressing {target_path}...")
            with bz2.open(target_path, 'rb') as f_in, open(decompressed_path, 'wb') as f_out:
                f_out.write(f_in.read())
            print(f"Decompressed to {decompressed_path}")
        return decompressed_path

    return target_path


def load_dataset(name="w8a", n_samples=None, n_features=None):
    """
    Load dataset in SVMLight format as SciPy CSR sparse matrix.
    """
    file_path = download_dataset(name)
    X, y = load_svmlight_file(file_path, n_features=n_features)
    
    # Convert labels to {-1.0, 1.0}
    y = np.where(y > 0, 1.0, -1.0)
    
    if n_samples is not None and n_samples < X.shape[0]:
        X = X[:n_samples]
        y = y[:n_samples]

    return X, y


if __name__ == "__main__":
    path = download_dataset("w8a")
    X, y = load_dataset("w8a")
    print(f"Successfully loaded w8a: shape {X.shape}, nonzeros {X.nnz}, sparsity {100.0 * (1.0 - X.nnz / (X.shape[0] * X.shape[1])):.2f}%")

