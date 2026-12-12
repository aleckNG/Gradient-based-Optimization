
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import random as sparse_random

# ==========================================
# 1. CREATE A SPARSE DATASET
# ==========================================

np.random.seed(42)

N = 1000       # Number of samples
D = 50         # Number of features
density = 0.05 # Only 5% of values are nonzero

# Generate sparse feature matrix
X = sparse_random(
    N, D,
    density=density,
    format="csr",
    random_state=42,
    data_rvs=lambda n: np.random.randn(n)
)

# True model parameters
w_true = np.random.randn(D)

# Generate target values
y = np.asarray(X @ w_true).ravel()
y += 0.1 * np.random.randn(N)

# ==========================================
# 2. DEFINE LOSS FUNCTION
# ==========================================

def loss_function(w):
    error = X @ w - y
    return np.mean(error ** 2) / 2

# ==========================================
# 3. DEFINE GRADIENT
# ==========================================

def calculate_gradient(X_batch, y_batch, w):
    error = X_batch @ w - y_batch
    grad = X_batch.T @ error
    return np.asarray(grad).ravel() / len(y_batch)

# ==========================================
# 4. OPTIMIZATION ALGORITHMS
# ==========================================

def optimize(method, epochs=100, lr=0.05, batch_size=32):

    w = np.zeros(D)

    # AdaGrad accumulator
    G = np.zeros(D)

    # Adam parameters
    m = np.zeros(D)
    v = np.zeros(D)
    beta1 = 0.9
    beta2 = 0.999
    epsilon = 1e-8

    t = 0
    history = []

    for epoch in range(epochs):

        indices = np.random.permutation(N)

        if method == "Batch GD":
            batches = [indices]

        elif method == "SGD":
            batches = [
                indices[i:i+1]
                for i in range(N)
            ]

        else:
            batches = [
                indices[i:i+batch_size]
                for i in range(0, N, batch_size)
            ]

        for idx in batches:

            X_batch = X[idx]
            y_batch = y[idx]

            grad = calculate_gradient(
                X_batch, y_batch, w
            )

            t += 1

            # Batch GD, SGD and Mini-batch GD
            if method in ["Batch GD", "SGD", "Mini-batch GD"]:
                w -= lr * grad

            # AdaGrad
            elif method == "AdaGrad":
                G += grad ** 2

                adjusted_lr = lr / (
                    np.sqrt(G) + epsilon
                )

                w -= adjusted_lr * grad

            # Adam
            elif method == "Adam":

                m = beta1 * m + (1 - beta1) * grad

                v = beta2 * v + (1 - beta2) * grad ** 2

                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)

                w -= lr * m_hat / (
                    np.sqrt(v_hat) + epsilon
                )

        history.append(loss_function(w))

    return w, history

# ==========================================
# 5. RUN ALL METHODS
# ==========================================

methods = [
    "Batch GD",
    "SGD",
    "Mini-batch GD",
    "AdaGrad",
    "Adam"
]

results = {}

for method in methods:

    w, history = optimize(
        method,
        epochs=100,
        lr=0.05,
        batch_size=32
    )

    results[method] = {
        "weights": w,
        "loss": history
    }

    print(
        method,
        "Final Loss:",
        round(history[-1], 6)
    )

# ==========================================
# 6. PLOT CONVERGENCE
# ==========================================

plt.figure(figsize=(11, 6))

for method in methods:

    plt.plot(
        results[method]["loss"],
        label=method
    )

plt.xlabel("Epochs")
plt.ylabel("Training Loss")
plt.title("Comparison of Gradient Descent Optimizers")
plt.legend()
plt.grid(True)
plt.yscale("log")
plt.show()

# ==========================================
# 7. COMPARE PREDICTIONS
# ==========================================

plt.figure(figsize=(11, 6))

for method in methods:

    predicted = X @ results[method]["weights"]

    plt.scatter(
        y,
        predicted,
        alpha=0.3,
        label=method
    )

plt.plot(
    [y.min(), y.max()],
    [y.min(), y.max()],
    "k--",
    label="Perfect prediction"
)

plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Actual vs Predicted Values")
plt.legend()
plt.grid(True)
plt.show()

# ==========================================
# 8. COMPARE WEIGHT ESTIMATION ERROR
# ==========================================

print("\nWeight Estimation Error:")

for method in methods:

    w = results[method]["weights"]

    error = np.linalg.norm(w - w_true)

    print(method, ":", round(error, 6))
