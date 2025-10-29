# import numpy as np
# from sklearn.datasets import fetch_openml

# # 1. Tải dữ liệu MNIST
# print("Đang tải MNIST...")
# x_all, y_all = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False)

# # # 2. Lọc ra số 0 và 1
# # x0 = x_all[y_all == '0']
# # x1 = x_all[y_all == '1']

# # # 3. Giảm số lượng cho nhẹ (mỗi số lấy 1000 mẫu)
# # x0 = x0[:1000, :]
# # x1 = x1[:1000, :]

# # # 4. Tạo nhãn
# # y0 = np.zeros(x0.shape[0])
# # y1 = np.ones(x1.shape[0])

# # # 5. Ghép dữ liệu
# # X = np.concatenate((x0, x1), axis=0)
# # y = np.concatenate((y0, y1))

# # # 6. Thêm cột bias = 1
# # one = np.ones((X.shape[0], 1))
# # X = np.concatenate((X, one), axis=1)
# # 2. Lọc ra số 2 và 3
# x2 = x_all[y_all == '2'][:1000]  # chỉ lấy 1000 mẫu cho nhanh
# x3 = x_all[y_all == '3'][:1000]

# # 3. Tạo nhãn
# y2 = np.zeros(x2.shape[0])  # 2 → 0
# y3 = np.ones(x3.shape[0])   # 3 → 1

# # 4. Ghép dữ liệu
# X = np.concatenate((x2, x3), axis=0)
# y = np.concatenate((y2, y3), axis=0)

# # 5. Thêm cột bias
# one = np.ones((X.shape[0], 1))
# X = np.concatenate((X, one), axis=1)

# # ------------------------
# # Logistic Regression bằng SGD
# # ------------------------

# def sigmoid(s):
#     return 1 / (1 + np.exp(-s))

# def sgd(X, y, theta_init, eta=0.05, gamma=0.9, epochs=50):
#     theta = theta_init.copy()
#     v = np.zeros_like(theta)
#     N = X.shape[0]

#     for epoch in range(epochs):
#         idx = np.random.permutation(N)  # shuffle dữ liệu
#         for i in idx:
#             xi = X[i].reshape(1, -1)
#             yi = y[i]
#             # Dự đoán
#             hi = sigmoid(np.dot(xi, theta.T))
#             # Gradient
#             grad = (hi - yi) * xi
#             # Momentum update
#             v = gamma * v + eta * grad
#             theta = theta - v
#         if epoch % 10 == 0:
#             loss = -np.mean(y*np.log(sigmoid(X.dot(theta.T))) + (1-y)*np.log(1-sigmoid(X.dot(theta.T))))
#             print(f"Epoch {epoch}, Loss = {loss:.4f}")
#     return theta

# # Khởi tạo theta ngẫu nhiên
# theta_init = np.random.randn(1, X.shape[1])

# # Train
# theta = sgd(X, y, theta_init, eta=0.05, gamma=0.9, epochs=50)

# # Lưu ra file
# np.savetxt("theta.txt", theta)
# print("Đã tạo xong theta.txt với shape:", theta.shape)
import numpy as np
from sklearn.datasets import fetch_openml

# 1. Tải dữ liệu MNIST
print("Đang tải MNIST...")
X_all, y_all = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False)

# 2. Lọc ra số 2 và 3
X2 = X_all[y_all == '2']
X3 = X_all[y_all == '3']

y2 = np.zeros(X2.shape[0])  # số 2 -> nhãn 0
y3 = np.ones(X3.shape[0])   # số 3 -> nhãn 1

X = np.concatenate((X2, X3), axis=0)
y = np.concatenate((y2, y3), axis=0)

# 3. Chuẩn hóa về [0,1]
X = X / 255.0

# 4. Thêm cột bias
one = np.ones((X.shape[0], 1))
X = np.concatenate((X, one), axis=1)

# --------------------------
# Logistic Regression
# --------------------------

def sigmoid(s):
    return 1 / (1 + np.exp(-s))

def compute_loss(X, y, theta, lam=0.01):
    h = sigmoid(X.dot(theta.T))
    eps = 1e-8
    loss = -np.mean(y*np.log(h+eps) + (1-y)*np.log(1-h+eps))
    # L2 regularization (bỏ bias)
    loss += (lam/(2*X.shape[0])) * np.sum(theta[:, :-1]**2)
    return loss

def train_logreg(X, y, epochs=30, lr=0.1, lam=0.01, batch_size=128):
    theta = np.random.randn(1, X.shape[1]) * 0.01
    N = X.shape[0]

    for epoch in range(epochs):
        idx = np.random.permutation(N)
        X = X[idx]
        y = y[idx]

        for i in range(0, N, batch_size):
            xb = X[i:i+batch_size]
            yb = y[i:i+batch_size]

            h = sigmoid(xb.dot(theta.T)).ravel()   # (batch,)
            error = (h - yb)                       # (batch,)

            # Gradient: (1, features)
            grad = error @ xb / xb.shape[0]
            grad = grad.reshape(1, -1)

            # L2 regularization (không tính bias)
            grad[:, :-1] += (lam / xb.shape[0]) * theta[:, :-1]

            theta -= lr * grad

        if epoch % 5 == 0:
            loss = compute_loss(X, y, theta, lam)
            print(f"Epoch {epoch}, Loss = {loss:.4f}")

    return theta


# Train
theta = train_logreg(X, y, epochs=50, lr=0.5, lam=0.1)

# Lưu ra file
np.savetxt("theta.txt", theta)
print("Đã lưu theta.txt với shape:", theta.shape)

