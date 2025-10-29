from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Dense
from tensorflow.keras.utils import to_categorical

# 1. Load dữ liệu MNIST
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# 2. Chuẩn hóa dữ liệu
x_train = x_train / 255.0
x_test = x_test / 255.0

# 3. One-hot encode nhãn
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# 4. Xây dựng model đơn giản
model = Sequential([
    Flatten(input_shape=(28,28)),   # chuyển 28x28 thành 784
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')
])

# 5. Compile model
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# 6. Huấn luyện model
model.fit(x_train, y_train, epochs=5, batch_size=32, validation_data=(x_test, y_test))

# 7. Lưu model ra file
model.save("mnist_model.h5")
print("Model MNIST đã được lưu thành công: mnist_model.h5")
