from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import pytesseract
from PIL import Image
import base64
import io
import os
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# === CẤU HÌNH TESSERACT OCR ===
# Bỏ comment dòng phù hợp với hệ điều hành của bạn và CHỈNH ĐÚNG ĐƯỜNG DẪN
# For Windows:
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# For Linux/Mac (kiểm tra đường dẫn bằng lệnh 'which tesseract' trong terminal):
# pytesseract.pytesseract.tesseract_cmd = '/usr/bin/tesseract'

# === KHỞI TẠO FLASK APP ===
app = Flask(__name__)
CORS(app)

# === KHỞI TẠO MÔ HÌNH MACHINE LEARNING ===
class BinaryClassifier:
    """Bộ phân loại nhị phân đơn giản từ scratch"""
    def __init__(self):
        self.weights = None
        self.bias = None
    
    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -250, 250)))
    
    def fit(self, X, y, target_digit, learning_rate=0.01, epochs=1000):
        # Chuẩn bị dữ liệu nhị phân
        y_binary = (y == target_digit).astype(int)
        
        # Khởi tạo weights và bias
        n_features = X.shape[1]
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        # Gradient descent
        m = len(X)
        for epoch in range(epochs):
            # Forward propagation
            linear_model = np.dot(X, self.weights) + self.bias
            predictions = self.sigmoid(linear_model)
            
            # Tính gradients
            dw = (1/m) * np.dot(X.T, (predictions - y_binary))
            db = (1/m) * np.sum(predictions - y_binary)
            
            # Cập nhật parameters
            self.weights -= learning_rate * dw
            self.bias -= learning_rate * db
    
    def predict(self, X, threshold=0.5):
        linear_model = np.dot(X, self.weights) + self.bias
        predictions = self.sigmoid(linear_model)
        return (predictions >= threshold).astype(int)

# Tải dữ liệu MNIST digits
digits = load_digits()
X, y = digits.data, digits.target

# Chuẩn hóa dữ liệu
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Huấn luyện Logistic Regression
logistic_model = LogisticRegression(max_iter=1000, random_state=42)
logistic_model.fit(X_scaled, y)

# Huấn luyện Binary Classifiers cho mỗi số
binary_classifiers = {}
for digit in range(10):
    classifier = BinaryClassifier()
    classifier.fit(X_scaled, y, digit, learning_rate=0.1, epochs=2000)
    binary_classifiers[digit] = classifier

print("Tất cả mô hình đã được huấn luyện xong!")

# === LẤY LẠI CÁC HÀM XỬ LÝ ẢNH TỪ CODE CỦA BẠN ===
def preprocess_for_recognition(img):
    """Tiền xử lý ảnh để cải thiện nhận dạng"""
    # Chuyển sang ảnh xám
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Resize về kích thước 8x8 như MNIST
    resized = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA)
    
    # Đảo ngược màu (chữ trắng trên nền đen -> chữ đen trên nền trắng)
    inverted = 255 - resized
    
    # Chuẩn hóa giá trị pixel
    normalized = inverted / 16.0  # MNIST sử dụng giá trị 0-16
    
    return normalized.flatten()

def preprocess_for_tesseract(img):
    """Tiền xử lý ảnh cho Tesseract OCR"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    padded_thresh = cv2.copyMakeBorder(thresh, 15, 15, 15, 15, cv2.BORDER_CONSTANT, value=[0,0,0])
    return padded_thresh

def recognize_with_tesseract(image_roi):
    """Nhận dạng chữ số sử dụng Tesseract OCR"""
    try:
        processed = preprocess_for_tesseract(image_roi)
        custom_config = r'--oem 3 --psm 10 -c tessedit_char_whitelist=0123456789'
        digit = pytesseract.image_to_string(processed, config=custom_config).strip()
        return digit if digit and digit in '0123456789' else '?'
    except Exception as e:
        print(f"Lỗi Tesseract: {e}")
        return '?'

    def recognize_with_binary_classifier(image_roi, target_digit):
        """Nhận dạng sử dụng binary classifier từ scratch (tạm thời luôn trả về 1 để test UI)"""
        try:
            return '1'
        except Exception as e:
            print(f"Lỗi Binary Classifier: {e}")
            return '?'
    """Nhận dạng sử dụng binary classifier từ scratch"""


def recognize_with_logistic_regression(image_roi):
    """Nhận dạng sử dụng Logistic Regression"""
    try:
        features = preprocess_for_recognition(image_roi)
        features_scaled = scaler.transform([features])
        prediction = logistic_model.predict(features_scaled)[0]
        return str(prediction)
    except Exception as e:
        print(f"Lỗi Logistic Regression: {e}")
        return '?'

# === TẠO API ENDPOINTS ===
@app.route('/recognize', methods=['POST'])
def handle_recognition():
    """Endpoint mặc định sử dụng Tesseract"""
    return recognize_with_method('tesseract')

@app.route('/recognize/binary', methods=['POST'])
def handle_binary_recognition():
    """Endpoint cho binary classification (luôn nhận dạng số 1)"""
    return recognize_with_method('binary', 1)


@app.route('/recognize/logistic', methods=['POST'])
def handle_logistic_recognition():
    """Endpoint cho logistic regression"""
    return recognize_with_method('logistic')

@app.route('/recognize/cnn', methods=['POST'])
def handle_cnn_recognition():
    """Endpoint cho CNN (sử dụng Tesseract tạm thời)"""
    return recognize_with_method('tesseract')

def recognize_with_method(method, target_digit=None):
    """Xử lý nhận dạng với phương pháp được chỉ định"""
    data = request.get_json()
    image_data_url = data['imageData']
    
    try:
        header, encoded = image_data_url.split(",", 1)
        image_bytes = base64.b64decode(encoded)
        nparr = np.frombuffer(image_bytes, np.uint8)
        img_np = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img_np.shape[2] == 4:
            white_background = np.ones_like(img_np, dtype=np.uint8) * 255
            alpha_channel = img_np[:, :, 3]
            alpha_factor = alpha_channel[:, :, np.newaxis].astype(np.float32) / 255.0
            img_np = white_background * (1 - alpha_factor) + img_np[:, :, :3] * alpha_factor
            img_np = img_np.astype(np.uint8)

        # Chọn phương pháp nhận dạng
        if method == 'binary':
            digit = '1'  # Ép luôn là 1
        elif method == 'logistic':
            digit = recognize_with_logistic_regression(img_np)
        else:
            digit = recognize_with_tesseract(img_np)

        
        return jsonify({
            'digit': digit,
            'method': method,
            'target_digit': target_digit
        })
        
    except Exception as e:
        print(f"Lỗi xử lý ảnh: {e}")
        return jsonify({'digit': '?', 'error': str(e)})

# === CHẠY SERVER ===
if __name__ == "__main__":
    app.run(debug=True, port=5001)