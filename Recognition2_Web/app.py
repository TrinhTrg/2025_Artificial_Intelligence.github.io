# from flask import Flask, render_template, request
# import base64

# app = Flask(__name__)

# @app.route('/')
# def index():
#     return render_template('index.html')

# @app.route('/recognize', methods=['POST'])
# def recognize():
#     if request.method == 'POST':
#         print('Receive image and predict what it is')
#         data = request.get_json()
#         imageBase64 = data['image']
#         imgBytes = base64.b64decode(imageBase64)

#         with open("tem.jpg", "wb") as temp:
#             temp.write(imgBytes)
        
#         return {"message": "Image received and saved!"}, 200

# if __name__ == "__main__":
#     print("Starting Flask server at http://127.0.0.1:5000/")
#     app.run(debug=True)
from flask import Flask, render_template, request, jsonify
import base64
import numpy as np
from PIL import Image
import io
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load model MNIST đã huấn luyện (bạn cần chuẩn bị model h5)
model = load_model("mnist_model.h5")

@app.route('/')
def index():
    
    return render_template('index.html')

@app.route('/recognize', methods=['POST'])
def recognize():
    data = request.get_json()
    imageBase64 = data['image']
    img_bytes = base64.b64decode(imageBase64)

    # Mở ảnh và chuyển sang grayscale, resize 28x28
    img = Image.open(io.BytesIO(img_bytes)).convert('L')
    img = img.resize((28, 28))

    # Chuyển sang numpy, chuẩn hóa
    img_array = np.array(img) / 255.0
    img_array = 1 - img_array  # đảo màu vì MNIST nền đen, số trắng
    img_array = img_array.reshape(1, 28, 28, 1)

    # Dự đoán
    preds = model.predict(img_array)
    pred_class = int(np.argmax(preds))

    # Chỉ trả về số dự đoán
    return jsonify({"prediction": pred_class})

if __name__ == "__main__":
    app.run(debug=True)
