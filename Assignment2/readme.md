# install thư viện
- Mở terminal
py -m pip install numpy
py -m pip install scikit-learn
py -m pip install matplotlib
hoặc là
py -m pip install numpy opencv-python scikit-learn joblib matplotlib
// nếu chưa có pip thì cài
py -m ensurepip --upgrade
# file chỉnh màu nếu cần 
- range_detection.py . Chỉnh nếu màu giấy với bút khác màu
# Run
- vào file train_theta.py chạy để xuất hiện file theta.txt
- Vào file train_test2_3.py để run
- để đổi số thì gửi file train theta vào GPT để đổi lại số với chỉnh lại cách nhận dạng ở trong file test2_3
ở đoạn code :
    if rects:
        for rect in rects:
            x, y, w, h = rect
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Cắt và xử lý vùng chứa chữ số (ROI)
            leng = int(max(w, h) * 1.5)
            pt1 = int(y + h // 2 - leng // 2)
            pt2 = int(x + w // 2 - leng // 2)
            
            roi = im_th[max(0, pt1):min(im_th.shape[0], pt1 + leng), 
                        max(0, pt2):min(im_th.shape[1], pt2 + leng)]
            
            if roi.shape[0] > 0 and roi.shape[1] > 0:
                roi = cv2.resize(roi, (28, 28), interpolation=cv2.INTER_AREA)
                
                # Chuẩn bị dữ liệu đầu vào cho mô hình
                number = np.array(roi).reshape(1, 28 * 28)
                number = number.astype('float64') / 255.0
                one = np.ones((number.shape[0], 1))
                number = np.concatenate((number, one), axis=1)

                # Dự đoán
                predict = sigmoid(np.dot(number, theta.T))
                label = 2 if predict[0] < 0.5 else 3

                # Hiển thị kết quả
                cv2.putText(
                    img=frame,
                    text=str(label),
                    org=(x, y - 5),
                    fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=1,
                    color=(0, 255, 255),
                    thickness=2
                )