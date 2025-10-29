import cv2
import numpy as np

# Load ma trận theta đã train từ file
try:
    theta = np.loadtxt("theta.txt")
    if theta.ndim == 1:
        theta = theta.reshape(1, -1)
    if theta.shape[1] != 785:
        print("Lỗi: Kích thước của theta.txt không chính xác.")
        exit()
except IOError:
    print("Lỗi: Không tìm thấy file theta.txt. Vui lòng chạy train_theta.py trước.")
    exit()

def sigmoid(s):
    s = np.clip(s, -500, 500)
    return 1 / (1 + np.exp(-s))

# Mở camera
cap = cv2.VideoCapture(0)

# Giới hạn màu trắng trong không gian HSV
lower_white = np.array([40, 25, 20])
upper_white = np.array([225, 228, 158])

# Kernel morphology
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ===== Lọc giấy trắng bằng HSV + morphology =====
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask_white = cv2.inRange(hsv, lower_white, upper_white)
    mask_white = cv2.morphologyEx(mask_white, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask_white = cv2.morphologyEx(mask_white, cv2.MORPH_OPEN, kernel, iterations=1)
    mask_white = cv2.dilate(mask_white, None, iterations=1)
    isolated_paper = cv2.bitwise_and(frame, frame, mask=mask_white)

    # Chuyển sang gray + threshold
    gray = cv2.cvtColor(isolated_paper, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    im_th = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 2
    )

    # Kết hợp mask để chắc chắn chỉ xét vùng giấy
    im_th = cv2.bitwise_and(im_th, im_th, mask=mask_white)

    # Tìm contour
    ctrs, _ = cv2.findContours(im_th.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rects = [cv2.boundingRect(ctr) for ctr in ctrs]

    # Lọc contour
    min_area = 100
    max_area = 10000
    rects = [r for r in rects if min_area < r[2] * r[3] < max_area]
    rects = sorted(rects, key=lambda r: r[0])  # trái → phải

    if rects:
        for rect in rects:
            x, y, w, h = rect
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            leng = int(max(w, h) * 1.5)
            pt1 = int(y + h // 2 - leng // 2)
            pt2 = int(x + w // 2 - leng // 2)

            roi = im_th[max(0, pt1):min(im_th.shape[0], pt1 + leng),
                        max(0, pt2):min(im_th.shape[1], pt2 + leng)]

            if roi.shape[0] > 0 and roi.shape[1] > 0:
                roi = cv2.resize(roi, (28, 28), interpolation=cv2.INTER_AREA)
                number = np.array(roi).reshape(1, 28 * 28)
                number = number.astype('float64') / 255.0
                one = np.ones((number.shape[0], 1))
                number = np.concatenate((number, one), axis=1)

                # Dự đoán
                predict = sigmoid(np.dot(number, theta.T))
                prob = float(predict[0])

                # Ngưỡng tin cậy
                if prob > 0.7:
                    label = "3"
                elif prob < 0.3:
                    label = "2"
                else:
                    continue  # bỏ qua nếu không chắc chắn

                cv2.putText(frame, label, (x, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 1,
                            (0, 255, 255), 2)

    # Hiển thị
    cv2.imshow("Nhan dang chu so", frame)
    cv2.imshow("Threshold", im_th)
    cv2.imshow("Isolated Paper", isolated_paper)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC thoát
        break

cap.release()
cv2.destroyAllWindows()
