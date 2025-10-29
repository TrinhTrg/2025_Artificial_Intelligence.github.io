import cv2
import numpy as np
import imutils

# Mở camera
cap = cv2.VideoCapture(0)

# Tạo canvas để vẽ
canvas = None
prev_center = None  # lưu điểm trước đó

# HSV range (chỉnh theo object của bạn)
lower = np.array([0,175,149])
upper = np.array([226,255,255])

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # lật ngược để dễ vẽ
    if canvas is None:
        canvas = np.zeros_like(frame)

    blur = cv2.GaussianBlur(frame, (11, 11), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    # Mask cho object
    mask = cv2.inRange(hsv, lower, upper)
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)

    cnts = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)

    center = None
    if len(cnts) > 0:
        c = max(cnts, key=cv2.contourArea)
        ((x, y), radius) = cv2.minEnclosingCircle(c)

        if radius > 10:
            center = (int(x), int(y))

            # Nếu có điểm trước đó thì nối thành đường
            if prev_center is not None:
                cv2.line(canvas, prev_center, center, (0, 0, 255), 5)

            prev_center = center

            # Vẽ đường tròn tracking trên frame chính
            cv2.circle(frame, (int(x), int(y)), int(radius), (0, 255, 0), 2)
    else:
        prev_center = None  # mất object thì reset

    # Kết hợp frame + canvas
    output = cv2.add(frame, canvas)

    cv2.imshow("Air Drawing", output)
    cv2.imshow("Mask", mask)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("c"):   # nhấn 'c' để clear canvas
        canvas = np.zeros_like(frame)
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
