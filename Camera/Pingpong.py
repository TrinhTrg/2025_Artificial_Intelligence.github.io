import cv2
import numpy as np
import imutils

cap = cv2.VideoCapture("Pingpong2.mp4")

scoreA = 0
scoreB = 0
last_side = None 

while True:
    ret, frame = cap.read()
    if not ret:
        break

    blur = cv2.GaussianBlur(frame, (11, 11), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    lower = np.array([15, 130, 30])
    upper = np.array([85, 255, 255])

    mask = cv2.inRange(hsv, lower, upper)
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)

    ball_cnts = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ball_cnts = imutils.grab_contours(ball_cnts)

    if len(ball_cnts) > 0:
        c = max(ball_cnts, key=cv2.contourArea)
        ((x, y), radius) = cv2.minEnclosingCircle(c)

        if radius > 10:
            cv2.circle(frame, (int(x), int(y)), int(radius), (0, 0, 255), 2)

            # Xác định bóng đang ở bên nào
            current_side = "A" if x < 900 else "B"

             # bóng qua lưới tính điểm cho bên phát bóng
            if last_side and current_side != last_side:
                if last_side == "A":   # A phát bóng qua B
                    scoreA += 1
                else:                  # B phát bóng qua A
                    scoreB += 1

            last_side = current_side


    cv2.putText(frame, f"Score A: {scoreA}  |  Score B: {scoreB}",
                (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.line(frame, (900, 300), (900, 700), (0, 0, 255), 4)

    cv2.imshow("Ping Pong Tracking", frame)

    if cv2.waitKey(50) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
