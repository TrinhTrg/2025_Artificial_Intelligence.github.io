import cv2
import json
from range_detection import setup_trackbars, get_trackbar_values

def main():
    range_filter = "HSV"
    cap = cv2.VideoCapture(0)
    setup_trackbars(range_filter)

    while True:
        _, frame = cap.read()
        frame_to_thresh = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        v1_min, v2_min, v3_min, v1_max, v2_max, v3_max = get_trackbar_values(range_filter)

        thresh = cv2.inRange(frame_to_thresh,
                             (v1_min, v2_min, v3_min),
                             (v1_max, v2_max, v3_max))

        cv2.imshow("Original", frame)
        cv2.imshow("Mask", thresh)

        if cv2.waitKey(1) & 0xFF == ord('s'):
            hsv_range = {
                "lower": [v1_min, v2_min, v3_min],
                "upper": [v1_max, v2_max, v3_max]
            }
            with open("hsv_range.json", "w") as f:
                json.dump(hsv_range, f)
            print("HSV range saved to hsv_range.json")

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
