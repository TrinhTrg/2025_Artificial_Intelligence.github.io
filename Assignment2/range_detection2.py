import cv2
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

        print("Lower: ({},{},{}) Upper: ({},{},{})".format(v1_min, v2_min, v3_min, v1_max, v2_max, v3_max))

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
