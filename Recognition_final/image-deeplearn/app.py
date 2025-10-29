import cv2
import numpy as np
import matplotlib.pyplot as plt

try:
    original_image = cv2.imread('c:/users/user/Downloads/anhmeo.jpg')
    if original_image is None:
        raise FileNotFoundError("Không tìm thấy file ảnh hoặc file bị lỗi. Hãy chắc chắn tên file và đường dẫn là chính xác.")
    
    # Chuyển từ BGR (OpenCV) sang RGB (Matplotlib)
    original_image_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)

except FileNotFoundError as e:
    print(e)
    exit()

gray_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)

sobel_x = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]])

sobel_y = np.array([[-1, -2, -1],
                    [ 0,  0,  0],
                    [ 1,  2,  1]])

sobel_x_image = cv2.filter2D(src=gray_image, ddepth=cv2.CV_64F, kernel=sobel_x)
sobel_y_image = cv2.filter2D(src=gray_image, ddepth=cv2.CV_64F, kernel=sobel_y)
sobel_combined = np.sqrt(sobel_x_image**2 + sobel_y_image**2)
sobel_combined = np.uint8(255 * sobel_combined / np.max(sobel_combined))

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(original_image_rgb)
plt.title('Ảnh Gốc (Original Image)')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(sobel_combined, cmap='gray')
plt.title('Biên Cạnh - Phương Pháp Sobel')
plt.axis('off')

plt.tight_layout()
plt.show()
