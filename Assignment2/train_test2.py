# import cv2
# import numpy as np
# import pytesseract
# from PIL import Image
# import os

# # ------------------------------------------------------------------
# #install pytessseract : py -m pip install opencv-python numpy pytesseract pillow
# # tải Tesseract-OCR
# #Vào link chính thức: https://github.com/UB-Mannheim/tesseract/wiki
# #Tải file .exe(64bit)
# # ------------------------------------------------------------------
# # Ví dụ nếu bạn cài ở ổ C: C:\Program Files\Tesseract-OCR\tesseract.exe
# try:
#     pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe' 
# except Exception as e:
#     print("Lỗi: Không tìm thấy Tesseract. Vui lòng kiểm tra lại đường dẫn trong code.")
#     print("Hãy chắc chắn rằng bạn đã thay đổi đường dẫn mặc định và Tesseract đã được cài đặt.")
#     exit()

# def preprocess_digit_region(roi):
#     """Tiền xử lý vùng ảnh chứa chữ số để cải thiện nhận dạng"""
#     # Chuyển sang ảnh xám
#     gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    
#     # Làm mờ để giảm nhiễu
#     blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
#     # Áp dụng adaptive threshold để làm nổi bật chữ số
#     # Đây là bước quan trọng giúp Tesseract đọc tốt hơn
#     thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
#                                    cv2.THRESH_BINARY_INV, 19, 9)
    
#     return thresh

# def recognize_digit(image_roi):
#     """Nhận dạng chữ số từ vùng ảnh đã cho sử dụng Tesseract OCR"""
#     try:
#         # Tiền xử lý ảnh để tăng độ chính xác
#         processed = preprocess_digit_region(image_roi)
        
#         # Cấu hình Tesseract để chỉ nhận diện chữ số, hoạt động tốt nhất với một ký tự duy nhất
#         custom_config = r'--oem 3 --psm 10 -c tessedit_char_whitelist=0123456789'
        
#         # Nhận dạng chữ số
#         digit = pytesseract.image_to_string(processed, config=custom_config).strip()
        
#         # Chỉ trả về kết quả nếu là một chữ số duy nhất
#         if digit and digit in '0123456789':
#             return digit
#         else:
#             return '?'
#     except Exception as e:
#         # In ra lỗi nếu có vấn đề với Tesseract
#         print(f"Lỗi nhận dạng Tesseract: {e}")
#         return '?'

# def main():
#     # Mở camera
#     cap = cv2.VideoCapture(0)
    
#     if not cap.isOpened():
#         print("Không thể mở camera. Kiểm tra kết nối camera của bạn.")
#         return
    
  
    
#     while True:
#         # Đọc frame từ camera
#         ret, frame = cap.read()
#         if not ret:
#             print("Không thể nhận frame từ camera.")
#             break
        
#         # Tạo bản sao để xử lý
#         processed_frame = frame.copy()
        
#         # Chuyển sang ảnh xám và làm mờ
#         gray = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2GRAY)
#         blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
#         # Phát hiện cạnh bằng Canny
#         edged = cv2.Canny(blurred, 30, 150)
        
#         # Tìm contours
#         contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
#         # Lặp qua các contour tìm được
#         for contour in contours:
#             # Bỏ qua các contour quá nhỏ để tránh nhiễu
#             if cv2.contourArea(contour) < 500:
#                 continue
                
#             # Lấy bounding box (khung chữ nhật bao quanh)
#             (x, y, w, h) = cv2.boundingRect(contour)
            
#             # --- CẢI TIỆN VIỆC LỌC CONTOUR ---
#             # Lọc theo tỷ lệ khung hình và chiều cao để chỉ giữ lại các hình dạng giống chữ số
#             aspect_ratio = w / float(h)
#             if 0.1 < aspect_ratio < 1.2 and h > 30:
                
#                 # Vẽ bounding box màu đỏ
#                 cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                
#                 # Trích xuất vùng chứa chữ số (thêm một chút padding để không bị cắt mất rìa)
#                 padding = 15
#                 roi = processed_frame[max(0, y - padding):min(frame.shape[0], y + h + padding), 
#                                       max(0, x - padding):min(frame.shape[1], x + w + padding)]
                
#                 # Chỉ xử lý nếu vùng ROI hợp lệ
#                 if roi.size > 0:
                
#                     digit = recognize_digit(roi)
                    
                   
#                     cv2.putText(frame, digit, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 
#                                 1.2, (255, 0, 0), 2, cv2.LINE_AA)
        
#         cv2.imshow('', frame)
        
#         key = cv2.waitKey(1) & 0xFF
#         if key == ord('q'):  
#             break
#         elif key == ord('s'):  
#             cv2.imwrite("digit_capture.jpg", frame)
#             print("")
    

#     cap.release()
#     cv2.destroyAllWindows()

# if __name__ == "__main__":
#     main()
        