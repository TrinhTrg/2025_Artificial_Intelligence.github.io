# Code của thầy test trên image.jpg
# import cv2
# import numpy as np
# import joblib

# theta = np.loadtxt("theta.txt")
# print(theta.shape[0])

# image = cv2.imread("image.jpg")
# image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
# image_gray = cv2.GaussianBlur(image_gray, (5,5), 0)
# _, im_th = cv2.threshold(image_gray, 155, 255, cv2.THRESH_BINARY_INV)

# ctrs, _ = cv2.findContours(im_th.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# rects = [cv2.boundingRect(ctr) for ctr in ctrs]

# def sigmoid(s):
#     return 1/(1 + np.exp(-s))

# for rect in rects:
#     cv2.rectangle(image, (rect[0], rect[1]), (rect[0]+rect[2], rect[1]+rect[3]), (0,255,0), 3)

#     leng = int(rect[3] * 1.6)
#     pt1 = int(rect[1] + rect[3]//2 - leng//2)
#     pt2 = int(rect[0] + rect[2]//2 - leng//2)
#     roi = im_th[pt1:pt1+leng, pt2:pt2+leng]
#     roi = cv2.resize(roi, (28, 28), interpolation=cv2.INTER_AREA)
#     roi = cv2.dilate(roi, (3,3))
#     number = np.array(roi).reshape(1, 28*28)

#     one = np.ones((number.shape[0], 1))
#     number = np.concatenate((number, one), axis=1)

#     predict = sigmoid(np.dot(number, theta.T))

#     cv2.putText(
#         img=image, 
#         text=str(int(predict[0])), 
#         org=(rect[0], rect[1]), 
#         fontFace=cv2.FONT_HERSHEY_SIMPLEX, 
#         fontScale=1.5, 
#         color=(0,255,255), 
#         thickness=2
#     )

# cv2.imshow("image", image)
# cv2.imshow("image_gray", image_gray)
# cv2.imshow("image_threshold", im_th)
# cv2.waitKey(0)
# cv2.destroyAllWindows()
