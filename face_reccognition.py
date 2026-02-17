import cv2
from fer.fer import FER
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import cv2

MIN_FACE_AREA = 120 * 120  # tune this

# Input Image
input_image = cv2.imread("happy.jpg") 
emotion_detector = FER() 

# Output image's information
faces = emotion_detector.detect_emotions(input_image)

for face in faces:
    x, y, w, h = face["box"]
    if w * h >= MIN_FACE_AREA:
        cv2.rectangle(input_image, (x, y), (x+w, y+h), (255,0,0), 2)

cv2.imshow("detections", input_image)
cv2.waitKey(0)