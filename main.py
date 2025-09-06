
from matplotlib import pyplot as plt
import numpy as np
import cv2
from ultralytics import YOLO

model = YOLO("custombest.pt")  

# Install ultralytics
    # pip install ultralytics

# Install open CV
    # pip install ultralytics opencv-python


# WEBCAM

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

while True:
    ret, frame = cap.read()
    
    if not ret:
        print("Error: Failed to capture frame.")
        break
        
    results = model(frame)
    annotated_frame = results[0].plot()
    cv2.imshow("Drowsiness Detection", annotated_frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# VIDEO
'''
model = YOLO("runs/detect/train2/weights/best.pt")

video = "test/video/1.mp4"
output = "test/video/output.mp4"

cap = cv2.VideoCapture(video)
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

out = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame_width, frame_height))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    annotated_frame = results[0].plot()
    out.write(annotated_frame)

    cv2.imshow("Video Inference", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
'''

#IMAGE
'''
model = YOLO("runs/detect/train2/weights/best.pt")

image_dir = "test/image"
image_names = os.listdir(image_dir) 

for image_name in image_names:

    image_path = os.path.join(image_dir, image_name)
    image = cv2.imread(image_path)

    if image is None:
        print(f"Failed to load {image_path}")
        continue
    results = model(image)

    result_image = results[0].plot()  
    
    plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.show()
'''