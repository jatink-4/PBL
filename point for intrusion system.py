import cv2
import json
import numpy as np

points = []

def click_event(event, x, y, flags, param):
    global points
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append([x, y])
        print(f"Point added: {[x, y]}")

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Webcam not accessible")
    exit()

cv2.namedWindow("Click to create polygon")
cv2.setMouseCallback("Click to create polygon", click_event)

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    for p in points:
        cv2.circle(frame, (p[0], p[1]), 5, (0, 0, 255), -1)

    if len(points) > 1:
        cv2.polylines(frame, [np.array(points)], isClosed=False, color=(0, 255, 0), thickness=2)

    cv2.imshow("Click to create polygon", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('s') and len(points) >= 3:
        filename = "polygon.txt"
        with open(filename, "w") as f:
            json.dump(points, f)
        print(f"Polygon saved to {filename}")
        break

    if key == ord('q'):
        print("Quitting without saving.")
        break

cap.release()
cv2.destroyAllWindows()
