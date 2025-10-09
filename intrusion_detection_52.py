import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import threading
import cv2
import numpy as np
from ultralytics import YOLO

polygon_points = []
running = False
model = YOLO("yolov8n.pt")  # Make sure yolov8n.pt is available!

def on_canvas_click(event):
    polygon_points.append((event.x, event.y))
    draw_polygon()

def draw_polygon():
    canvas.delete("polygon")
    if len(polygon_points) > 1:
        canvas.create_line(*[coord for point in polygon_points for coord in point], fill="yellow", width=3, tags="polygon")
    for x, y in polygon_points:
        canvas.create_oval(x-4, y-4, x+4, y+4, fill="red", tags="polygon")

def finish_polygon():
    if len(polygon_points) > 2:
        canvas.create_polygon(*[coord for point in polygon_points for coord in point], outline="green", fill="", width=3, tags="polygon")

def clear_polygon():
    polygon_points.clear()
    canvas.delete("polygon")

def start_detection():
    global running
    running = True
    status_label.config(text="Monitoring")
    threading.Thread(target=run_video, daemon=True).start()

def stop_detection():
    global running
    running = False
    status_label.config(text="Stopped")

def run_video():
    cap = cv2.VideoCapture(0)
    while running:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (800, 400))
        intrusion = False
        display = frame.copy()
        if len(polygon_points) > 2:
            poly_np = np.array(polygon_points, np.int32)
            results = model(frame)
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    class_id = int(box.cls[0])
                    label = r.names[class_id]
                    if label == "person" and conf > 0.4:
                        cx, cy = (x1+x2)//2, (y1+y2)//2
                        if cv2.pointPolygonTest(poly_np, (cx,cy), False) >= 0:
                            cv2.rectangle(display, (x1, y1), (x2, y2), (255,0,0), 2)
                            cv2.circle(display, (cx, cy), 6, (255,0,0), -1)
                            intrusion = True
                        else:
                            cv2.rectangle(display, (x1, y1), (x2, y2), (0,255,0), 2)
                            cv2.circle(display, (cx, cy), 6, (0,255,0), -1)
            cv2.polylines(display, [poly_np], isClosed=True, color=(0,255,255), thickness=2)
        status_label.config(text="Intrusion Detected!" if intrusion else "Monitoring")
        disp_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        imgtk = ImageTk.PhotoImage(image=Image.fromarray(disp_rgb))
        canvas.create_image(0, 0, anchor=tk.NW, image=imgtk)
        canvas.imgtk = imgtk
        canvas.update()
    cap.release()

root = tk.Tk()
root.title("Intrusion Detection System")
canvas = tk.Canvas(root, bg="black", width=800, height=400)
canvas.pack(pady=10)
canvas.bind("<Button-1>", on_canvas_click)
controls = ttk.Frame(root)
controls.pack(pady=20)
start_btn = ttk.Button(controls, text="Start Detection", command=start_detection)
start_btn.pack(side=tk.LEFT, padx=10)
stop_btn = ttk.Button(controls, text="Stop Detection", command=stop_detection)
stop_btn.pack(side=tk.LEFT, padx=10)
finish_btn = ttk.Button(controls, text="Finish Polygon", command=finish_polygon)
finish_btn.pack(side=tk.LEFT, padx=10)
clear_btn = ttk.Button(controls, text="Clear Polygon", command=clear_polygon)
clear_btn.pack(side=tk.LEFT, padx=10)
polygon_name_var = tk.StringVar()
polygon_entry = ttk.Entry(controls, textvariable=polygon_name_var, width=20)
polygon_entry.pack(side=tk.LEFT, padx=10)
polygon_entry.insert(0, "Polygon name")
status_label = ttk.Label(root, text="Stopped", font=("Arial", 16))
status_label.pack(pady=10)

root.mainloop()
