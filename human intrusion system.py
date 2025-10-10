import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import threading, cv2, numpy as np, winsound
from ultralytics import YOLO

polygon_points = []
running = False
model = YOLO("yolov8n.pt")  # Make sure model file is in the folder

# ---------- Polygon Drawing ----------
def on_click(event):
    polygon_points.append((event.x, event.y))
    draw_polygon()

def draw_polygon():
    canvas.delete("poly")
    if len(polygon_points) > 1:
        canvas.create_line(*[c for p in polygon_points for c in p], fill="yellow", width=3, tags="poly")
    for x, y in polygon_points:
        canvas.create_oval(x-4, y-4, x+4, y+4, fill="red", tags="poly")

def finish_polygon():
    if len(polygon_points) > 2:
        canvas.create_polygon(*[c for p in polygon_points for c in p],
                              outline="green", fill="", width=3, tags="poly")

def clear_polygon():
    polygon_points.clear()
    canvas.delete("poly")

# ---------- Detection Controls ----------
def start_detection():
    global running
    running = True
    status_label.config(text="Monitoring", foreground="green")
    threading.Thread(target=run_video, daemon=True).start()

def stop_detection():
    global running
    running = False
    status_label.config(text="Stopped", foreground="black")

# ---------- Video + YOLO Processing ----------
def run_video():
    cap = cv2.VideoCapture(0)
    while running:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.resize(frame, (800, 400))
        display = frame.copy()
        intrusion = False

        if len(polygon_points) > 2:
            poly = np.array(polygon_points, np.int32)
            results = model(frame)
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf, cls = float(box.conf[0]), int(box.cls[0])
                    if r.names[cls] == "person" and conf > 0.4:
                        cx, cy = (x1+x2)//2, (y1+y2)//2
                        inside = cv2.pointPolygonTest(poly, (cx, cy), False) >= 0
                        color = (0, 0, 255) if inside else (0, 255, 0)
                        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                        cv2.circle(display, (cx, cy), 5, color, -1)
                        if inside: intrusion = True
            cv2.polylines(display, [poly], True, (0, 255, 255), 2)

        if intrusion:
            status_label.config(text="⚠ Intrusion Detected!", foreground="red")
            winsound.Beep(1000, 300)
        else:
            status_label.config(text="Monitoring", foreground="green")

        img = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        imgtk = ImageTk.PhotoImage(Image.fromarray(img))
        canvas.create_image(0, 0, anchor=tk.NW, image=imgtk)
        canvas.imgtk = imgtk
        canvas.update()

    cap.release()

# ---------- UI Setup ----------
root = tk.Tk()
root.title("Intrusion Detection System")

canvas = tk.Canvas(root, bg="black", width=800, height=400)
canvas.pack(pady=10)
canvas.bind("<Button-1>", on_click)

controls = ttk.Frame(root)
controls.pack(pady=10)

ttk.Button(controls, text="Start", command=start_detection).pack(side=tk.LEFT, padx=5)
ttk.Button(controls, text="Stop", command=stop_detection).pack(side=tk.LEFT, padx=5)
ttk.Button(controls, text="Finish", command=finish_polygon).pack(side=tk.LEFT, padx=5)
ttk.Button(controls, text="Clear", command=clear_polygon).pack(side=tk.LEFT, padx=5)

status_label = ttk.Label(root, text="Stopped", font=("Arial", 15))
status_label.pack(pady=10)

root.mainloop()
