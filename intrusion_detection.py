import cv2
import numpy as np
from tkinter import messagebox, Tk, Label, Button, IntVar, Frame, ttk, filedialog
from PIL import Image, ImageTk
from ultralytics import YOLO
from datetime import datetime
import threading

# Globals
running = False
intrusion_detected = set()   # stores centroid tuples that were logged
polygon_file_path = None

# Load polygon coordinates (expects a single line like: np.array([[x1,y1],[x2,y2],...]))
def load_polygon_coordinates(file_path):
    try:
        with open(file_path, 'r') as f:
            line = f.readline().strip()
            coords = eval(line)
            if isinstance(coords, np.ndarray):
                return coords
            # allow plain Python list as well
            if isinstance(coords, (list, tuple, np.ndarray)):
                return np.array(coords)
            raise ValueError("File does not contain a valid array/list of points.")
    except Exception as e:
        print(f"Error reading polygon coordinates: {e}")
        return None

# Logging to Treeview
def log_intrusion(obj_id, position, date_time_info):
    intrusion_list.insert("", "end", values=(obj_id, position, date_time_info))
    intrusion_count.set(len(intrusion_detected))

# GUI helper: choose polygon file
def choose_polygon_txt_file():
    global polygon_file_path
    path = filedialog.askopenfilename(
        title="Select Polygon TXT File",
        filetypes=(("TXT Files", "*.txt"), ("All Files", "*.*"))
    )
    if path:
        polygon_file_path = path

# Start / Stop
def start_intrusion_detection():
    global running
    if running:
        return
    running = True
    threading.Thread(target=intrusion_detection, daemon=True).start()

def stop_intrusion_detection():
    global running
    running = False

# Main intrusion detection loop (webcam)
def intrusion_detection():
    global running, intrusion_detected, polygon_file_path

    if polygon_file_path is None:
        messagebox.showerror("Error", "Please choose a polygon coordinate txt file first.")
        return

    polygon_coordinates = load_polygon_coordinates(polygon_file_path)
    if polygon_coordinates is None or len(polygon_coordinates) < 3:
        messagebox.showerror("Error", "Invalid polygon coordinates. Provide at least 3 points.")
        return

    # Initialize webcam and model
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        messagebox.showerror("Error", "Webcam not accessible.")
        return

    model = YOLO('yolov8n.pt')  # will download model if missing
    classnames = model.names  # dict-like or list

    intrusion_detected = set()  # reset for session

    # original frame size to scale polygon correctly
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    # convert polygon coords (assume they were made for original size or arbitrary; we scale to display)
    region_points = polygon_coordinates.astype(np.int32)

    # Cooldown map to avoid logging same centroid every frame (centroid -> last_log_time)
    last_log_time = {}
    LOG_COOLDOWN_SECONDS = 2.0

    while running:
        ret, frame = cap.read()
        if not ret:
            break

        # Display size for GUI
        display_w, display_h = 800, 450
        frame_disp = cv2.resize(frame, (display_w, display_h))

        # scale polygon to display size
        scale_x = display_w / orig_w
        scale_y = display_h / orig_h
        scaled_poly = np.array([[int(p[0] * scale_x), int(p[1] * scale_y)] for p in region_points], np.int32)

        # Run YOLO (stream=1 yields generator-like results; model(frame) returns list-like)
        results = model(frame_disp, stream=1)

        intrusion_now = False  # becomes True if any person centroid inside polygon this frame

        # Collect detected person centroids
        person_centroids = []

        for info in results:
            boxes = getattr(info, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                # get coordinates, confidence and class
                try:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                except Exception:
                    vals = box.xyxy
                    if vals is None or len(vals) == 0:
                        continue
                    x1, y1, x2, y2 = map(int, vals[0])
                conf = float(box.conf[0]) if hasattr(box, "conf") else 0.0
                cls = int(box.cls[0]) if hasattr(box, "cls") else -1
                label = classnames[cls] if cls in classnames else (classnames.get(cls) if isinstance(classnames, dict) else str(cls))

                # filter for person class
                if (str(label).lower() != "person") or conf < 0.4:
                    continue

                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                person_centroids.append(((x1, y1, x2, y2), (cx, cy)))

        # Check each person centroid against polygon
        for bbox, (cx, cy) in person_centroids:
            inside = cv2.pointPolygonTest(scaled_poly, (cx, cy), False) >= 0
            if inside:
                intrusion_now = True
                # use rounded centroid as simple key
                key = (int(cx/5)*5, int(cy/5)*5)  # quantize a bit to group same object across frames
                now = datetime.now()
                last = last_log_time.get(key)
                if last is None or (now - last).total_seconds() > LOG_COOLDOWN_SECONDS:
                    last_log_time[key] = now
                    intrusion_detected.add(key)
                    log_intrusion(key, (cx, cy), now.strftime("%Y-%m-%d %H:%M:%S"))
            # draw person box (red if inside, green otherwise)
            x1, y1, x2, y2 = bbox
            color = (0,0,255) if inside else (0,255,0)
            cv2.rectangle(frame_disp, (x1, y1), (x2, y2), color, 2)
            cv2.circle(frame_disp, (cx, cy), 3, color, -1)

        # Draw polygon: if intrusion_now -> fill red overlay + red border; else cyan border
        overlay = frame_disp.copy()
        if intrusion_now:
            cv2.fillPoly(overlay, [scaled_poly], color=(0,0,255))  # red fill
            alpha = 0.25
            cv2.addWeighted(overlay, alpha, frame_disp, 1 - alpha, 0, frame_disp)
            cv2.polylines(frame_disp, [scaled_poly], isClosed=True, color=(0,0,255), thickness=2)
            cv2.putText(frame_disp, "Status: Intrusion Detected", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
        else:
            cv2.polylines(frame_disp, [scaled_poly], isClosed=True, color=(0,255,255), thickness=2)
            cv2.putText(frame_disp, "Status: Monitoring", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        # Show frame in Tkinter
        frame_rgb = cv2.cvtColor(frame_disp, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        try:
            imgtk = ImageTk.PhotoImage(image=img)
            video_label.imgtk = imgtk
            video_label.configure(image=imgtk)
            root.update()
        except Exception:
            pass

    cap.release()
    cv2.destroyAllWindows()


# --- GUI setup ---
root = Tk()
root.title("Intrusion Detection (Webcam)")
root.geometry("1024x600")

video_label = Label(root, bg="black")
video_label.pack(fill="both", expand=True, padx=10, pady=10)

intrusion_count = IntVar(value=0)
count_frame = Frame(root, bg="black")
count_frame.pack(pady=5)
Label(count_frame, text="Intrusions Detected:", font=("Arial", 14), bg="black", fg="white").pack(side="left", padx=5)
Label(count_frame, textvariable=intrusion_count, font=("Arial", 14), bg="black", fg="red").pack(side="left")

columns = ("Object ID", "Position", "Date & Time")
intrusion_list = ttk.Treeview(root, columns=columns, show="headings", height=8)
for c in columns:
    intrusion_list.heading(c, text=c)
intrusion_list.pack(fill="both", expand=True, padx=10, pady=10)

button_frame = Frame(root)
button_frame.pack(fill="x", pady=5)
Button(button_frame, text="Choose Polygon File", command=choose_polygon_txt_file, font=("Arial", 12), bg="blue", fg="white").pack(side="left", padx=6)
Button(button_frame, text="Start", command=start_intrusion_detection, font=("Arial", 12), bg="green", fg="white").pack(side="left", padx=6)
Button(button_frame, text="Stop", command=stop_intrusion_detection, font=("Arial", 12), bg="red", fg="white").pack(side="left", padx=6)

root.mainloop()
