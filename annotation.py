import os
import cv2
import glob

# =====================================================================
# CONFIGURATION & DIRECTORIES
# =====================================================================
OUTPUT_IMAGE_DIR = "dataset_v2/images"
OUTPUT_LABEL_DIR = "dataset_v2/labels"

os.makedirs(OUTPUT_IMAGE_DIR, exist_ok=True)
os.makedirs(OUTPUT_LABEL_DIR, exist_ok=True)

# 3 Hardware-Only Classes
CLASSES = {
    0: {"name": "display", "color": (255, 180, 0), "key": "a"},  # Cyan / Blue
    1: {"name": "segment", "color": (0, 255, 0),   "key": "s"},  # Green
    2: {"name": "dot",     "color": (0, 255, 255), "key": "d"},  # Yellow
}

# =====================================================================
# GLOBAL STATE VARIABLES
# =====================================================================
drawing = False
ix, iy = -1, -1
temp_box = None
current_boxes = []
is_frozen = False
frozen_frame = None

def mouse_callback(event, x, y, flags, param):
    global ix, iy, drawing, temp_box, is_frozen

    if not is_frozen:
        return # Only allow drawing when the frame is frozen

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
        temp_box = None

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            temp_box = (min(ix, x), min(iy, y), max(ix, x), max(iy, y))

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        x_min, x_max = min(ix, x), max(ix, x)
        y_min, y_max = min(iy, y), max(iy, y)

        # Minimum size requirement to prevent accidental clicks
        if (x_max - x_min) > 4 and (y_max - y_min) > 4:
            temp_box = (x_min, y_min, x_max, y_max)
        else:
            temp_box = None

# =====================================================================
# HELPER FUNCTIONS
# =====================================================================
def get_next_filename():
    """Finds the highest numbered frame in dataset_v2 and returns the next available name."""
    existing_files = glob.glob(os.path.join(OUTPUT_IMAGE_DIR, "live_cap_*.jpg"))
    if not existing_files:
        return "live_cap_0000"
    
    nums = []
    for f in existing_files:
        try:
            # Extract number from "live_cap_0042.jpg"
            basename = os.path.basename(f)
            num_str = basename.replace("live_cap_", "").replace(".jpg", "")
            nums.append(int(num_str))
        except ValueError:
            pass
            
    next_num = max(nums) + 1 if nums else 0
    return f"live_cap_{next_num:04d}"

def save_annotation(img, boxes, base_name):
    """Saves the image and YOLO formatted label file."""
    h, w, _ = img.shape
    img_path = os.path.join(OUTPUT_IMAGE_DIR, f"{base_name}.jpg")
    txt_path = os.path.join(OUTPUT_LABEL_DIR, f"{base_name}.txt")

    # Save Image
    cv2.imwrite(img_path, img)

    # Save YOLO coords
    with open(txt_path, "w") as f:
        for cid, x1, y1, x2, y2 in boxes:
            cx = ((x1 + x2) / 2.0) / w
            cy = ((y1 + y2) / 2.0) / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            f.write(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
            
    print(f"[SAVED] {base_name}.jpg with {len(boxes)} boxes.")

# =====================================================================
# MAIN LOOP
# =====================================================================
def main():
    global temp_box, current_boxes, is_frozen, frozen_frame

    # 1. Start Camera using EXACT settings from camera_loop.py
    print("Initializing Camera...")
    cap = cv2.VideoCapture("/dev/video2", cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 15)
    
    # Uncomment the line below if you used this in your Pi to fix the glare!
    # cap.set(cv2.CAP_PROP_EXPOSURE, -5)

    if not cap.isOpened():
        print("[ERROR] Could not open /dev/video2. Check connection or change index.")
        return

    # 2. Setup Large Display Window
    cv2.namedWindow("Live Annotator", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Live Annotator", 1280, 960)
    cv2.setMouseCallback("Live Annotator", mouse_callback)

    print("\n=======================================================")
    print("            LIVE CAMERA ANNOTATOR                      ")
    print("=======================================================")
    print(" [LIVE MODE]                                           ")
    print("      [SPACE] : Freeze camera and start labeling       ")
    print("          'q' : Quit                                   ")
    print("-------------------------------------------------------")
    print(" [FROZEN/LABELING MODE]                                ")
    print(" [Mouse Drag] : Draw Bounding Box                      ")
    print("          'a' : Assign as 'display' (Whole Housing)    ")
    print("          's' : Assign as 'segment' (Single Digit Slot)")
    print("          'd' : Assign as 'dot'     (Decimal Dot)      ")
    print("      [ENTER] : Save to dataset_v2 & return to live    ")
    print("          'c' : Clear boxes                            ")
    print("        [ESC] : Cancel (Don't save) & return to live   ")
    print("=======================================================\n")

    while True:
        if not is_frozen:
            # --- LIVE FEED MODE ---
            ret, frame = cap.read()
            if not ret:
                print("Camera failed to grab frame.")
                break
                
            display = frame.copy()
            cv2.putText(display, "LIVE FEED - Press SPACE to Capture & Label", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display, "Press 'q' to quit", (10, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            cv2.imshow("Live Annotator", display)
            
            key = cv2.waitKey(1) & 0xFF
            if key == 32:  # SPACE
                is_frozen = True
                frozen_frame = frame.copy()
                current_boxes = []
                temp_box = None
                print("\n[FROZEN] Frame captured. Draw your boxes.")
            elif key == ord('q'):
                break

        else:
            # --- FROZEN LABELING MODE ---
            display = frozen_frame.copy()
            h, w, _ = display.shape

            # Draw saved boxes
            for cid, x1, y1, x2, y2 in current_boxes:
                cls_info = CLASSES.get(cid, {"name": f"class_{cid}", "color": (0, 255, 0)})
                color = cls_info["color"]
                name = cls_info["name"]

                cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                cv2.rectangle(display, (x1, max(0, y1 - 18)), (x1 + (len(name) * 10) + 10, y1), color, -1)
                cv2.putText(display, name, (x1 + 4, max(12, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

            # Draw active drag box
            if temp_box is not None:
                x1, y1, x2, y2 = temp_box
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(display, "Press 'a' (display), 's' (segment), 'd' (dot)", (x1, max(15, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

            # HUD
            cv2.putText(display, f"FROZEN - Boxes: {len(current_boxes)}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(display, "[ENTER]: Save | [ESC]: Cancel | [c]: Clear | [u]: Undo", (10, h - 15), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            cv2.imshow("Live Annotator", display)
            
            key = cv2.waitKey(20) & 0xFF

            # Class Assignments
            if temp_box is not None:
                if key in (ord('a'), ord('A')):
                    current_boxes.append((0, temp_box[0], temp_box[1], temp_box[2], temp_box[3]))
                    temp_box = None
                elif key in (ord('s'), ord('S')):
                    current_boxes.append((1, temp_box[0], temp_box[1], temp_box[2], temp_box[3]))
                    temp_box = None
                elif key in (ord('d'), ord('D')):
                    current_boxes.append((2, temp_box[0], temp_box[1], temp_box[2], temp_box[3]))
                    temp_box = None

            # Editing Tools
            if key in (13, 10):  # ENTER key -> Save and unfreeze
                if len(current_boxes) > 0:
                    base_name = get_next_filename()
                    save_annotation(frozen_frame, current_boxes, base_name)
                else:
                    print("[INFO] No boxes drawn. Discarding image.")
                is_frozen = False
                
            elif key == 27:  # ESC key -> Cancel and unfreeze
                print("[CANCELLED] Returning to live feed.")
                is_frozen = False
                
            elif key in (ord('u'), ord('z')): # Undo
                if temp_box is not None:
                    temp_box = None
                elif current_boxes:
                    current_boxes.pop()
                    
            elif key == ord('c'): # Clear
                current_boxes = []
                temp_box = None

    cap.release()
    cv2.destroyAllWindows()
    print("Camera closed.")

if __name__ == "__main__":
    main()