import cv2
import os

# Create dataset directories if they don't exist
os.makedirs("dataset/images", exist_ok=True)
os.makedirs("dataset/labels", exist_ok=True)

drawing = False
ix, iy = -1, -1
temp_box = None
boxes = []  # Stores [(class_id, x1, y1, x2, y2)]
frozen_frame = None
is_labeling = False

def mouse_callback(event, x, y, flags, param):
    global ix, iy, drawing, temp_box, is_labeling, frozen_frame, current_frame

    # Start dragging
    if event == cv2.EVENT_LBUTTONDOWN:
        if not is_labeling:
            frozen_frame = current_frame.copy()
            is_labeling = True
        drawing = True
        ix, iy = x, y

    # Dragging mouse
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            temp_box = (min(ix, x), min(iy, y), max(ix, x), max(iy, y))

    # Release mouse
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        x_min, x_max = min(ix, x), max(ix, x)
        y_min, y_max = min(iy, y), max(iy, y)

        if (x_max - x_min) > 5 and (y_max - y_min) > 5:
            temp_box = (x_min, y_min, x_max, y_max)


cap = cv2.VideoCapture(1)
cv2.namedWindow("Labeling Studio")
cv2.setMouseCallback("Labeling Studio", mouse_callback)

img_count = len(os.listdir("dataset/images"))

# Map numeric IDs to visual text labels for overlay display
CLASS_NAMES = {
    0: '0', 1: '1', 2: '2', 3: '3', 4: '4',
    5: '5', 6: '6', 7: '7', 8: '8', 9: '9',
    10: '.', 11: 'A', 12: 'V', 13: 'U', 14: '-'
}

print("\n=== CONTROLS ===")
print("0-9 : Digits (0-9)")
print(" '.' : Decimal Point (.)")
print(" 'a' : Class 11 -> A")
print(" 'v' : Class 12 -> V")
print(" 'u' : Class 13 -> U")
print(" '-' : Class 14 -> -")
print(" 's' : Save image + labels and resume live feed")
print(" 'c' : Clear drawn boxes for current frame")
print(" 'q' : Quit\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    current_frame = frame.copy()

    # Freeze display while drawing/labeling, otherwise keep live
    display = frozen_frame.copy() if (is_labeling and frozen_frame is not None) else current_frame.copy()

    # Draw existing saved boxes for this frame
    for cid, x1, y1, x2, y2 in boxes:
        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label_text = CLASS_NAMES.get(cid, str(cid))
        cv2.putText(display, label_text, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Draw currently active box
    if temp_box is not None:
        x1, y1, x2, y2 = temp_box
        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(display, "Press 0-9, '.', 'a', 'v', 'u', or '-'", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

    # Status Overlay
    status_msg = "LOCKED (Labeling)" if is_labeling else "LIVE - Click & Drag to Label"
    status_color = (0, 0, 255) if is_labeling else (0, 255, 0)
    cv2.putText(display, status_msg, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

    cv2.imshow("Labeling Studio", display)
    key = cv2.waitKey(20) & 0xFF

    # 1. KEYPRESS ASSIGNMENTS
    if temp_box is not None:
        # Digits 0-9
        if ord('0') <= key <= ord('9'):
            cid = key - ord('0')
            boxes.append((cid, temp_box[0], temp_box[1], temp_box[2], temp_box[3]))
            temp_box = None
            print(f"Assigned Digit Class: {cid}")

        # Decimal Point '.'
        elif key == ord('.'):
            boxes.append((10, temp_box[0], temp_box[1], temp_box[2], temp_box[3]))
            temp_box = None
            print("Assigned Decimal Point (.) -> Class 10")

        # Class 'A'
        elif key == ord('a') or key == ord('A'):
            boxes.append((11, temp_box[0], temp_box[1], temp_box[2], temp_box[3]))
            temp_box = None
            print("Assigned Class: A (11)")

        # Class 'V'
        elif key == ord('v') or key == ord('V'):
            boxes.append((12, temp_box[0], temp_box[1], temp_box[2], temp_box[3]))
            temp_box = None
            print("Assigned Class: V (12)")

        # Class 'U'
        elif key == ord('u') or key == ord('U'):
            boxes.append((13, temp_box[0], temp_box[1], temp_box[2], temp_box[3]))
            temp_box = None
            print("Assigned Class: U (13)")

        # Class '-'
        elif key == ord('-'):
            boxes.append((14, temp_box[0], temp_box[1], temp_box[2], temp_box[3]))
            temp_box = None
            print("Assigned Class: - (14)")

    # 2. SAVE & RESUME ('s')
    if key == ord('s'):
        if not is_labeling or len(boxes) == 0:
            print("Nothing to save! Draw and label at least one box first.")
            continue

        h, w, _ = frozen_frame.shape
        img_name = f"frame_{img_count:04d}"

        cv2.imwrite(f"dataset/images/{img_name}.jpg", frozen_frame)

        with open(f"dataset/labels/{img_name}.txt", "w") as f:
            for cid, x1, y1, x2, y2 in boxes:
                x_center = ((x1 + x2) / 2.0) / w
                y_center = ((y1 + y2) / 2.0) / h
                box_w = (x2 - x1) / w
                box_h = (y2 - y1) / h
                f.write(f"{cid} {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}\n")

        print(f"--> Saved: dataset/images/{img_name}.jpg & labels/{img_name}.txt")
        img_count += 1
        boxes = []
        temp_box = None
        is_labeling = False
        frozen_frame = None

    # 3. CLEAR ('c')
    elif key == ord('c'):
        boxes = []
        temp_box = None
        is_labeling = False
        frozen_frame = None
        print("Cleared frame state.")

    # 4. QUIT ('q')
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()