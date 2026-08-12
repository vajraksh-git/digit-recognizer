import time
import numpy as np
import cv2
import ai_edge_litert.interpreter as litert

# 1. Load Interpreter with 3 threads (Leaves 1 core for OS/camera)
MODEL_PATH = "yolo.tflite"
interpreter = litert.Interpreter(model_path=MODEL_PATH, num_threads=3)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_shape = input_details[0]['shape']
is_nchw = input_shape[1] == 3 or input_shape[1] == 1

if is_nchw:
    img_h, img_w = input_shape[2], input_shape[3]
else:
    img_h, img_w = input_shape[1], input_shape[2]

CLASS_NAMES = {
    0: '0', 1: '1', 2: '2', 3: '3', 4: '4',
    5: '5', 6: '6', 7: '7', 8: '8', 9: '9',
    10: '.', 11: 'A', 12: 'V', 13: 'U', 14: '-'
}

CONF_THRESHOLD = 0.3
NMS_THRESHOLD = 0.4
SKIP_FRAMES = 3  # Run heavy AI inference every 3rd frame

cap = cv2.VideoCapture(0)

# OPTIMIZATION: Set low camera capture resolution to save Pi RAM/CPU
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Starting headless LiteRT meter reader...")

frame_count = 0
last_readout = ""
prev_time = time.time()

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Camera frame not available.")
            break

        frame_count += 1

        # Only execute heavy YOLO inference every N frames
        if frame_count % SKIP_FRAMES == 0:
            # Preprocess directly without intermediate variable allocation
            resized = cv2.resize(frame, (img_w, img_h))
            rgb_frame = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            
            input_data = np.expand_dims(rgb_frame, axis=0).astype(np.float32) * (1.0 / 255.0)

            if is_nchw:
                input_data = np.transpose(input_data, (0, 3, 1, 2))

            # Run Inference
            interpreter.set_tensor(input_details[0]['index'], input_data)
            interpreter.invoke()

            output = interpreter.get_tensor(output_details[0]['index'])
            predictions = np.squeeze(output)

            if predictions.shape[0] == 19:
                predictions = predictions.T

            # Extract confidence scores & class IDs efficiently using vectorized operations
            scores = predictions[:, 4:]
            class_ids = np.argmax(scores, axis=1)
            confidences = scores[np.arange(len(scores)), class_ids]

            # Filter candidates above threshold
            mask = confidences > CONF_THRESHOLD
            valid_preds = predictions[mask]
            valid_class_ids = class_ids[mask]
            valid_confs = confidences[mask]

            boxes = []
            if len(valid_preds) > 0:
                cx, cy, w, h = valid_preds[:, 0], valid_preds[:, 1], valid_preds[:, 2], valid_preds[:, 3]
                
                # Normalize relative coordinates directly
                x1 = (cx - w / 2.0)
                y1 = (cy - h / 2.0)
                
                rects = [[float(x), float(y), float(bw), float(bh)] for x, y, bw, bh in zip(x1, y1, w, h)]
                confs = valid_confs.tolist()

                indices = cv2.dnn.NMSBoxes(rects, confs, CONF_THRESHOLD, NMS_THRESHOLD)

                if len(indices) > 0:
                    indices = indices.flatten()
                    # Store center-X position alongside class_id for sorting
                    detections = [(cx[i], valid_class_ids[i]) for i in indices]
                    detections.sort(key=lambda item: item[0])
                    
                    last_readout = "".join([CLASS_NAMES.get(cid, '') for _, cid in detections])
                else:
                    last_readout = ""
            else:
                last_readout = ""

            # Calculate and display FPS and readout in terminal
            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time)
            prev_time = curr_time

            print(f"[FPS: {fps:.1f}] Readout: {last_readout}")

except KeyboardInterrupt:
    print("\nStopping reader...")

cap.release()