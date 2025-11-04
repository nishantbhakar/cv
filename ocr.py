import cv2
import numpy as np
from ultralytics import YOLO
import easyocr
import re
from collections import defaultdict, deque
import os
import shutil

# -----------------------------------------------------------------
# (Optional) Part 1: Model Training Code
# (From first screenshots - run this if you need to train your own model)
# -----------------------------------------------------------------

# # Load pretrained YOLOv8 nano model
# model = YOLO("yolov8n.pt")

# # Train
# # Note: 'dataset.location' implies this was run in a notebook 
# # environment like Roboflow or Colab. You may need to replace
# # 'dataset.location + "/data.yaml"' with the actual path to your 'data.yaml' file.
# results = model.train(
#    data="<path_to_your_data.yaml>", 
#    epochs=5,
#    imgsz=640,
#    batch=16,
#    workers=2,
#    device=0
# )

# # Copy weights to a safe folder
# os.makedirs("saved_models", exist_ok=True)
# shutil.copy("runs/detect/train/weights/best.pt",
#             "saved_models/license_plate_best.pt")
# shutil.copy("runs/detect/train/weights/last.pt",
#             "saved_models/license_plate_last.pt")
# print("Weights saved in saved_models/")


# -----------------------------------------------------------------
# Part 2: Main License Plate Recognition Script
# -----------------------------------------------------------------

# --- 1. Model and OCR Initialization ---

# Load the fine-tuned license plate detection model
model = YOLO("license_plate_best.pt")  # fine-tuned weights

# Initialize EasyOCR reader
reader = easyocr.Reader(['en'], gpu=True)

# Regex for Indian license plate format: 2 letters, 2 numbers, 3 letters
plate_pattern = re.compile(r"^[A-Z]{2}[0-9]{2}[A-Z]{3}$")


# --- 2. Helper Function: OCR Text Correction ---

def correct_plate_format(ocr_text):
    """
    Corrects common OCR errors (e.g., '0' vs 'O', '1' vs 'I').
    """
    mapping_num_to_alpha = {"0":"O", "1":"I", "5":"S", "8":"B"}
    mapping_alpha_to_num = {"O":"0", "I":"1", "Z":"2", "S":"5", "B":"8"}

    ocr_text = ocr_text.upper().replace(" ", "")
    if len(ocr_text) != 7:
        return "" # discard if wrong length

    corrected = []
    for i, ch in enumerate(ocr_text):
        if i < 2 or i >= 4: # Alphabet positions (index 0, 1, 4, 5, 6)
            if ch.isdigit() and ch in mapping_num_to_alpha:
                corrected.append(mapping_num_to_alpha[ch])
            elif ch.isalpha():
                corrected.append(ch)
            else:
                return "" # invalid char
        else: # Numeric positions (index 2, 3)
            if ch.isalpha() and ch in mapping_alpha_to_num:
                corrected.append(mapping_alpha_to_num[ch])
            elif ch.isdigit():
                corrected.append(ch)
            else:
                return "" # invalid char
            
    return "".join(corrected)


# --- 3. Helper Function: Plate Recognition ---

def recognize_plate(plate_crop):
    """
    Runs OCR on the plate crop, corrects format, and validates with regex.
    """
    if plate_crop.size == 0:
        return ""

    # Preprocess for OCR
    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    plate_resized = cv2.resize(thresh, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    try:
        ocr_result = reader.readtext(
            plate_resized, 
            detail=0, 
            allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
        )
        
        if len(ocr_result) > 0:
            candidate = correct_plate_format(ocr_result[0])
            if candidate and plate_pattern.match(candidate):
                return candidate
    except:
        pass

    return ""


# --- 4. Helper Functions: Text Stabilization ---

# History to store the last 10 predictions for each box
plate_history = defaultdict(lambda: deque(maxlen=10)) 
plate_final = {} # Stores the final, stable text for a box ID

def get_box_id(x1, y1, x2, y2):
    """
    Creates a pseudo-ID for a bounding box based on its coordinates.
    """
    return f"{int(x1/10)}_{int(y1/10)}_{int(x2/10)}_{int(y2/10)}"

def get_stable_plate(box_id, new_text):
    """
    Uses a history of detections to find the most common (stable) text.
    """
    if new_text:
        plate_history[box_id].append(new_text)
    
    if not plate_history[box_id]:
        return plate_final.get(box_id, "")

    # Majority vote from history
    most_common = max(set(plate_history[box_id]), key=plate_history[box_id].count)
    plate_final[box_id] = most_common
    return plate_final.get(box_id, "")


# --- 5. Video IO and Main Loop Setup ---

# --- 5. Video IO and Main Loop Setup ---

input_video = "input_video.mp4"
output_video = "output_with_licensev3.mp4"

cap = cv2.VideoCapture(input_video)
if not cap.isOpened():
    print(f"Error: Could not open video file {input_video}")
    exit()

# ---- START OF THE FIX ----

# You can add this line to see the problematic FPS
original_fps = cap.get(cv2.CAP_PROP_FPS)
print(f"Original video FPS (may be incorrect): {original_fps}")

# Manually set a correct FPS for the output video
# (e.g., 30.0 or 25.0)
output_fps = 30.0 

# ---- END OF THE FIX ----


fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_video, fourcc,
                      output_fps,  # <--- USE YOUR NEW VARIABLE HERE
                      (int(cap.get(3)), int(cap.get(4))))

CONF_THRESH = 0.3
# --- 6. Main Processing Loop ---

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLOv8 detection
    results = model(frame, verbose=False)

    for r in results:
        boxes = r.boxes
        for box in boxes:
            # Check confidence
            conf = float(box.conf.cpu().numpy())
            if conf < CONF_THRESH:
                continue

            # Get box coordinates
            x1, y1, x2, y2 = map(int, box.xyxy.cpu().numpy()[0])
            
            # Crop the license plate
            plate_crop = frame[y1:y2, x1:x2]

            # --- OCR and Stabilization ---
            text = recognize_plate(plate_crop)
            box_id = get_box_id(x1, y1, x2, y2)
            stable_text = get_stable_plate(box_id, text)

            # --- Drawing ---
            
            # Draw rectangle around the license plate
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)

            # Overlay zoomed-in plate above the detected plate
            if plate_crop.size > 0:
                overlay_h, overlay_w = 150, 400
                
                try:
                    plate_resized = cv2.resize(plate_crop, (overlay_w, overlay_h))
                except cv2.error:
                    continue # Skip if plate_crop is invalid for resize

                # Calculate position for the overlay
                oy1 = max(0, y1 - overlay_h - 40) # 40px padding
                ox1 = x1
                oy2, ox2 = oy1 + overlay_h, ox1 + overlay_w

                # Draw the overlay if it fits within the frame
                if oy2 <= frame.shape[0] and ox2 <= frame.shape[1]:
                    frame[oy1:oy2, ox1:ox2] = plate_resized
                    
                    # Show stabilized OCR text above the overlay
                    if stable_text:
                        # Black outline
                        cv2.putText(frame, stable_text, (ox1, oy1 - 20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 6) 
                        # White text
                        cv2.putText(frame, stable_text, (ox1, oy1 - 20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)

    # Write the annotated frame to the output video
    out.write(frame)
    
    # Display the video (optional)
    cv2.imshow("Annotated Video", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# --- 7. Cleanup ---

cap.release()
out.release()
cv2.destroyAllWindows()

print(f"✅ Annotated video saved as {output_video}")