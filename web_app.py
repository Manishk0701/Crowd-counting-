import streamlit as st
import cv2
from ultralytics import YOLO
import numpy as np

# --- config ---
CAMERA_INDEX = 0
MODEL_NAME = "yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.5
CLASSES_TO_DETECT = [0]
WARNING_THRESHOLD = 10
FRAME_SKIP = 1

# --- functions ---
def load_model(model_name):
    try:
        model = YOLO(model_name)
        return model
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        return None

def detect_people(frame, model, conf_threshold, classes):
    results = model.predict(source=frame, conf=conf_threshold, classes=classes, verbose=False)
    count = 0
    if len(results) > 0 and results[0].boxes is not None:
        if len(results[0].boxes) > 0:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            detected_classes = results[0].boxes.cls.cpu().numpy()
            confidences = results[0].boxes.conf.cpu().numpy()
            for i in range(len(boxes)):
                x1, y1, x2, y2 = map(int, boxes[i])
                current_class_id = int(detected_classes[i])
                current_conf = confidences[i]
                label = f"{model.names[current_class_id]} {current_conf:.2f}"
                color = (0, 255, 0) if current_class_id == 0 else (255, 0, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                if current_class_id == 0:
                    count += 1
    return frame, count

def main():

    st.title("Live Crowd Detection")
    st.write("This app uses your webcam to detect and count people in real time.")

    st.markdown("---")
    st.header("Camera Feed")
    run = st.checkbox('Start Camera')

    col1, col2 = st.columns([1,2])
    with col1:
        count_placeholder = st.markdown("<h2>People Count: 0</h2>", unsafe_allow_html=True)
        warning_placeholder = st.empty()
    with col2:
        FRAME_WINDOW = st.image([])

    model = load_model(MODEL_NAME)
    if not model:
        st.stop()

    cap = None
    if run:
        cap = cv2.VideoCapture(CAMERA_INDEX)
        frame_num = 0
        while run:
            ret, frame = cap.read()
            if not ret:
                st.warning("Failed to grab frame from camera.")
                break
            if frame_num % FRAME_SKIP == 0:
                annotated_frame, count = detect_people(frame, model, CONFIDENCE_THRESHOLD, CLASSES_TO_DETECT)
                # Update always-visible people count
                count_placeholder.markdown(f"<h2>People Count: {count}</h2>", unsafe_allow_html=True)
                # Show warning if needed
                if count > WARNING_THRESHOLD:
                    warning_placeholder.warning("WARNING: High Crowd Count!")
                else:
                    warning_placeholder.empty()
                annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                FRAME_WINDOW.image(annotated_frame)
            frame_num += 1
        if cap:
            cap.release()

if __name__ == "__main__":
    main()
