import streamlit as st
from PIL import Image
import numpy as np
import cv2
from ultralytics import YOLO
import tempfile
import os

# ----------------------------
# Streamlit Page Setup
# ----------------------------
st.set_page_config(page_title="YOLO Object Detector", layout="wide")
st.title("🎯 Object Detector App")
st.markdown("Upload an image, video, or use live camera to detect objects using YOLOv8")

# ----------------------------
# Sidebar Configuration
# ----------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    confidence = st.slider("Confidence Threshold", 0.0, 1.0, 0.25, 0.05)
    iou = st.slider("IOU Threshold", 0.0, 1.0, 0.45, 0.05)
    model_size = st.selectbox("Model Size", ["nano", "small", "medium"])
    
    if st.button("ℹ️ Model Info"):
        st.info(
            "YOLOv8 models:\n"
            "- **nano**: Fastest, less accurate\n"
            "- **small**: Balanced\n"
            "- **medium**: Slower, more accurate"
        )

# ----------------------------
# Load YOLO model
# ----------------------------
@st.cache_resource
def load_model(size):
    return YOLO(f"yolov8{size[0]}.pt")

model = load_model(model_size)

# ----------------------------
# Color palette for bounding boxes
# ----------------------------
COLORS = [
    (0, 255, 0),      # Green
    (255, 0, 0),      # Blue
    (0, 0, 255),      # Red
    (255, 255, 0),    # Cyan
    (255, 0, 255),    # Magenta
    (0, 255, 255),    # Yellow
]

def get_color(class_id: int):
    return COLORS[class_id % len(COLORS)]

def draw_boxes(image, results, model):
    img_np = np.array(image)
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            class_name = model.names[cls_id]
            label = f"{class_name} {conf:.2f}"
            color = get_color(cls_id)
            
            # Draw rectangle
            cv2.rectangle(img_np, (x1, y1), (x2, y2), color, 2)
            
            # Draw text background
            text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            text_x, text_y = x1, max(y1 - 10, text_size[1] + 5)
            cv2.rectangle(
                img_np,
                (text_x, text_y - text_size[1] - 5),
                (text_x + text_size[0] + 5, text_y + 5),
                color,
                -1
            )
            cv2.putText(
                img_np,
                label,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2
            )
    return Image.fromarray(img_np)

# ----------------------------
# Image detection
# ----------------------------
def process_image_detection(uploaded_file, model, conf=0.25, iou=0.45):
    image = Image.open(uploaded_file).convert("RGB")
    img_array = np.array(image)
    
    with st.spinner("🔍 Detecting objects..."):
        results = model.predict(
            source=img_array,
            save=False,
            conf=conf,
            iou=iou,
            verbose=False
        )
        detected_image = draw_boxes(image, results, model)
        st.image(detected_image, use_column_width=True)
    
    if results:
        st.subheader("📋 Detection Results")
        total_detections = sum(len(r.boxes) for r in results)
        st.metric("Total Objects Detected", total_detections)
        
        detections_data = []
        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                conf_val = float(box.conf[0])
                class_name = model.names[cls_id]
                detections_data.append({
                    "Object": class_name,
                    "Confidence": f"{conf_val:.2%}",
                    "Coordinates": f"({int(box.xyxy[0][0])}, {int(box.xyxy[0][1])})"
                })
        if detections_data:
            st.dataframe(detections_data, use_container_width=True)

# ----------------------------
# Video detection (frame-by-frame)
# ----------------------------
def process_video_live(uploaded_file, model, conf=0.25, iou=0.45):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
        tmp_file.write(uploaded_file.read())
        temp_video_path = tmp_file.name
    
    cap = cv2.VideoCapture(temp_video_path)
    frame_placeholder = st.empty()
    
    stats = {
        "total_frames": 0,
        "total_detections": 0,
        "classes": {},
        "confidences": []
    }
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            stats["total_frames"] += 1
            
            results = model.predict(frame, conf=conf, iou=iou, verbose=False)
            frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frame_with_boxes = draw_boxes(frame_pil, results, model)
            
            # Update stats
            for result in results:
                for box in result.boxes:
                    stats["total_detections"] += 1
                    cls_name = model.names[int(box.cls[0])]
                    stats["classes"][cls_name] = stats["classes"].get(cls_name, 0) + 1
                    stats["confidences"].append(float(box.conf[0]))
            
            frame_placeholder.image(frame_with_boxes, use_column_width=True)
        
        # Display statistics
        avg_conf = np.mean(stats["confidences"]) if stats["confidences"] else 0.0
        st.subheader("📋 Video Detection Results")
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Total Frames", stats["total_frames"])
        col_b.metric("Total Detections", stats["total_detections"])
        col_c.metric("Avg Confidence", f"{avg_conf:.2%}")
        
        st.write("**Objects Detected by Class:**")
        for class_name, count in stats["classes"].items():
            st.write(f"- {class_name}: {count} detections")
        
    finally:
        cap.release()
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)

# ----------------------------
# Live camera detection
# ----------------------------
def process_live_camera(model, conf=0.25, iou=0.45):
    st.warning("⚠️ Allow camera access if prompted.")
    frame_placeholder = st.empty()
    
    cap = cv2.VideoCapture(0)
    stats = {
        "total_frames": 0,
        "total_detections": 0,
        "classes": {},
        "confidences": []
    }
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            stats["total_frames"] += 1
            
            results = model.predict(frame, conf=conf, iou=iou, verbose=False)
            frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frame_with_boxes = draw_boxes(frame_pil, results, model)
            
            # Update stats
            for result in results:
                for box in result.boxes:
                    stats["total_detections"] += 1
                    cls_name = model.names[int(box.cls[0])]
                    stats["classes"][cls_name] = stats["classes"].get(cls_name, 0) + 1
                    stats["confidences"].append(float(box.conf[0]))
            
            frame_placeholder.image(frame_with_boxes, use_column_width=True)
            
    finally:
        cap.release()
        st.info("📴 Live camera stopped.")

# ----------------------------
# Upload media
# ----------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("📤 Input")
    media_type = st.radio("Select media type:", ["Image", "Video", "Live Camera"])
    
    uploaded_file = None
    if media_type == "Image":
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    elif media_type == "Video":
        uploaded_file = st.file_uploader("Choose a video...", type=["mp4", "avi", "mov", "mkv"])

with col2:
    st.subheader("📊 Output")
    if media_type == "Image" and uploaded_file is not None:
        process_image_detection(uploaded_file, model, confidence, iou)
    elif media_type == "Video" and uploaded_file is not None:
        process_video_live(uploaded_file, model, confidence, iou)
    elif media_type == "Live Camera":
        process_live_camera(model, confidence, iou)
    else:
        st.info(f"👆 Upload a {media_type.lower()} to get started or select Live Camera")
