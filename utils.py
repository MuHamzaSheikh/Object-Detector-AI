import numpy as np
import cv2
from PIL import Image
import streamlit as st
import tempfile
import os

# Color palette for different classes (BGR format for OpenCV)
COLORS = [
    (0, 255, 0),      # Green
    (255, 0, 0),      # Blue
    (0, 0, 255),      # Red
    (255, 255, 0),    # Cyan
    (255, 0, 255),    # Magenta
    (0, 255, 255),    # Yellow
]

def get_color(class_id: int):
    """Get color for a given class ID"""
    return COLORS[class_id % len(COLORS)]

def draw_boxes(image, results, model):
    """
    Draw bounding boxes and labels on the image from YOLO results
    """
    img_np = np.array(image)
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            # Extract box coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            
            # Get label and color
            class_name = model.names[cls_id]
            label = f"{class_name} {conf:.2f}"
            color = get_color(cls_id)
            
            # Draw rectangle
            cv2.rectangle(img_np, (x1, y1), (x2, y2), color, 2)
            
            # Draw text with background
            text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            text_x, text_y = x1, max(y1 - 10, text_size[1] + 5)
            
            # Draw background rectangle for text
            cv2.rectangle(
                img_np,
                (text_x, text_y - text_size[1] - 5),
                (text_x + text_size[0] + 5, text_y + 5),
                color,
                -1
            )
            
            # Draw text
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

def process_image_detection(uploaded_file, model, conf: float = 0.25, iou: float = 0.45):
    """
    Process uploaded image and display detections in Streamlit
    """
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
    
    # Display detection statistics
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
            st.dataframe(detections_data, use_column_width=True)

def process_video(video_path: str, model, conf: float = 0.25, iou: float = 0.45):
    """
    Process a video file and detect objects in each frame
    Returns: (output_video_path, statistics_dict)
    """
    cap = cv2.VideoCapture(video_path)
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Create output video writer
    output_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Statistics
    stats = {
        "total_frames": 0,
        "total_detections": 0,
        "classes": {},
        "avg_confidence": 0.0,
        "confidences": []
    }
    
    # Process each frame
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        stats["total_frames"] += 1
        
        # Run YOLO detection
        results = model.predict(
            source=frame,
            save=False,
            conf=conf,
            iou=iou,
            verbose=False
        )
        
        # Draw boxes on frame
        frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frame_with_boxes = draw_boxes(frame_pil, results, model)
        frame_with_boxes = cv2.cvtColor(np.array(frame_with_boxes), cv2.COLOR_RGB2BGR)
        
        # Update statistics
        for result in results:
            for box in result.boxes:
                stats["total_detections"] += 1
                cls_name = model.names[int(box.cls[0])]
                stats["classes"][cls_name] = stats["classes"].get(cls_name, 0) + 1
                conf_val = float(box.conf[0])
                stats["confidences"].append(conf_val)
        
        # Write frame to output video
        out.write(frame_with_boxes)
    
    # Calculate average confidence
    if stats["confidences"]:
        stats["avg_confidence"] = np.mean(stats["confidences"])
    del stats["confidences"]
    
    # Release resources
    cap.release()
    out.release()
    
    return output_path, stats

def process_video_detection(uploaded_file, model, conf: float = 0.25, iou: float = 0.45):
    """
    Process uploaded video and display detections in Streamlit
    """
    with st.spinner("🎬 Processing video... This may take a while"):
        # Save uploaded video to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
            tmp_file.write(uploaded_file.read())
            temp_video_path = tmp_file.name
        
        try:
            # Process video and get output path
            output_video_path, stats = process_video(
                temp_video_path,
                model,
                conf,
                iou
            )
            
            # Display processed video
            st.video(output_video_path)
            
            # Display video statistics
            st.subheader("📋 Video Detection Results")
            
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("Total Frames", stats["total_frames"])
            with col_b:
                st.metric("Total Detections", stats["total_detections"])
            with col_c:
                st.metric("Avg Confidence", f"{stats['avg_confidence']:.2%}")
            
            # Class breakdown
            st.write("**Objects Detected by Class:**")
            for class_name, count in stats["classes"].items():
                st.write(f"- {class_name}: {count} detections")
            
        finally:
            # Clean up temp file
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)