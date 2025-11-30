# fall_detection_streamlit.py - PRODUCTION VERSION
import cv2
import requests
import streamlit as st
import tempfile
import numpy as np
import base64
from datetime import datetime
import time
import os

# =========================
# CONFIGURATION
# =========================
API_KEY = "81arChj3GCauv7AThVgf"
PROJECT_ID = "fall-detection-ca3o8"
MODEL_VERSION = "4"
INFERENCE_URL = f"https://detect.roboflow.com/{PROJECT_ID}/{MODEL_VERSION}"

# Backend settings
BACKEND_URL = "http://localhost:4000"
FALL_ALERT_TOKEN = "secret_token_for_fall_detection"

# Cooldown to prevent spam alerts (seconds)
ALERT_COOLDOWN = 5
last_alert_time = 0

# Sample video URL - Direct download link from Google Drive
SAMPLE_VIDEO_URL = "https://drive.google.com/uc?export=download&id=1VRQKbpGXCnIXsOW_WiPb4IR_8_783Ivp"

# =========================
# FUNCTION TO RUN INFERENCE
# =========================
def infer_frame(frame, conf_threshold):
    """Run inference on a frame and return predictions"""
    try:
        _, img_encoded = cv2.imencode('.jpg', frame)
        
        response = requests.post(
            INFERENCE_URL,
            files={"file": img_encoded.tobytes()},
            params={"api_key": API_KEY},
            data={"name": "video_frame"},
            timeout=10
        )
        
        if response.status_code == 200:
            preds = response.json()
            
            if "predictions" in preds:
                all_preds = preds["predictions"]
                filtered_preds = [p for p in all_preds if p["confidence"] >= conf_threshold]
                return all_preds, filtered_preds
            else:
                return [], []
        else:
            st.error(f"API Error: {response.status_code}")
            return [], []
            
    except Exception as e:
        st.error(f"Inference error: {e}")
        return [], []

def annotate_frame(frame, predictions):
    """Draw bounding boxes and labels on frame"""
    for pred in predictions:
        x, y = int(pred["x"]), int(pred["y"])
        w, h = int(pred["width"]), int(pred["height"])
        class_name = pred["class"].lower()
        conf = pred["confidence"]

        # Detect fall or standing
        if "fall" in class_name:
            label = "FALL DETECTED"
            color = (0, 0, 255)  # Red
        elif "stand" in class_name:
            label = "Standing"
            color = (0, 255, 0)  # Green
        else:
            label = class_name
            color = (255, 255, 0)

        # Draw bounding box
        top_left = (x - w//2, y - h//2)
        bottom_right = (x + w//2, y + h//2)
        cv2.rectangle(frame, top_left, bottom_right, color, 3)
        
        # Draw label background
        label_text = f"{label} ({conf:.2f})"
        (text_w, text_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(frame, (top_left[0], top_left[1] - text_h - 10), 
                     (top_left[0] + text_w, top_left[1]), color, -1)
        
        # Draw label text
        cv2.putText(frame, label_text, (top_left[0], top_left[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    return frame

# =========================
# Helper: send fall alert to backend
# =========================
def send_fall_alert_to_backend(frame_bgr, confidence, user_id=None, user_name=None):
    """Send fall alert to backend with image"""
    global last_alert_time
    
    # Check cooldown
    current_time = time.time()
    if current_time - last_alert_time < ALERT_COOLDOWN:
        return None
    
    try:
        is_success, buffer = cv2.imencode(".jpg", frame_bgr)
        if not is_success:
            return None

        jpg_bytes = buffer.tobytes()
        image_b64 = base64.b64encode(jpg_bytes).decode('ascii')

        payload = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "confidence": float(confidence),
            "image_b64": image_b64,
            "user_id": user_id,
            "user_name": user_name
        }

        headers = {
            "Content-Type": "application/json",
            "X-API-KEY": FALL_ALERT_TOKEN
        }

        resp = requests.post(
            f"{BACKEND_URL}/api/notify/fall-alert", 
            json=payload, 
            headers=headers, 
            timeout=12
        )
        
        last_alert_time = current_time
        
        if resp.status_code == 200:
            st.success("✅ Fall alert sent!")
            return resp.json()
        elif resp.status_code == 202:
            st.info("⏸️ Alert suppressed (cooldown)")
            return resp.json()
        else:
            return None
            
    except Exception as e:
        # Silently fail if backend unavailable
        return None

# =========================
# Helper: Load video from URL
# =========================
def load_video_from_url(url):
    """Download video from URL to temporary file"""
    try:
        with st.spinner("📥 Loading video from URL..."):
            response = requests.get(url, timeout=60, stream=True)
            
            if response.status_code == 200:
                # Save to temporary file
                tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
                
                # Download with progress
                total_size = int(response.headers.get('content-length', 0))
                downloaded = 0
                
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        tfile.write(chunk)
                        downloaded += len(chunk)
                
                tfile.close()
                return tfile.name
            else:
                st.error(f"❌ Failed to load video: HTTP {response.status_code}")
                return None
                
    except Exception as e:
        st.error(f"❌ Error loading video: {e}")
        return None

# =========================
# Helper: Process video
# =========================
def process_video(video_path, conf_threshold):
    """Process video and return statistics"""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        st.error("❌ Could not open video file!")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    st.info(f"📹 Video: {total_video_frames} frames at {fps} FPS")
    
    # Create placeholders for updating in place
    video_placeholder = st.empty()
    status_placeholder = st.empty()
    stats_placeholder = st.empty()
    progress_bar = st.progress(0)
    
    # Statistics
    total_frames = 0
    fall_frames = 0
    stand_frames = 0
    
    # Process every Nth frame
    frame_skip = max(1, fps // 3)
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        
        # Update progress
        if total_video_frames > 0:
            progress_bar.progress(min(frame_count / total_video_frames, 1.0))
        
        # Skip frames for faster processing
        if frame_count % frame_skip != 0:
            continue
        
        total_frames += 1
        
        # Run inference
        all_preds, filtered_preds = infer_frame(frame, conf_threshold)
        
        # Count detections
        falls_in_frame = [p for p in filtered_preds if 'fall' in p['class'].lower()]
        stands_in_frame = [p for p in filtered_preds if 'stand' in p['class'].lower() and 'fall' not in p['class'].lower()]
        
        if len(falls_in_frame) > 0:
            fall_frames += 1
            fall_pred = max(falls_in_frame, key=lambda x: x['confidence'])
            status_placeholder.error(f"⚠️ FALL DETECTED! Confidence: {fall_pred['confidence']:.2f}")
            
            # Send alert
            send_fall_alert_to_backend(frame, fall_pred['confidence'])
        elif len(stands_in_frame) > 0:
            stand_frames += 1
            status_placeholder.success(f"✅ Frame {frame_count}/{total_video_frames} - Standing detected")
        else:
            status_placeholder.info(f"Frame {frame_count}/{total_video_frames} - Processing...")
        
        # Annotate and display (updates in place)
        annotated_frame = annotate_frame(frame, filtered_preds)
        video_placeholder.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
        
        # Update statistics (in place)
        with stats_placeholder.container():
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Processed Frames", total_frames)
            with col2:
                st.metric("Falls Detected", fall_frames, f"{fall_frames/total_frames*100:.1f}%" if total_frames > 0 else "0%")
            with col3:
                st.metric("Standing Detected", stand_frames, f"{stand_frames/total_frames*100:.1f}%" if total_frames > 0 else "0%")

    cap.release()
    progress_bar.progress(1.0)
    
    st.success(f"""
    ✅ **Processing Complete!**
    - Processed {total_frames} frames
    - Falls: {fall_frames}
    - Standing: {stand_frames}
    """)

# =========================
# STREAMLIT APP UI
# =========================
st.set_page_config(page_title="Fall Detection System", page_icon="🚨", layout="wide")

st.title("🚨 Fall Detection System")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    conf_threshold = st.slider(
        "Confidence Threshold", 
        0.0, 1.0, 0.40, 0.05,
        help="Higher = more strict, Lower = more sensitive"
    )
    
    st.markdown("---")
    st.markdown("""
    **Model Info:**
    - mAP@50: 88.6%
    - Precision: 85.1%
    - Recall: 86.1%
    """)

# Main content
tab1, tab2, tab3 = st.tabs(["📁 Upload Video", "🔗 Video from URL", "🎬 Sample Video"])

with tab1:
    st.write("Upload your own video file for fall detection")
    uploaded_file = st.file_uploader("Choose a video file", type=["mp4", "mov", "avi"])

    if uploaded_file is not None:
        # Save uploaded file
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')  
        tfile.write(uploaded_file.read())
        tfile.close()
        
        # Process video
        process_video(tfile.name, conf_threshold)
        
        # Cleanup
        try:
            os.unlink(tfile.name)
        except:
            pass

with tab2:
    st.write("Enter a direct video URL (from Google Drive, Dropbox, etc.)")
    
    video_url = st.text_input(
        "Video URL",
        placeholder="https://drive.google.com/uc?export=download&id=YOUR_FILE_ID",
        help="Paste a direct download link to your video"
    )
    
    with st.expander("💡 How to get video URL?"):
        st.markdown("""
        **Google Drive:**
        1. Upload video to Google Drive
        2. Right-click → Share → "Anyone with the link"
        3. Copy link and convert:
           - From: `https://drive.google.com/file/d/FILE_ID/view`
           - To: `https://drive.google.com/uc?export=download&id=FILE_ID`
        
        **Dropbox:**
        1. Upload to Dropbox
        2. Share → Create link
        3. Change `?dl=0` to `?dl=1` at the end
        
        **Direct Links:**
        - Any direct video URL ending in .mp4, .mov, or .avi
        """)
    
    if st.button("🎬 Load Video from URL", type="primary", disabled=not video_url, use_container_width=True):
        if video_url:
            try:
                video_path = load_video_from_url(video_url)
                
                if video_path:
                    st.success("✅ Video loaded successfully!")
                    process_video(video_path, conf_threshold)
                    
                    # Cleanup
                    try:
                        os.unlink(video_path)
                    except:
                        pass
                        
            except Exception as e:
                st.error(f"❌ Error loading video: {e}")
                st.info("💡 Check if the URL is correct and accessible")

with tab3:
    st.write("Test the system with a sample fall detection video")
    
    if st.button("🎬 Load Sample Video", type="primary", use_container_width=True):
        video_path = load_video_from_url(SAMPLE_VIDEO_URL)
        
        if video_path:
            process_video(video_path, conf_threshold)
            
            # Cleanup
            try:
                os.unlink(video_path)
            except:
                pass
    
    st.caption("💡 Tip: This sample video is loaded directly from the cloud - no download needed!")

# Webcam option (optional)
with st.expander("📸 Use Webcam (Single Frame Detection)"):
    camera_input = st.camera_input("Capture image")

    if camera_input is not None:
        file_bytes = np.asarray(bytearray(camera_input.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, 1)

        with st.spinner("🔍 Analyzing..."):
            all_preds, filtered_preds = infer_frame(frame, conf_threshold)

        # Check for falls
        falls = [p for p in filtered_preds if 'fall' in p['class'].lower()]
        stands = [p for p in filtered_preds if 'stand' in p['class'].lower() and 'fall' not in p['class'].lower()]
        
        if len(falls) > 0:
            fall_pred = max(falls, key=lambda x: x['confidence'])
            st.error(f"⚠️ FALL DETECTED! Confidence: {fall_pred['confidence']:.2f}")
            send_fall_alert_to_backend(frame, fall_pred['confidence'])
        elif len(stands) > 0:
            st.success("✅ Standing position detected")
        else:
            st.info("No detections found")

        # Annotate and display
        annotated_frame = annotate_frame(frame, filtered_preds)
        st.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)