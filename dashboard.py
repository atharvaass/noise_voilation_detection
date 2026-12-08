
import streamlit as st
import sounddevice as sd
import numpy as np
import cv2
from ultralytics import YOLO
from gcc_phat_circular_test import estimate_direction

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="Noise Violation Detection",
    page_icon="🔊",
    layout="wide"
)

st.title("AI-Based Noise Violation Detection")
st.write("Acoustic Beamforming and YOLO Object Detection")

# -------------------------------
# SESSION STATE
# -------------------------------

if "latest_dbfs" not in st.session_state:
    st.session_state.latest_dbfs = None

if "latest_angle" not in st.session_state:
    st.session_state.latest_angle = None

# -------------------------------
# LOAD YOLO MODEL
# -------------------------------

@st.cache_resource
def load_yolo_model():
    return YOLO("yolov8n.pt")

# -------------------------------
# AUDIO MONITORING
# -------------------------------

st.header("1. Audio Monitoring")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Sound Level")

    if st.button("Measure Sound Level"):
        try:
            with st.spinner("Recording audio for 3 seconds..."):
                audio = sd.rec(
                    int(3 * 44100),
                    samplerate=44100,
                    channels=1
                )

                sd.wait()

                rms = np.sqrt(np.mean(audio ** 2))
                db = 20 * np.log10(rms + 1e-10)

                st.session_state.latest_dbfs = db

        except Exception as e:
            st.error(f"Audio error: {e}")

    if st.session_state.latest_dbfs is not None:
        st.metric(
            "Sound Level",
            f"{st.session_state.latest_dbfs:.2f} dBFS"
        )
    else:
        st.info("Waiting for audio measurement...")

# -------------------------------
# SOUND DIRECTION
# -------------------------------

with col2:
    st.subheader("Sound Direction")

    audio_file = st.file_uploader(
        "Upload 4-channel WAV audio (48 kHz)",
        type=["wav"]
    )

    if audio_file is not None:
        try:
            import soundfile as sf

            audio_data, sample_rate = sf.read(audio_file)

            if sample_rate != 48000:
                st.error("Audio must be sampled at 48 kHz.")

            elif audio_data.ndim != 2 or audio_data.shape[1] != 4:
                st.error("Audio must contain exactly 4 channels.")

            else:
                if st.button("Estimate Sound Direction"):
                    microphone_signals = audio_data.T

                    angle = estimate_direction(
                        microphone_signals
                    )

                    st.session_state.latest_angle = angle

        except Exception as e:
            st.error(f"Direction error: {e}")

    if st.session_state.latest_angle is not None:
        st.metric(
            "Estimated Direction",
            f"{st.session_state.latest_angle}°"
        )
    else:
        st.info("Upload four-channel audio to estimate direction.")

# -------------------------------
# YOLO OBJECT DETECTION
# -------------------------------

st.header("2. YOLO Object Detection")

if st.button("Capture and Detect Objects"):

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        st.error("Camera not detected!")

    else:
        ret, frame = cap.read()
        cap.release()

        if ret:
            try:
                with st.spinner("Detecting objects..."):
                    model = load_yolo_model()
                    results = model(frame)

                    annotated_frame = results[0].plot()
                    annotated_frame = cv2.cvtColor(
                        annotated_frame,
                        cv2.COLOR_BGR2RGB
                    )

                    st.image(
                        annotated_frame,
                        caption="YOLO Object Detection",
                        use_container_width=True
                    )

                    detected_objects = [
                        model.names[int(box.cls[0])]
                        for box in results[0].boxes
                    ]

                    if detected_objects:
                        st.write(
                            "Detected objects:",
                            ", ".join(detected_objects)
                        )
                    else:
                        st.write("No objects detected.")

            except Exception as e:
                st.error(f"YOLO error: {e}")

        else:
            st.error("Could not capture camera image.")

# -------------------------------
# NOISE VIOLATION STATUS
# -------------------------------

st.header("3. Noise Violation Status")

if st.session_state.latest_dbfs is None:
    st.info("Waiting for audio measurement...")

elif st.session_state.latest_dbfs > -20:
    st.error(
        "HIGH SOUND LEVEL DETECTED - "
        "Potential Noise Violation!"
    )

else:
    st.success("Sound level is below the prototype threshold.")

# -------------------------------
# FOOTER
# -------------------------------

st.divider()

st.caption(
    "Sound-level measurement currently uses the laptop microphone. "
    "Direction estimation requires four-channel, 48 kHz audio."
)
