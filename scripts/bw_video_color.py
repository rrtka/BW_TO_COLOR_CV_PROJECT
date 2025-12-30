import cv2
import numpy as np
import os

# --------------------------------------------------
# PATH SETUP
# --------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "pretrained_model")
INPUT_VIDEO_DIR = os.path.join(BASE_DIR, "grayscale_videos")
OUTPUT_VIDEO_DIR = os.path.join(BASE_DIR, "colorized_videos")

os.makedirs(OUTPUT_VIDEO_DIR, exist_ok=True)

PROTOTXT = os.path.join(MODEL_DIR, "deploy_colorization.prototxt")
MODEL = os.path.join(MODEL_DIR, "colorization_model.caffemodel")
POINTS = os.path.join(MODEL_DIR, "cluster_centers.npy")

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------
print("[INFO] Loading colorization model...")
net = cv2.dnn.readNetFromCaffe(PROTOTXT, MODEL)

pts = np.load(POINTS)
pts = pts.transpose().reshape(2, 313, 1, 1)

net.getLayer(net.getLayerId("class8_ab")).blobs = [pts.astype(np.float32)]
net.getLayer(net.getLayerId("conv8_313_rh")).blobs = [
    np.full([1, 313], 2.606, dtype="float32")
]

# --------------------------------------------------
# LOAD INPUT VIDEO
# --------------------------------------------------
input_video_path = os.path.join(INPUT_VIDEO_DIR, "input_bw_video.mp4")
cap = cv2.VideoCapture(input_video_path)

if not cap.isOpened():
    raise IOError("Cannot open video file")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

output_video_path = os.path.join(
    OUTPUT_VIDEO_DIR, "colorized_output_video.mp4"
)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

print("[INFO] Processing video...")

# --------------------------------------------------
# PROCESS FRAME BY FRAME
# --------------------------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = frame.astype("float32") / 255.0
    lab = cv2.cvtColor(frame_rgb, cv2.COLOR_BGR2LAB)

    L = lab[:, :, 0]
    L_resized = cv2.resize(L, (224, 224))
    L_resized -= 50

    net.setInput(cv2.dnn.blobFromImage(L_resized))
    ab = net.forward()[0].transpose((1, 2, 0))

    ab = cv2.resize(ab, (width, height))

    lab_output = np.zeros((height, width, 3))
    lab_output[:, :, 0] = L
    lab_output[:, :, 1:] = ab

    bgr_output = cv2.cvtColor(
        lab_output.astype("float32"), cv2.COLOR_LAB2BGR
    )
    bgr_output = np.clip(bgr_output, 0, 1)

    bgr_output = cv2.GaussianBlur(bgr_output, (3, 3), 0)

    out.write((bgr_output * 255).astype("uint8"))

cap.release()
out.release()

print("✅ Video colorization completed successfully!")
print(f"📁 Saved at: {output_video_path}")
