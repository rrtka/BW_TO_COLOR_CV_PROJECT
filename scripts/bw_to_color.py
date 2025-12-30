import cv2
import numpy as np
import os

# --------------------------------------------------
# PATH SETUP
# --------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "pretrained_model")
INPUT_DIR = os.path.join(BASE_DIR, "grayscale_inputs")
OUTPUT_DIR = os.path.join(BASE_DIR, "colorized_outputs")

PROTOTXT = os.path.join(MODEL_DIR, "deploy_colorization.prototxt")
MODEL = os.path.join(MODEL_DIR, "colorization_model.caffemodel")
POINTS = os.path.join(MODEL_DIR, "cluster_centers.npy")

# Create output folder if not exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------
# LOAD PRETRAINED MODEL
# --------------------------------------------------
print("[INFO] Loading model...")
net = cv2.dnn.readNetFromCaffe(PROTOTXT, MODEL)

pts = np.load(POINTS)
pts = pts.transpose().reshape(2, 313, 1, 1)

net.getLayer(net.getLayerId("class8_ab")).blobs = [pts.astype(np.float32)]
net.getLayer(net.getLayerId("conv8_313_rh")).blobs = [
    np.full([1, 313], 2.606, dtype="float32")
]

# --------------------------------------------------
# PROCESS ALL IMAGES IN INPUT FOLDER
# --------------------------------------------------
for file in os.listdir(INPUT_DIR):
    if not file.lower().endswith((".jpg", ".png", ".jpeg")):
        continue

    print(f"[INFO] Processing {file}")

    image_path = os.path.join(INPUT_DIR, file)
    image = cv2.imread(image_path)

    if image is None:
        print(f"[WARNING] Could not read {file}")
        continue

    # Convert to LAB color space
    image_rgb = image.astype("float32") / 255.0
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_BGR2LAB)

    L = lab[:, :, 0]
    L_resized = cv2.resize(L, (224, 224))
    L_resized -= 50

    # Predict ab channels
    net.setInput(cv2.dnn.blobFromImage(L_resized))
    ab = net.forward()[0].transpose((1, 2, 0))

    # Resize to original image size
    ab = cv2.resize(ab, (image.shape[1], image.shape[0]))

    # Merge L and ab
    lab_output = np.zeros((image.shape[0], image.shape[1], 3))
    lab_output[:, :, 0] = L
    lab_output[:, :, 1:] = ab

    # Convert back to BGR
    bgr_output = cv2.cvtColor(lab_output.astype("float32"), cv2.COLOR_LAB2BGR)
    bgr_output = np.clip(bgr_output, 0, 1)

    # Optional smoothing for better quality
    bgr_output = cv2.GaussianBlur(bgr_output, (3, 3), 0)

    # Save output
    output_path = os.path.join(OUTPUT_DIR, f"colorized_{file}")
    cv2.imwrite(output_path, (bgr_output * 255).astype("uint8"))

    print(f"[SUCCESS] Saved -> {output_path}")

print("\n✅ All images colorized successfully!")
