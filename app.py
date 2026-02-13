import json
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf

st.set_page_config(
    page_title="Flowers Recognition",
    layout="centered"
)

st.title("🌸 Flowers Recognition using Transfer Learning with MobileNetV2")
st.write("Upload a flower image to classify it into one of the known categories.")

MODEL_PATH = "flowers_mobilenetv2.keras"
LABEL_MAP_PATH = "label_map.json"

@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    with open(LABEL_MAP_PATH, "r") as f:
        id_to_label = json.load(f)
    return model, id_to_label

model, id_to_label = load_assets()

def prepare_image(pil_img):
    img = pil_img.convert("RGB")
    img = img.resize((224, 224))
    img = np.array(img).astype("float32")  # 0–255
    img = tf.keras.applications.mobilenet_v2.preprocess_input(img)
    img = np.expand_dims(img, axis=0)
    return img

uploaded_file = st.file_uploader(
    "Choose an image (jpg / jpeg / png)",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image")

    x = prepare_image(image)
    preds = model.predict(x, verbose=0)[0]

    pred_id = int(np.argmax(preds))
    confidence = float(np.max(preds))

    label = id_to_label.get(str(pred_id), id_to_label.get(pred_id, "Unknown"))

    st.subheader("Prediction")
    st.success(f"**Class:** {label}")
    st.write(f"**Confidence:** {confidence:.4f}")

    st.subheader("Class probabilities")
    for i, p in enumerate(preds):
        name = id_to_label.get(str(i), id_to_label.get(i, str(i)))
        st.write(f"- {name}: {float(p):.4f}")
else:
    st.info("Please upload an image to start classification.")
