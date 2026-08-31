import os
import traceback

import numpy as np
import streamlit as st
from PIL import Image

# Global configuration
# The model repository this app pulls weights from. Override with the
# MODEL_REPO_ID environment variable or a Streamlit secret without editing code.
REPO_ID = os.getenv("MODEL_REPO_ID", "Mamd1/emotion-detection-model")
FILENAME = os.getenv("MODEL_FILENAME", "best_model.keras")
PROJECT_TITLE = os.getenv("PROJECT_TITLE", "Facial Emotion Recognition")
PROJECT_DESCRIPTION = os.getenv(
    "PROJECT_DESCRIPTION",
    "Detects the emotion expressed in a photo of a human face.",
)
AUTHOR_NAME = os.getenv("AUTHOR_NAME", "Mamd1")
IMG_SIZE = (380, 380)
CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
EMOJI = {
    "angry": "😠", "disgust": "🤢", "fear": "😨", "happy": "😄",
    "neutral": "😐", "sad": "😢", "surprise": "😲",
}

st.set_page_config(page_title=PROJECT_TITLE, page_icon="🎭", layout="wide")


def get_hf_token():
    """Token is only needed for a private model repo, and is NEVER hardcoded.

    st.secrets raises when no secrets file exists, which is the normal case for a
    public model, so treat any failure as 'no token'.
    """
    token = os.getenv("HF_TOKEN")
    if token:
        return token
    try:
        return st.secrets["HF_TOKEN"]
    except Exception:
        return None


HF_TOKEN = get_hf_token()


@st.cache_resource(show_spinner=False)
def load_model():
    """Download and load the Keras model once per container."""
    import tensorflow as tf
    from huggingface_hub import hf_hub_download

    model_path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME, token=HF_TOKEN)

    # Hide GPUs: Community Cloud is CPU-only.
    tf.config.set_visible_devices([], "GPU")

    # compile=False skips rebuilding the optimizer. The saved file carries a large
    # optimizer state that inference never uses, so this cuts load time and peak
    # memory substantially without altering a single weight.
    return tf.keras.models.load_model(model_path, compile=False)


def preprocess_image(image):
    """Preprocess the image according to training specifications."""
    # Convert to grayscale first, as the model was trained mainly on grayscale
    # datasets. This prevents color noise from confusing the model.
    image = image.convert("L")
    # Convert back to RGB so it has 3 channels (R=G=B) as expected by EfficientNet.
    image = image.convert("RGB")
    image = image.resize(IMG_SIZE)
    # EfficientNetV2 handles [0, 255] -> internal scaling automatically.
    img_array = np.array(image, dtype=np.float32)
    return np.expand_dims(img_array, axis=0)


st.title(f"{PROJECT_TITLE} 🎭")
st.caption(PROJECT_DESCRIPTION)

with st.spinner("Loading model from the Hugging Face Hub… (first run takes a minute)"):
    try:
        model = load_model()
        model_error = None
    except Exception as exc:  # surfaced in the UI rather than only in logs
        model = None
        model_error = str(exc)
        traceback.print_exc()

if model is None:
    st.error(f"Model failed to load: {model_error}")
    st.stop()

st.success(f"Model loaded from `{REPO_ID}`.")

st.warning(
    "For best results, **crop the image to show ONLY the face**. The model was "
    "trained on tightly cropped facial images and may fail if the face is too "
    "small or there is too much background."
)

left, right = st.columns(2)

with left:
    st.subheader("1 · Choose an image")
    source = st.radio(
        "Image source", ["Upload", "Camera"], horizontal=True, label_visibility="collapsed"
    )
    if source == "Upload":
        picked = st.file_uploader("Upload a face image", type=["jpg", "jpeg", "png", "webp"])
    else:
        picked = st.camera_input("Take a photo")

    image = None
    if picked is not None:
        image = Image.open(picked)
        st.image(image, caption="Input image", use_container_width=True)

    run = st.button("Predict emotion", type="primary", disabled=image is None)

with right:
    st.subheader("2 · Prediction")

    if run and image is not None:
        try:
            with st.spinner("Running inference…"):
                predictions = model.predict(preprocess_image(image), verbose=0)[0]

            scores = {c: float(p) for c, p in zip(CLASSES, predictions)}
            ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)

            best, confidence = ranked[0]
            st.markdown(f"## {EMOJI[best]} {best.capitalize()} — {confidence * 100:.1f}%")

            for name, value in ranked:
                st.write(f"{EMOJI[name]} **{name.capitalize()}** — {value * 100:.1f}%")
                st.progress(min(max(value, 0.0), 1.0))
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            traceback.print_exc()
    else:
        st.info("Choose an image, then press **Predict emotion**.")

st.divider()
st.caption(
    f"{PROJECT_TITLE} — maintained by {AUTHOR_NAME}. "
    f"Model weights: [{REPO_ID}](https://huggingface.co/{REPO_ID}) (Apache-2.0), "
    "redistributed from the Apache-2.0 release by Ali Ahmed. "
    "Facial expression recognition does not reliably indicate a person's internal "
    "emotional state — not for consequential decisions about people."
)
