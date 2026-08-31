import hashlib
import io
import os
import traceback

import numpy as np
import streamlit as st
from PIL import Image
from streamlit_cropper import st_cropper
from streamlit_paste_button import paste_image_button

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


def fingerprint(image):
    """Stable id for an image, used to detect a genuinely new source image."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return hashlib.md5(buf.getvalue()).hexdigest()


def set_source(image):
    """Store a new source image, resetting downstream state only if it changed."""
    fp = fingerprint(image)
    if st.session_state.get("source_fp") != fp:
        st.session_state["source_image"] = image.convert("RGB")
        st.session_state["source_fp"] = fp
        # A different picture invalidates the old crop box and prediction.
        st.session_state.pop("result", None)
        st.session_state.pop("result_fp", None)
        st.session_state.pop("cropper", None)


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

left, right = st.columns(2)

with left:
    st.subheader("1 · Choose an image")

    # Widget keys carry a generation counter. Bumping it on Clear gives the
    # uploader and paste button fresh identities, so they come back empty
    # instead of immediately re-feeding the file they still hold.
    gen = st.session_state.get("input_generation", 0)

    uploaded = st.file_uploader(
        "Upload a face image",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        key=f"uploader_{gen}",
    )
    st.caption("…or paste an image straight from your clipboard:")
    pasted = paste_image_button(
        label="📋 Paste your picture here",
        key=f"paste_{gen}",
        errors="ignore",
    )

    # A paste always wins and always starts clean: the previous picture, its crop
    # box and its prediction are dropped, and the uploader is retired so a file it
    # still holds cannot overwrite the pasted image on the next rerun.
    if pasted is not None and getattr(pasted, "image_data", None) is not None:
        paste_fp = fingerprint(pasted.image_data)
        if st.session_state.get("last_paste_fp") != paste_fp:
            for k in ["source_image", "source_fp", "result", "result_fp", "cropper"]:
                st.session_state.pop(k, None)
            st.session_state["last_paste_fp"] = paste_fp
            st.session_state["source_image"] = pasted.image_data.convert("RGB")
            st.session_state["source_fp"] = paste_fp
            st.session_state["input_generation"] = gen + 1
            st.rerun()

    if uploaded is not None:
        try:
            set_source(Image.open(uploaded))
        except Exception as exc:
            st.error(f"Could not read that file: {exc}")

    source_image = st.session_state.get("source_image")

    if source_image is None:
        st.info("Upload a file or paste an image to begin.")
    else:
        st.subheader("2 · Crop to the face")
        st.caption(
            "Drag the box to frame **only the face**. The model was trained on "
            "tightly cropped faces and loses accuracy with background in frame."
        )

        ratio_label = st.selectbox(
            "Crop shape",
            ["Square (1:1) — recommended", "Free"],
            index=0,
            help="The model resizes input to 380×380, so a square crop avoids stretching.",
        )
        aspect = (1, 1) if ratio_label.startswith("Square") else None

        # The cropper keeps its own frontend state per key. Deriving the key from
        # the image fingerprint (and the aspect ratio) forces a fresh component
        # for every new picture, otherwise it keeps returning the previous crop.
        source_fp = st.session_state.get("source_fp", "none")
        cropper_key = f"cropper_{gen}_{source_fp[:12]}_{'sq' if aspect else 'free'}"

        cropped = st_cropper(
            source_image,
            realtime_update=True,
            box_color="#6366f1",
            aspect_ratio=aspect,
            key=cropper_key,
        )

        if cropped is None:
            # Rare, but never predict on a stale crop: fall back to the full image.
            cropped = source_image

        st.caption(
            f"Crop preview — {cropped.size[0]}×{cropped.size[1]} px "
            "(resized to 380×380 before inference)"
        )
        st.image(cropped, width=200)

        c1, c2 = st.columns(2)
        with c1:
            run = st.button("Predict emotion", type="primary", use_container_width=True)
        with c2:
            if st.button("Clear", use_container_width=True):
                # Drop the image, the crop box and the prediction, then retire the
                # input widgets so the cleared file cannot come straight back.
                for k in ["source_image", "source_fp", "result", "result_fp",
                          "cropper", "last_paste_fp"]:
                    st.session_state.pop(k, None)
                st.session_state["input_generation"] = gen + 1
                st.rerun()

        if run:
            try:
                with st.spinner("Running inference…"):
                    predictions = model.predict(preprocess_image(cropped), verbose=0)[0]
                st.session_state["result"] = {
                    c: float(p) for c, p in zip(CLASSES, predictions)
                }
                # Tag the prediction with the image it came from, so a stale
                # result can never be shown next to a different picture.
                st.session_state["result_fp"] = st.session_state.get("source_fp")
            except Exception as exc:
                st.session_state.pop("result", None)
                st.error(f"Prediction failed: {exc}")
                traceback.print_exc()

with right:
    st.subheader("3 · Prediction")

    result = st.session_state.get("result")
    # Only trust a result that belongs to the picture currently loaded.
    if result and st.session_state.get("result_fp") != st.session_state.get("source_fp"):
        result = None

    if not result:
        st.info("Crop your image, then press **Predict emotion**.")
    else:
        ranked = sorted(result.items(), key=lambda kv: kv[1], reverse=True)
        best, confidence = ranked[0]
        st.markdown(f"## {EMOJI[best]} {best.capitalize()} — {confidence * 100:.1f}%")
        st.divider()
        for name, value in ranked:
            st.write(f"{EMOJI[name]} **{name.capitalize()}** — {value * 100:.1f}%")
            st.progress(min(max(value, 0.0), 1.0))

st.divider()
st.caption(
    f"{PROJECT_TITLE} — maintained by {AUTHOR_NAME}. "
    f"Model weights: [{REPO_ID}](https://huggingface.co/{REPO_ID}) (Apache-2.0), "
    "redistributed from the Apache-2.0 release by Ali Ahmed. "
    "Facial expression recognition does not reliably indicate a person's internal "
    "emotional state — not for consequential decisions about people."
)
