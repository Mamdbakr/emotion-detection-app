# Facial Emotion Recognition 🎭

Detects the emotion expressed in a photo of a human face.

A Streamlit application that runs the Keras model
[`Mamd1/emotion-detection-model`](https://huggingface.co/Mamd1/emotion-detection-model)
**unmodified** — no conversion, no repackaging, no retraining.

- **Maintained by**: Mamd1
- **Model**: [`Mamd1/emotion-detection-model`](https://huggingface.co/Mamd1/emotion-detection-model)

## Attribution

Model weights redistributed from the Apache-2.0 licensed release by **Ali Ahmed**
(`ali-ahmed-ai-developer/emotion_detection_model`). The maintainer of this app did
not train the model. This notice is required by the Apache-2.0 license — please
keep it.

## Features

- **Upload** an image file, or **paste from the clipboard** (copy an image anywhere,
  then click **Paste your picture here**).
- **Interactive crop box** — drag to frame just the face before predicting. The model
  was trained on tightly cropped faces, so cropping is the single biggest factor in
  accuracy. A square (1:1) crop is the default because inference resizes to 380x380.
- Confidence scores across all 7 classes.

## Predicted emotions

😠 Angry · 🤢 Disgust · 😨 Fear · 😄 Happy · 😐 Neutral · 😢 Sad · 😲 Surprise

## How it works

1. On first run the app downloads `best_model.keras` from the Hugging Face Hub
   via `hf_hub_download`.
2. It loads the file with `tf.keras.models.load_model(..., compile=False)`.
   Skipping the optimizer state cuts load time and peak memory — the saved file
   carries a large optimizer state that inference never uses. No weights change.
3. `@st.cache_resource` keeps the model in memory, so it loads once per container
   rather than on every interaction.
4. Images are converted to grayscale, back to RGB, resized to 380x380, and passed
   as float32 in `[0, 255]` — the same preprocessing used during training.

## Deploy on Streamlit Community Cloud (free)

1. Push this folder to a **public** GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. **Create app** → pick the repository, branch `main`, main file `streamlit_app.py`.
4. Under **Advanced settings**, set Python version to **3.12**.
5. Deploy. The first build takes several minutes (TensorFlow is a large install),
   and the first page load downloads the 343 MB model.

No secrets are required — the model repository is public. If you ever make it
private, add `HF_TOKEN` under **Settings → Secrets**:

```toml
HF_TOKEN = "hf_your_token_here"
```

## Run locally

Requires Python 3.10–3.12 (TensorFlow publishes no wheel for 3.13+):

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Opens at http://localhost:8501

## Configuration

| Variable              | Default                          | Purpose                                  |
|-----------------------|----------------------------------|------------------------------------------|
| `MODEL_REPO_ID`       | `Mamd1/emotion-detection-model`  | Hub repo the weights come from           |
| `MODEL_FILENAME`      | `best_model.keras`               | Weights filename in that repo            |
| `PROJECT_TITLE`       | `Facial Emotion Recognition`     | Page title and heading                   |
| `PROJECT_DESCRIPTION` | see `streamlit_app.py`           | Caption text                             |
| `AUTHOR_NAME`         | `Mamd1`                          | Footer credit                            |
| `HF_TOKEN`            | unset                            | Only needed for a private model repo     |

## Limitations

Facial expression recognition does not reliably indicate a person's actual
internal emotional state. Do not use this application for consequential decisions
about people. Accuracy degrades on uncropped images, small faces, and poor
lighting, and varies across demographic groups.
