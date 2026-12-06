# Urdu podcast emotion app

A Streamlit app that predicts one of 12 emotions for every clip of a transcribed Urdu podcast episode.
It uses the multilingual MPNet sentence encoder and our PyTorch MLP, trained on human labels.

This folder contains only code and model weights. Do not add any project data, audio or labels.

## Run locally

```bash
pip install -r requirements.txt
```

```bash
streamlit run streamlit_app.py
```

## Deploy on Streamlit Community Cloud (free, public link)

1. Create a new **public** GitHub repository and upload the contents of this folder:
   - `streamlit_app.py`
   - `requirements.txt`
   - `README.md`
   - `model/emotion_mlp.pt` (0.8 MB)
2. Go to share.streamlit.io and sign in with GitHub.
3. Click **Create app**, choose the repository, set the main file to `streamlit_app.py`, and deploy.
4. The first start takes a few minutes, because it installs CPU torch and downloads the encoder (about 1 GB). After that the model stays cached.
5. Put the public URL in the report.

## Input

A CSV with at least these two columns:
- `start_s`: clip start time, in seconds.
- `transcript`: the clip's text. If there's no `transcript` column, the app uses `human_transcript` instead.

If either column is missing, the app stops with an error message that names the missing column.

## Output

- A table with the predicted emotion and its confidence for every clip, downloadable as CSV.
- The emotion share per 5-minute bin.
- A per-clip emotion timeline.

Clips with an empty transcript are marked "no text" and are left out of the trend chart.
