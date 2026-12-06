"""Urdu podcast emotion analyser (Streamlit, CPU only).

Upload a transcribed episode CSV with at least `start_s` and `transcript`
columns. The app encodes every clip with the same multilingual sentence encoder
used in training, classifies the emotion with our PyTorch MLP, and shows the
per-clip predictions, the emotion share per 5-minute bin, and a clip timeline.
"""
import io
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import streamlit as st
import altair as alt

st.set_page_config(page_title="Urdu podcast emotions", layout="wide")
BIN_MIN = 5
REQUIRED = ["start_s", "transcript"]


class MLP(nn.Module):
    def __init__(self, d_in, n_out, hidden=256, drop=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(0.1), nn.Linear(d_in, hidden), nn.GELU(),
                                 nn.Dropout(drop), nn.Linear(hidden, n_out))

    def forward(self, x):
        return self.net(x)


HERE = Path(__file__).resolve().parent
MODEL_NAME = "emotion_mlp.pt"


def find_model():
    """Find the weights next to this script, in model/, or anywhere below the repo root."""
    for p in [HERE / "model" / MODEL_NAME, HERE / MODEL_NAME, Path.cwd() / "model" / MODEL_NAME]:
        if p.is_file():
            return p
    hits = sorted(HERE.rglob(MODEL_NAME))
    return hits[0] if hits else None


@st.cache_resource(show_spinner="Loading the encoder and classifier (first run only)...")
def load_models():
    path = find_model()
    if path is None:
        st.error(f"Model file `{MODEL_NAME}` not found. Upload it to the repository as "
                 f"`model/{MODEL_NAME}` (next to `streamlit_app.py`), then reboot the app.")
        st.stop()
    if path.stat().st_size < 10_000:
        st.error(f"`{path.name}` is only {path.stat().st_size} bytes, so it is probably a Git LFS pointer, "
                 "not the real weights. Upload the actual 0.8 MB file through GitHub's web upload.")
        st.stop()
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    clf = MLP(ckpt["d_in"], len(ckpt["classes"]), ckpt["hidden"])
    clf.load_state_dict(ckpt["state_dict"])
    clf.eval()
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(ckpt["encoder"], device="cpu")
    enc.max_seq_length = ckpt.get("max_len", 256)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    return enc, clf, ckpt


def validate(df):
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing == ["transcript"] and "human_transcript" in df.columns:
        df = df.rename(columns={"human_transcript": "transcript"})
        st.info(
            "No `transcript` column, so the `human_transcript` column is used instead.")
        missing = []
    if missing:
        return None, f"The CSV is missing the required column(s): {', '.join(missing)}. " \
            f"It needs at least `start_s` (clip start in seconds) and `transcript` (clip text)."
    df = df.copy()
    df["start_s"] = pd.to_numeric(df["start_s"], errors="coerce")
    if df["start_s"].isna().all():
        return None, "The `start_s` column has no numeric values. It must hold each clip's start time in seconds."
    df["transcript"] = df["transcript"].fillna("").astype(str)
    return df, None


def predict(df, enc, clf, ckpt, bar):
    texts = [t.strip() or "[خالی]" for t in df["transcript"]]
    B, out = 16, []
    for i in range(0, len(texts), B):
        out.append(enc.encode(texts[i:i + B],
                   batch_size=B, convert_to_numpy=True))
        bar.progress(min(1.0, (i + B) / len(texts)),
                     text=f"Encoding clips {min(i + B, len(texts))}/{len(texts)}")
    X = (np.concatenate(out) - ckpt["mu"]) / ckpt["sd"]
    with torch.no_grad():
        P = torch.softmax(clf(torch.tensor(X, dtype=torch.float32)), 1).numpy()
    cls = np.array(ckpt["classes"])
    res = df.copy()
    res["predicted_emotion"] = cls[P.argmax(1)]
    res["confidence"] = P.max(1).round(3)
    for j, c in enumerate(cls):
        res[f"p_{c}"] = P[:, j].round(4)
    # no text -> no emotion guess
    empty = res["transcript"].str.strip().str.len() < 3
    res.loc[empty, "predicted_emotion"] = "no text"
    res.loc[empty, ["confidence"] + [f"p_{c}" for c in cls]] = np.nan
    return res


st.title("Emotion analysis of an Urdu podcast episode")
st.caption("Text-only model: multilingual sentence embeddings + PyTorch MLP trained on human emotion labels. "
           "Upload an episode CSV with at least the columns `start_s` and `transcript`.")
up = st.file_uploader("Episode CSV", type=["csv"])
if up is None:
    st.stop()
try:
    raw = pd.read_csv(up, encoding="utf-8-sig")
except Exception as e:
    st.error(f"Could not read the file as CSV: {e}")
    st.stop()
df, err = validate(raw)
if err:
    st.error(err)
    st.stop()

enc, clf, ckpt = load_models()
t0 = time.time()
bar = st.progress(0.0, text="Starting...")
res = predict(df, enc, clf, ckpt, bar)
bar.progress(1.0, text=f"Done: {len(res)} clips in {time.time() - t0:.1f} s")

n_empty = int((res.predicted_emotion == "no text").sum())
if n_empty:
    st.warning(f"{n_empty} of {len(res)} clips have an empty transcript. They are marked 'no text' "
               "and left out of the trend chart instead of being guessed as neutral.")
res["minute"] = res["start_s"] / 60
res["bin_start_min"] = (res["minute"] // BIN_MIN * BIN_MIN).astype("Int64")
classes = list(ckpt["classes"]) + ["no text"]

c1, c2 = st.columns([1, 1])
with c1:
    st.subheader("Emotion share per 5-minute bin")
    share = (res[res.predicted_emotion != "no text"].dropna(subset=["bin_start_min"]).groupby("bin_start_min").predicted_emotion
             .value_counts(normalize=True).rename("share").reset_index())
    st.altair_chart(alt.Chart(share).mark_area().encode(
        x=alt.X("bin_start_min:Q", title="minutes from start"),
        y=alt.Y("share:Q", stack="normalize", title="share of clips"),
        color=alt.Color("predicted_emotion:N", sort=classes, title="emotion"),
        tooltip=["bin_start_min", "predicted_emotion", alt.Tooltip("share:Q", format=".0%")]),
        use_container_width=True)
with c2:
    st.subheader("Per-clip emotion timeline")
    st.altair_chart(alt.Chart(res.dropna(subset=["minute"])).mark_circle(size=45).encode(
        x=alt.X("minute:Q", title="minutes from start"),
        y=alt.Y("predicted_emotion:N", sort=classes, title=None),
        color=alt.Color("predicted_emotion:N", sort=classes, legend=None),
        opacity=alt.Opacity("confidence:Q", legend=None),
        tooltip=["minute", "predicted_emotion", "confidence", "transcript"]),
        use_container_width=True)

st.subheader("Predicted emotion for every clip")
show = ["start_s", "predicted_emotion", "confidence", "transcript"]
show = [c for c in ["segment_id", "speaker"] if c in res.columns] + show
st.dataframe(res[show], use_container_width=True, height=420)
buf = io.StringIO()
res.drop(columns=["minute"]).to_csv(buf, index=False)
st.download_button("Download predictions as CSV", buf.getvalue().encode("utf-8-sig"),
                   file_name="emotion_predictions.csv", mime="text/csv")
