# Urdu Podcast Emotion Analyser

A Streamlit web app that predicts the emotion of every clip in a transcribed Urdu podcast episode, and shows how emotions change over the episode.

**Live app:** `https://urdu-podcast-emotion-f4mpqfvrdwk2nventwsy95.streamlit.app/ `

Built for Phase 2 of our course project on emotion and genre in Urdu podcasts (Task 5).

---

## What it does

1. You upload one episode as a CSV, one row per clip.
2. Each clip's text is encoded with a multilingual sentence encoder: `paraphrase-multilingual-mpnet-base-v2`.
3. A small PyTorch classifier (an MLP), trained on the human emotion labels, predicts one of **12 emotions** for each clip:
   - anger, contempt, disgust, excited, fear, happy, hopeful, neutral, sad, sarcastic, surprise, sympathetic
4. The app shows:
   - a **table** with every clip's predicted emotion and confidence, downloadable as CSV;
   - the **emotion share in each 5-minute bin**, as a stacked area chart;
   - a **per-clip timeline** of emotions across the episode.

Everything runs on CPU. After the first start, a 160-clip episode takes about 10 seconds.

## Repository contents

```
streamlit_app.py      the app
requirements.txt      Python dependencies (CPU-only PyTorch)
model/emotion_mlp.pt  trained classifier weights (about 0.8 MB)
README.md             this file
```

The repository contains **only code and model weights**. Following the project's data-use rules, it holds no podcast audio, transcripts or labels.

## Input format

A UTF-8 CSV with at least these columns:

| Column       | Meaning                                                                              |
| ------------ | ------------------------------------------------------------------------------------ |
| `start_s`    | Clip start time, in seconds                                                          |
| `transcript` | The clip's Urdu text. If this column is missing, `human_transcript` is used instead. |

Any other columns (for example `segment_id` or `speaker`) are kept and shown in the output table.

The app checks the file before running:

- If a required column is missing, it stops with an error that names the column.
- Clips with an empty transcript are marked **"no text"**. They are not guessed as neutral, and they are left out of the trend chart.

## Output

The downloaded `emotion_predictions.csv` contains your original columns plus:

- `predicted_emotion`
- `confidence`, the probability of the predicted class
- `p_<emotion>`, one probability column for each of the 12 emotions
- `bin_start_min`, the start of the clip's 5-minute bin

## Run locally

Requires Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

```bash
streamlit run streamlit_app.py
```

Then open http://localhost:8501. The first run downloads the sentence encoder (about 1 GB).

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub as a **public** repository. Upload `model/emotion_mlp.pt` as a normal file through GitHub's web upload, not Git LFS: Streamlit Cloud cannot read LFS pointer files.
2. Go to share.streamlit.io, click **Create app**, choose this repository, and set the main file to `streamlit_app.py`.
3. The first build takes a few minutes, because it installs PyTorch and downloads the encoder. After that, the models are cached with `st.cache_resource`.

The app looks for the weights in `model/emotion_mlp.pt` first, then next to `streamlit_app.py`. It shows a clear error if the file is missing or is an LFS pointer.

## The model

|                                        |                                                                                                                 |
| -------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Encoder                                | `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`, frozen, mean-pooled, max 256 tokens              |
| Classifier                             | Dropout 0.1 → Linear(768, 256) → GELU → Dropout 0.3 → Linear(256, 12)                                           |
| Training                               | AdamW (learning rate 1e-3, weight decay 1e-4), square-root class weights, early stopping on validation macro-F1 |
| Data split                             | By episode: 217 training, 29 validation and 62 test episodes, so no episode appears in both training and test   |
| Test result (12 classes, human labels) | Macro-F1 0.191 ± 0.003, UAR 0.198 (chance level: 0.083)                                                         |

The checkpoint `emotion_mlp.pt` is a PyTorch dictionary containing:

- `state_dict`: the classifier weights;
- `mu` and `sd`: the input standardisation;
- `classes`: the class order;
- `encoder`: the encoder name;
- `d_in`, `hidden` and `max_len`: the layer sizes and token limit.

It is loaded with `torch.load`; it is not meant to be opened by hand.

## Limitations

- **Text only.** Tone, pitch and laughter are not used, so sarcasm and emotions carried by the voice are often missed.
- **Neutral bias.** About 59% of the training labels are neutral, so subtle clips usually come out as neutral.
- **Fine-grained confusions.** Classes such as happy/excited/hopeful and sad/sympathetic are often mixed up. Treat the predictions as trends across an episode rather than ground truth for single clips.
