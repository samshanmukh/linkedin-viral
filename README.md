# PostPulse: LinkedIn engagement predictor

Paste a LinkedIn post draft, add your follower count, and get an estimate of the likes
(with a likely range) and comments it will get once it has settled.

## Run it

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app_server.py          # http://127.0.0.1:8000
```

A trained model (`engagement_model.pkl`) is included, so the app works straight away.

## How it predicts

- **Model:** scikit-learn `HistGradientBoostingRegressor` on `log1p(likes)`, plus 20th/80th
  percentile models for the range and a separate comments model (`engagement_model.py`).
- **Inputs (31):** author follower count and activity, format (image, video, repost, tags) and
  writing style: length, line breaks, hook, questions, hashtags, emojis, lists, call to action and
  more (`engagement_features.py`). Post age is left out on purpose: a draft has no age.
- **Why not the transformer:** the original from-scratch transformer (`model.py`, `train.py`)
  memorized its ~1,000 training posts. On held-out posts it reached R² 0.20, against 0.49 for
  gradient boosting on the same split. Its weights are not in this repo.

`evaluate.py` compares the model against baselines with 5-fold cross-validation.

## Data

The training data (scraped public LinkedIn posts) is **not included**, because it contains
other people's posts and profile details. To build your own:

1. `brightdata_scrape.py`: collects posts with Bright Data's Web Scraper API, with a hard
   budget cap. Put `BRIGHTDATA_API_TOKEN=...` in a `.env` file first.
2. `merge_linkedin_posts.py`: converts raw records into `posts.json`.
3. `.venv/bin/python engagement_model.py`: retrains and writes `engagement_model.pkl`.

## Files

| File | Purpose |
|---|---|
| `app_server.py`, `index.html` | Local web app and `/api/predict` endpoint |
| `engagement_model.py`, `engagement_features.py` | Current model and features |
| `evaluate.py` | Cross-validated comparison with baselines |
| `brightdata_scrape.py`, `merge_linkedin_posts.py` | Data collection and conversion |
| `model.py`, `train.py`, `main.py`, `tokenizer.py`, `dataset.py`, `features.py`, `image_encoder.py` | Legacy transformer (not used by the app) |
