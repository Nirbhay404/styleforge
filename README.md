---
title: StyleForge
emoji: 🎨
colorFrom: red
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: Paint a photo in the style of any picture (AdaIN)
---

# StyleForge - AdaIN Style Transfer

Arbitrary neural style transfer with Adaptive Instance Normalization
(Huang & Belongie, 2017), served through a small Flask web app.

**Live demo:** https://styleforge-sa9t.onrender.com

The demo runs on Render's free plan, so it sleeps when idle; the first visit
after a quiet spell can take up to a minute to load.

## Screenshots

![Home page with a before/after comparison](docs/screenshots/home.jpg)

Upload a photo and a painting, choose how strong the style should be, and
drag across the result to compare it with the original:

![Studio with a photo, a painting and the stylized result](docs/screenshots/result.jpg)

It also works on phones:

<img src="docs/screenshots/phone.jpg" alt="StyleForge on a phone" width="300">

## Layout

```
content_data/   content images used for training (COCO)
style_data/     style images used for training (Painter by Numbers)
utils/          models.py (VGG encoder + decoder), utils.py (dataset, AdaIN)
train.py        trains the decoder
app.py          Flask web app
templates/      index.html
examples/       optional gallery images: NAME_content.jpg, NAME_style.jpg, NAME_output.jpg
docs/           screenshots used in this README
experiments/    training output (checkpoints, previews, decoder_final.pth)
vgg_normalised.pth   pretrained VGG-19 encoder weights
```

## Setup

```bash
pip install -r requirements.txt
```

## Train

Small test run on the bundled subset:

```bash
python train.py --experiment run1 --epochs 50 --batch_size 2
```

Full datasets (use a GPU, e.g. Kaggle or Colab):

```bash
python train.py --experiment full --content_dir ../data/test2017 \
    --style_dir ../data/style/train_3 --batch_size 8 --epochs 20
```

Training writes `experiments/<name>/decoder_final.pth`.

## Run the web app

```bash
python app.py
```

Open http://127.0.0.1:5000 (use `PORT=5001 python app.py` if macOS AirPlay holds 5000). The app loads the newest
`experiments/*/decoder_final.pth`; set `DECODER_PATH` to use a specific file.
Locally, uploads and results stay in `static/uploads/`. In the Docker image
(`UPLOAD_MAX_AGE=3600`) they are deleted after an hour.

## Deploy

The `Dockerfile` builds a CPU-only image that serves the app with gunicorn on
port 7860. The block at the top of this README configures it as a Hugging Face
Space (Docker SDK). `Procfile` is kept for Heroku-style hosts.

```bash
docker build -t styleforge .
docker run -p 7860:7860 styleforge
```

### Render

The live demo is a Render web service built from this repo's `Dockerfile`,
and it redeploys on every push to `main`. To fit the free plan's 512 MB of
memory it uses these environment variables:

| Variable | Value | Why |
|---|---|---|
| `IMAGE_SIZE` | `256` | smaller images keep memory low (use `512` on a larger plan) |
| `WEB_THREADS` | `1` | one request at a time |
| `TORCH_THREADS` | `1` | one CPU thread for PyTorch |
| `MALLOC_ARENA_MAX` | `2` | less memory lost to allocator overhead |
| `WEB_TIMEOUT` | `300` | slow free-plan CPUs need longer per request |
