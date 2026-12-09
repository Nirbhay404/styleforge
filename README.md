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

## Layout

```
content_data/   content images used for training (COCO)
style_data/     style images used for training (Painter by Numbers)
utils/          models.py (VGG encoder + decoder), utils.py (dataset, AdaIN)
train.py        trains the decoder
app.py          Flask web app
templates/      index.html
examples/       optional gallery images: NAME_content.jpg, NAME_style.jpg, NAME_output.jpg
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
