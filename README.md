# StyleForge

A web app that repaints any photo in the style of a painting, using neural
style transfer with Adaptive Instance Normalization (AdaIN).

**Live demo:** https://styleforge-sa9t.onrender.com
(free hosting, so the first load may take up to a minute)

![StyleForge](docs/screenshots/result.jpg)

## How it works

1. A pretrained VGG-19 network extracts features from the photo and the painting.
2. AdaIN aligns the mean and variance of the photo's features with those of the painting.
3. A trained decoder turns the blended features back into an image.

A strength slider controls how much of the painting's style is applied.

Based on *Arbitrary Style Transfer in Real-time with Adaptive Instance
Normalization* (Huang & Belongie, 2017).

## Tech stack

Python, PyTorch, Flask, HTML/CSS

## Project structure

```
app.py           Flask web app
train.py         trains the decoder
utils/           model (VGG encoder, decoder) and AdaIN helpers
templates/       web page
experiments/     trained decoder weights
examples/        sample results shown on the home page
```

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000.

## Train the decoder

```bash
python train.py --experiment full --content_dir path/to/content_images \
    --style_dir path/to/style_images --batch_size 8 --epochs 20
```

The decoder was trained on MS-COCO photos and WikiArt paintings. The trained
weights are saved to `experiments/<name>/decoder_final.pth`.
