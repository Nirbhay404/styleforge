import ctypes
import ctypes.util
import gc
import os
import secrets
import time
import uuid
from pathlib import Path

import torch
from flask import Flask, render_template, send_from_directory
from flask_wtf import FlaskForm
from werkzeug.utils import secure_filename
from wtforms import FileField, SubmitField, FloatField, HiddenField
from PIL import Image, ImageOps
from torchvision import transforms

from utils.models import VGGEncoder, Decoder
from utils.utils import adaptive_instance_normalization

# utils.py lifts PIL's size limit for training; restore a limit for untrusted web uploads
Image.MAX_IMAGE_PIXELS = 30_000_000

# iPhones (and some Android phones) save photos as HEIC/HEIF; pillow-heif teaches Pillow to open them
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pillow_heif = None

# glibc's malloc_trim (Linux servers only) returns freed memory to the OS between requests
try:
    _libc = ctypes.CDLL(ctypes.util.find_library('c') or 'libc.so.6')
    _libc.malloc_trim
except (OSError, AttributeError):
    _libc = None

BASE_DIR = Path(__file__).resolve().parent
# seconds an uploaded/generated image is kept; 0 (the default, for local use) keeps everything.
# The Dockerfile sets 3600 so a public server's disk doesn't fill up.
UPLOAD_MAX_AGE = int(os.environ.get('UPLOAD_MAX_AGE', '0'))

app = Flask(__name__)
# a random key per start is fine for a single-process server; set SECRET_KEY to keep it stable
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY') or secrets.token_hex(32)
app.config['UPLOAD_FOLDER'] = str(BASE_DIR / 'static' / 'uploads')
# image formats accepted (as Pillow names them) and the extension each is saved with;
# MPO is the multi-picture JPEG some phone cameras write; HEIF photos are converted to JPEG
# on upload, because most browsers can't display HEIC
app.config['ALLOWED_FORMATS'] = {'JPEG': 'jpg', 'MPO': 'jpg', 'PNG': 'png', 'WEBP': 'webp', 'HEIF': 'jpg'}
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB per request

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


class UploadForm(FlaskForm):
    content = FileField('Content Image')
    style = FileField('Style Image')
    content_path = HiddenField()
    style_path = HiddenField()
    alpha = FloatField('Alpha', default=1.0)
    submit = SubmitField('Transfer Style')


device = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available() else "cpu")


def find_decoder():
    """DECODER_PATH env var, else the newest experiments/*/decoder_final.pth."""
    env_path = os.environ.get('DECODER_PATH')
    if env_path:
        return Path(env_path)
    candidates = sorted((BASE_DIR / 'experiments').glob('*/decoder_final.pth'),
                        key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(
            'No trained decoder found. Run train.py first (it writes '
            'experiments/<name>/decoder_final.pth) or set DECODER_PATH.')
    return candidates[0]


# Images are resized so their shorter side is IMAGE_SIZE pixels before stylizing.
# 256 keeps memory low enough for small servers; raise it (e.g. 512) for sharper results.
IMAGE_SIZE = int(os.environ.get('IMAGE_SIZE', '256'))
if os.environ.get('TORCH_THREADS'):
    torch.set_num_threads(int(os.environ['TORCH_THREADS']))

decoder_path = find_decoder()
print('Using decoder:', decoder_path)

encoder = VGGEncoder(str(BASE_DIR / 'vgg_normalised.pth')).to(device)
decoder = Decoder().to(device)
decoder.load_state_dict(torch.load(decoder_path, map_location=device))

encoder.eval()
decoder.eval()


def image_format(path):
    """The Pillow format name of an image file judged by its contents, or None if it can't be opened."""
    try:
        with Image.open(path) as image:
            return image.format
    except Exception:
        return None


def heif_to_jpeg(src, dest):
    """Convert a HEIC/HEIF photo to an upright JPEG no bigger than the app will use."""
    with Image.open(src) as image:
        image = ImageOps.exif_transpose(image).convert('RGB')
        image.thumbnail((IMAGE_SIZE * 4, IMAGE_SIZE * 4))
        image.save(dest, 'JPEG', quality=92)


def save_upload(file_storage):
    """Save an uploaded image under a unique name; returns the filename or None.

    The file's contents decide whether it is accepted, not its name: phones can
    send a JPEG still called photo.heic, or a name with no extension at all.
    """
    if not (file_storage and file_storage.filename):
        return None
    stem = secure_filename(file_storage.filename).rsplit('.', 1)[0] or 'image'
    tmp_path = os.path.join(app.config['UPLOAD_FOLDER'], f'.incoming_{uuid.uuid4().hex}')
    file_storage.save(tmp_path)
    fmt = image_format(tmp_path)
    ext = app.config['ALLOWED_FORMATS'].get(fmt)
    name = f'{uuid.uuid4().hex[:8]}_{stem}.{ext}'
    dest = os.path.join(app.config['UPLOAD_FOLDER'], name)
    try:
        if ext is None:
            return None
        if fmt == 'HEIF':
            heif_to_jpeg(tmp_path, dest)
        else:
            os.replace(tmp_path, dest)
    except Exception:
        app.logger.exception('Could not save upload')
        return None
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    return name


def existing_upload(name):
    """A filename from the hidden form field, if that file is still in the upload folder."""
    name = os.path.basename(name or '')  # basename() stops a tampered field escaping the folder
    if name and os.path.isfile(os.path.join(app.config['UPLOAD_FOLDER'], name)):
        return name
    return None


def load_image(path):
    """Open an upload already shrunk towards IMAGE_SIZE, upright, as RGB.

    A 12-megapixel phone photo takes ~36 MB once decoded; for JPEGs, draft()
    lets the decoder read it at 1/2, 1/4 or 1/8 scale instead, which is what
    keeps memory low on small servers.
    """
    image = Image.open(path)
    image.draft('RGB', (IMAGE_SIZE * 2, IMAGE_SIZE * 2))
    image = ImageOps.exif_transpose(image)  # phone photos store rotation in EXIF
    image = image.convert('RGB')
    image.thumbnail((IMAGE_SIZE * 4, IMAGE_SIZE * 4))  # same for PNGs, which draft() can't shrink
    return image


def release_memory():
    """Hand freed memory back to the OS after a request (glibc keeps it otherwise)."""
    gc.collect()
    if _libc is not None:
        _libc.malloc_trim(0)


def prune_uploads():
    """Delete uploads and results older than UPLOAD_MAX_AGE so a public server's disk doesn't fill."""
    if UPLOAD_MAX_AGE <= 0:
        return
    cutoff = time.time() - UPLOAD_MAX_AGE
    for entry in os.scandir(app.config['UPLOAD_FOLDER']):
        if entry.is_file() and not entry.name.startswith('.') and entry.stat().st_mtime < cutoff:
            try:
                os.remove(entry.path)
            except OSError:
                pass


def style_transfer(content_image, style_image, encoder, decoder, alpha, device):
    transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),  # shorter side -> IMAGE_SIZE, aspect ratio kept
        transforms.ToTensor()
    ])
    content_image = transform(content_image).unsqueeze(0).to(device)
    style_image = transform(style_image).unsqueeze(0).to(device)

    with torch.inference_mode():
        content_feats = encoder(content_image, is_test=True)
        style_feats = encoder(style_image, is_test=True)

        stylized_feats = adaptive_instance_normalization(content_feats, style_feats)
        # alpha=1 -> full style, alpha=0 -> original content
        stylized_feats = alpha * stylized_feats + (1 - alpha) * content_feats

        return decoder(stylized_feats)


def save_image(image, path):
    image = image.cpu().clone().squeeze(0).clamp(0, 1)
    transforms.ToPILImage()(image).save(path)


def list_examples():
    """Pairs of (content, style, output) from examples/, named exampleN_{content,style,output}.*"""
    folder = BASE_DIR / 'examples'
    if not folder.is_dir():
        return []
    rows = []
    for content in sorted(folder.glob('*_content.*')):
        stem = content.name.rsplit('_content', 1)[0]
        style = next(iter(folder.glob(f'{stem}_style.*')), None)
        output = next(iter(folder.glob(f'{stem}_output.*')), None)
        if style and output:
            rows.append({'content': content.name, 'style': style.name, 'output': output.name})
    return rows


@app.route('/', methods=['GET', 'POST'])
def index():
    form = UploadForm()
    result_image = None
    content_filename = None
    style_filename = None
    error = None

    if form.validate_on_submit():
        prune_uploads()
        content_filename = save_upload(form.content.data) or existing_upload(form.content_path.data)
        style_filename = save_upload(form.style.data) or existing_upload(form.style_path.data)
        form.content_path.data = content_filename
        form.style_path.data = style_filename

        if not content_filename:
            error = 'Add a photo to paint. It needs to be a JPG, PNG, WebP or HEIC image.'
        elif not style_filename:
            error = 'Add a painting to copy the style from. It needs to be a JPG, PNG, WebP or HEIC image.'
        else:
            try:
                content_path = os.path.join(app.config['UPLOAD_FOLDER'], content_filename)
                style_path = os.path.join(app.config['UPLOAD_FOLDER'], style_filename)
                content_image = load_image(content_path)
                style_image = load_image(style_path)

                alpha = min(max(float(form.alpha.data), 0.0), 1.0)
                form.alpha.data = alpha
                stylized_image = style_transfer(content_image, style_image, encoder, decoder, alpha, device)

                # strength + style in the name, so a new setting never shows a cached old result
                style_tag = os.path.basename(style_filename).split('_', 1)[0]
                result_filename = f'stylized_{style_tag}_{int(round(alpha * 10))}_' + os.path.basename(content_filename)
                save_image(stylized_image, os.path.join(app.config['UPLOAD_FOLDER'], result_filename))
                result_image = result_filename
            except Exception as e:
                app.logger.exception('Style transfer failed')
                error = 'One of these images couldn\'t be read. Try a different JPG, PNG, WebP or HEIC image.'
            finally:
                content_image = style_image = stylized_image = None
                release_memory()

    return render_template('index.html', form=form, result_image=result_image,
                           content_image=content_filename, style_image=style_filename,
                           error=error, examples=list_examples())


@app.route('/uploads/<filename>')
def send_image(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/examples/<path:filename>')
def send_example(filename):
    return send_from_directory(BASE_DIR / 'examples', filename)


if __name__ == '__main__':
    # macOS AirPlay Receiver often occupies 5000, so the port is configurable
    app.run(host='127.0.0.1', port=int(os.environ.get('PORT', 5000)),
            debug=os.environ.get('FLASK_DEBUG') == '1')
