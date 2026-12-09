import os

from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import transforms

# Painter by Numbers contains a few very large (trusted) images that trip PIL's decompression-bomb limit
Image.MAX_IMAGE_PIXELS = None
# tolerate slightly truncated files instead of raising
ImageFile.LOAD_TRUNCATED_IMAGES = True


class ImageFolderDataset(Dataset):
    def __init__(self, root, transform=None, max_images=None):
        super(ImageFolderDataset, self).__init__()
        self.root = root
        self.transform = transform
        self.files = sorted(p for p in os.listdir(root)
                            if p.lower().endswith(('.jpg', '.png', '.jpeg')))
        if max_images:
            self.files = self.files[:max_images]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        # a few dataset files are corrupt; skip to the next image instead of crashing a long run
        for offset in range(len(self.files)):
            image_path = os.path.join(self.root, self.files[(idx + offset) % len(self.files)])
            try:
                image = Image.open(image_path)
                # some dataset images are huge (hundreds of megapixels); for JPEGs let the decoder
                # downscale while loading instead of decoding at full size
                image.draft('RGB', (1024, 1024))
                image = image.convert('RGB')
                break
            except (OSError, ValueError, SyntaxError) as e:
                print(f'Skipping unreadable image {image_path}: {e}')
        else:
            raise RuntimeError(f'No readable images in {self.root}')

        if self.transform:
            image = self.transform(image)

        return image


def get_transform(size, crop, final_size):
    transform_list = []
    if size > 0:
        transform_list.append(transforms.Resize(size))
    if crop:
        transform_list.append(transforms.RandomCrop(final_size))
    else:
        transform_list.append(transforms.Resize((final_size, final_size)))

    transform_list.append(transforms.ToTensor())
    return transforms.Compose(transform_list)


def calc_mean_std(feat, eps=1e-5):
    # feat: [batch size, channels, h, w]
    size = feat.size()
    assert len(size) == 4
    batch_size, channels = size[:2]
    flat = feat.reshape(batch_size, channels, -1)
    feat_mean = flat.mean(dim=2).view(batch_size, channels, 1, 1)
    feat_var = flat.var(dim=2, unbiased=False) + eps
    feat_std = feat_var.sqrt().view(batch_size, channels, 1, 1)
    return feat_mean, feat_std


def adaptive_instance_normalization(content_feat, style_feat):
    # AdaIN(x, y) = sigma(y) * (x - mu(x)) / sigma(x) + mu(y)
    size = content_feat.size()
    style_mean, style_std = calc_mean_std(style_feat)
    content_mean, content_std = calc_mean_std(content_feat)
    normalized_content_feat = (content_feat - content_mean.expand(size)) / content_std.expand(size)
    return normalized_content_feat * style_std.expand(size) + style_mean.expand(size)
