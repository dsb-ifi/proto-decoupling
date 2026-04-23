from torchvision import transforms
from PIL import Image, ImageFilter, ImageOps
import random
import torch

# Mostly copied from MaSSL implementation: https://github.com/sthalles/MaSSL/blob/main/main_massl.py

class GaussianBlur(object):
    """Gaussian blur augmentation from SimCLR: https://arxiv.org/abs/2002.05709"""

    def __init__(self, sigma=[.1, 2.]):
        self.sigma = sigma

    def __call__(self, x):
        sigma = random.uniform(self.sigma[0], self.sigma[1])
        x = x.filter(ImageFilter.GaussianBlur(radius=sigma))
        return x


class Solarize(object):
    """Solarize augmentation from BYOL: https://arxiv.org/abs/2006.07733"""

    def __call__(self, x):
        return ImageOps.solarize(x)


class DataAugmentationMiMESLocal:
    def __init__(self, local_crops_scale, local_crops_number):
        
        flip_and_color_jitter = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomApply(
                    [
                        transforms.ColorJitter(
                            brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1
                        )
                    ],
                    p=0.8,
                ),
                transforms.RandomGrayscale(p=0.2),
            ]
        )
        normalize = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406),
                                    (0.229, 0.224, 0.225)),
            ]
        )

        # transformation for the local small crops
        self.local_crops_number = local_crops_number
        self.local_transfo = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    96, scale=local_crops_scale, interpolation=Image.BICUBIC
                ),
                flip_and_color_jitter,
                transforms.RandomApply(
                    [GaussianBlur([0.1, 2.0])], p=0.5),
                normalize,
            ]
        )

    def make_augmentations(self, image):
        crops = []
        for _ in range(self.local_crops_number):
            crops.append(self.local_transfo(image))
        # Shape (n_crops, channels, height, width)
        return torch.stack(crops, 0)

    def __call__(self, image):
        if isinstance(image, list) and len(image) == 1:
            image = image[0]
        return self.make_augmentations(image)


class DataAugmentationMiMESGlobal:
    def __init__(self, global_crops_scale):

        flip_and_color_jitter = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomApply(
                    [
                        transforms.ColorJitter(
                            brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1
                        )
                    ],
                    p=0.8,
                ),
                transforms.RandomGrayscale(p=0.2),
            ]
        )
        normalize = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406),
                                    (0.229, 0.224, 0.225)),
            ]
        )

        # first global crop
        self.global_transfo1 = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    224, scale=global_crops_scale, interpolation=Image.BICUBIC
                ),
                flip_and_color_jitter,
                transforms.RandomApply(
                    [GaussianBlur([0.1, 2.0])], p=1.0),
                normalize,
            ]
        )
        # second global crop
        self.global_transfo2 = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    224, scale=global_crops_scale, interpolation=Image.BICUBIC
                ),
                flip_and_color_jitter,
                transforms.RandomApply(
                    [GaussianBlur([0.1, 2.0])], p=0.1),
                transforms.RandomApply([Solarize()], p=0.2),
                normalize,
            ]
        )

    def make_augmentations(self, image):
        crops_glob = []
        crops_glob.append(self.global_transfo1(image))
        crops_glob.append(self.global_transfo2(image))

        return torch.stack(crops_glob, 0)

    def __call__(self, image):
        if isinstance(image, list) and len(image) == 1:
            image = image[0]
        return self.make_augmentations(image)


class DataAugmentationMiMES:
    def __init__(self, global_crops_scale, local_crops_scale, local_crops_number):
        self.global_augs = DataAugmentationMiMESGlobal(
            global_crops_scale=global_crops_scale,
        )
        self.local_crops_number = local_crops_number
        self.local_augs = None

        if self.local_crops_number > 0:
            self.local_augs = DataAugmentationMiMESLocal(
                local_crops_scale=local_crops_scale,
                local_crops_number=local_crops_number,
            )

    def __call__(self, image):
        global_crops = self.global_augs(image)
        if self.local_augs is None:
            return global_crops

        local_crops = self.local_augs(image)
        return global_crops, local_crops

class ValidationAugmentation:
    def __init__(self):
        self.normalize = transforms.Compose([
        transforms.Resize(256, interpolation=3),  # Resize shortest side to 224px
        transforms.CenterCrop(224),  # Take the center 224x224 region
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    def __call__(self, image):
        if isinstance(image, list):
            # Image is a list of images, make augmentations of each image
            return [self.normalize(x) for x in image]
        else:
            return self.normalize(image)

