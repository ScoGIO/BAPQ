"""Dataset helpers shared by the standard and AdaGQ training entrypoints."""

from __future__ import annotations

import os
import zipfile
from dataclasses import dataclass

import torchvision
from torchvision import transforms
from torchvision.datasets import ImageFolder


class TinyImageNet(ImageFolder):
    """TinyImageNet-200 dataset with torchvision-compatible train/test splits."""

    url = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
    filename = "tiny-imagenet-200.zip"
    base_folder = "tiny-imagenet-200"

    def __init__(self, root, train=True, transform=None, download=False):
        self.root = root
        self.train = train
        self.dataset_dir = os.path.join(root, self.base_folder)
        if download:
            self._download()
        self._prepare_val_folder()
        split_dir = os.path.join(self.dataset_dir, "train" if train else "val")
        if not os.path.isdir(split_dir):
            raise RuntimeError(
                f"TinyImageNet split not found at {split_dir}. "
                "Download tiny-imagenet-200.zip into data_root or use --dataset tinyimagenet with download enabled."
            )
        super().__init__(split_dir, transform=transform)
        self.targets = [sample[1] for sample in self.samples]

    def _download(self):
        if os.path.isdir(self.dataset_dir):
            return
        os.makedirs(self.root, exist_ok=True)
        archive = os.path.join(self.root, self.filename)
        if not os.path.exists(archive):
            torchvision.datasets.utils.download_url(self.url, self.root, filename=self.filename)
        with zipfile.ZipFile(archive, "r") as zip_ref:
            zip_ref.extractall(self.root)

    def _prepare_val_folder(self):
        val_dir = os.path.join(self.dataset_dir, "val")
        images_dir = os.path.join(val_dir, "images")
        annotations = os.path.join(val_dir, "val_annotations.txt")
        if not os.path.isdir(images_dir) or not os.path.exists(annotations):
            return
        with open(annotations, "r", encoding="utf-8") as handle:
            for line in handle:
                image_name, class_name, *_ = line.strip().split("\t")
                class_dir = os.path.join(val_dir, class_name)
                os.makedirs(class_dir, exist_ok=True)
                src = os.path.join(images_dir, image_name)
                dst = os.path.join(class_dir, image_name)
                if os.path.exists(src) and not os.path.exists(dst):
                    os.replace(src, dst)

        # ImageFolder treats every direct child directory as a class.  After the
        # TinyImageNet validation images are moved into class folders, the
        # original ``val/images`` directory must not remain as an empty class
        # directory, otherwise torchvision raises ``Found no valid file for the
        # classes images`` when loading the validation split.
        if os.path.isdir(images_dir) and not os.listdir(images_dir):
            os.rmdir(images_dir)


@dataclass(frozen=True)
class DatasetSetup:
    dataset_class: type
    num_classes: int
    in_channels: int
    image_size: int
    train_transform: object
    test_transform: object


def normalize_dataset_name(dataset: str) -> str:
    """Return a canonical dataset identifier used throughout training."""

    if not dataset:
        return ""

    normalized = dataset.lower().strip()
    lookup_key = normalized.replace('-', '')
    mapping = {
        "fashionmnist": "fashion-mnist",
        "fmnist": "fashion-mnist",
        "cifat10": "cifar10",
        "tinyimagenet200": "tinyimagenet",
        "tinyimagenet": "tinyimagenet",
    }
    return mapping.get(lookup_key, lookup_key)


def build_dataset_setup(dataset: str) -> DatasetSetup:
    """Build dataset metadata and transforms for a canonical dataset name."""

    train_transform = transforms.ToTensor()
    test_transform = transforms.ToTensor()

    if dataset == 'mnist':
        return DatasetSetup(torchvision.datasets.MNIST, 10, 1, 28, train_transform, test_transform)
    if dataset == 'fashion-mnist':
        return DatasetSetup(torchvision.datasets.FashionMNIST, 10, 1, 28, train_transform, test_transform)
    if dataset == 'cifar10':
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2023, 0.1994, 0.2010)
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        return DatasetSetup(torchvision.datasets.CIFAR10, 10, 3, 32, train_transform, test_transform)
    if dataset == 'cifar100':
        mean = (0.5071, 0.4867, 0.4408)
        std = (0.2675, 0.2565, 0.2761)
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        return DatasetSetup(torchvision.datasets.CIFAR100, 100, 3, 32, train_transform, test_transform)
    if dataset == 'tinyimagenet':
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
        train_transform = transforms.Compose([
            transforms.RandomCrop(64, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        return DatasetSetup(TinyImageNet, 200, 3, 64, train_transform, test_transform)
    raise ValueError(f"Unsupported dataset: {dataset}")
