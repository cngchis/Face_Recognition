import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
import os

trans = transforms.Compose(
    [
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
    ]
)


class CustomImageDataset(Dataset):
    def __init__(self, image_paths, labels, transform=trans):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = self.labels[idx]
        return image, label


def save_split_dataset(dataset, save_path):
    images = []
    labels = []
    for image, label in dataset:
        images.append(image)
        labels.append(label)
    images = torch.stack(images)
    labels = torch.tensor(labels)
    torch.save({"images": images, "labels": labels}, save_path)


def get_dataloader(
    DATA_DIR="./data/raw",
    transform=trans,
    batch_size=32,
    num_workers=10,
    save_dir="./data/processed/",
):
    splits = ["train", "val", "test"]
    loaders = {}

    for split in splits:
        split_dir = os.path.join(DATA_DIR, split)
        image_paths = []
        labels = []
        classes = sorted(os.listdir(split_dir))
        for idx, cls in enumerate(classes):
            cls_dir = os.path.join(split_dir, cls)
            for fname in os.listdir(cls_dir):
                if fname.endswith(".jpg") or fname.endswith(".png"):
                    image_paths.append(os.path.join(cls_dir, fname))
                    labels.append(idx)
        dataset = CustomImageDataset(image_paths, labels, transform=transform)

        save_path = os.path.join(save_dir, f"{split}_dataset.pt")
        save_split_dataset(dataset, save_path)

        shuffle = True if split == "train" else False
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers
        )
        loaders[split] = loader

    return loaders["train"], loaders["val"], loaders["test"]
