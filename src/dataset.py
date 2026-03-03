import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

# The path to our EuroSAT dataset
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'EuroSAT')

# These are the 10 terrain classes in our dataset
CLASS_NAMES = [
    'AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway',
    'Industrial', 'Pasture', 'PermanentCrop', 'Residential',
    'River', 'SeaLake'
]

def get_transforms():
    """
    Define how we process each image before feeding it to the model.
    Every image gets resized, converted to a tensor, and normalized.
    """
    return transforms.Compose([
        transforms.Resize((64, 64)),       # Resize every image to 64x64 pixels
        transforms.ToTensor(),             # Convert image to numbers (0-1 range)
        transforms.Normalize(              # Normalize using ImageNet values
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

def get_dataloaders(batch_size=32):
    """
    Load the dataset, split into train/validation/test sets,
    and return DataLoaders for each.
    """
    # Load all images from the EuroSAT folder
    # It automatically uses subfolder names as class labels
    full_dataset = datasets.ImageFolder(
        root=DATA_DIR,
        transform=get_transforms()
    )

    # Calculate split sizes: 70% train, 15% validation, 15% test
    total = len(full_dataset)
    train_size = int(0.7 * total)
    val_size = int(0.15 * total)
    test_size = total - train_size - val_size

    # Randomly split the dataset
    train_set, val_set, test_set = random_split(
        full_dataset, [train_size, val_size, test_size]
    )

    # DataLoaders handle batching and shuffling automatically
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    print(f"Dataset loaded: {total} images total")
    print(f"Train: {train_size} | Validation: {val_size} | Test: {test_size}")

    return train_loader, val_loader, test_loader

if __name__ == '__main__':
    train_loader, val_loader, test_loader = get_dataloaders()

    