import random, os, zipfile, pickle
import urllib.request
from collections import Counter

from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split
import torch
import torchvision as tv
import torchvision.transforms as transforms
from torchvision.transforms.functional import InterpolationMode # for trivialaugment
from torch.utils.data import Dataset, DataLoader
from torch.serialization import add_safe_globals

import numpy.core.multiarray
add_safe_globals([numpy.core.multiarray.scalar])

from utils.common import set_seed

def load_cifar100(n_classes, img_size=None, batch_size=128, seed_value=0, augmentation=None, mixup_alpha=1.0, cutmix_alpha=1.0, augmentation_probability=1.0, num_workers=2):
    """
    n_classes: number of classes to be selected randomly from the original CIFAR100 dataset
    img_size (tuple of two integers): size of images, (number of horizontal pixels, number of vertical pixels), often symmetric, e.g., (32,32) or (224,224) or (64,64)
    """
    set_seed(seed_value)

    if n_classes == 100:
        # Handling different built-in augmentation cases which could be applied using transforms
        if augmentation:
            if augmentation.lower() == 'trivialaugment':
                transform_train = transforms.Compose([
                    transforms.Resize((img_size[0], img_size[1])), # Resize images to match the input size expected by the model
                    transforms.RandomCrop(img_size[0], padding=4),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomApply(
                        [transforms.TrivialAugmentWide(num_magnitude_bins=31, interpolation=InterpolationMode.NEAREST, fill=None)],
                        p=augmentation_probability
                    ),
                    transforms.ToTensor(),
                    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
                ])

            elif augmentation.lower() == 'randaugment':
                transform_train = transforms.Compose([
                    transforms.Resize((img_size[0], img_size[1])),
                    transforms.RandomCrop(img_size[0], padding=4),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomApply(
                        [transforms.RandAugment(num_ops=2, magnitude=9, num_magnitude_bins=31)],
                        p=augmentation_probability
                    ),
                    transforms.ToTensor(),
                    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
                ])

            else:
                transform_train = transforms.Compose([
                    transforms.Resize((img_size[0], img_size[1])),
                    transforms.RandomCrop(img_size[0], padding=4),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
                ])
        
        else:
            transform_train = transforms.Compose([
                transforms.Resize((img_size[0], img_size[1])),
                transforms.RandomCrop(img_size[0], padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
            ])

        transform_test = transforms.Compose([
            transforms.Resize((img_size[0], img_size[1])),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])

        trainset_cifar100 = tv.datasets.CIFAR100(root='./data', train=True, download=True, transform=transform_train)
        testset_cifar100 = tv.datasets.CIFAR100(root='./data', train=False, download=True, transform=transform_test)

        generator = torch.Generator()
        generator.manual_seed(seed_value)

        def worker_init_fn(worker_id):   # Worker initialization
            np.random.seed(seed_value + worker_id)

        train_loader = DataLoader(
            trainset_cifar100, batch_size=128, shuffle=True, num_workers=num_workers,
            generator=generator, worker_init_fn=worker_init_fn
        )

        test_loader = DataLoader(
            testset_cifar100, batch_size=128, shuffle=False, num_workers=num_workers,
            generator=generator, worker_init_fn=worker_init_fn
        )

    elif n_classes != 100:
        trainset_cifar100 = tv.datasets.CIFAR100(root='./data_all', train=True, download=True)
        testset_cifar100 = tv.datasets.CIFAR100(root='./data_all', train=False, download=True)

        # Mapping of superclasses to subclasses for CIFAR100
        superclass_to_subclass = {
            'aquatic mammals': [4, 30, 55, 72, 95],
            'fish': [1, 32, 67, 73, 91],
            'flowers': [54, 62, 70, 82, 92],
            'food containers': [9, 10, 16, 28, 61],
            'fruit and vegetables': [0, 51, 53, 57, 83],
            'household electrical devices': [22, 39, 40, 86, 87],
            'household furniture': [5, 20, 25, 84, 94],
            'insects': [6, 7, 14, 18, 24],
            'large carnivores': [3, 42, 43, 88, 97],
            'large man-made outdoor things': [12, 17, 37, 68, 76],
            'large natural outdoor scenes': [23, 33, 49, 60, 71],
            'large omnivores and herbivores': [15, 19, 21, 31, 38],
            'medium-sized mammals': [34, 63, 64, 66, 75],
            'non-insect invertebrates': [26, 45, 77, 79, 99],
            'people': [2, 11, 35, 46, 98],
            'reptiles': [27, 29, 44, 78, 93],
            'small mammals': [36, 50, 65, 74, 80],
            'trees': [47, 52, 56, 59, 96],
            'vehicles 1': [8, 13, 48, 58, 90],
            'vehicles 2': [41, 69, 81, 85, 89]
        }

        n_selected_superclasses = int(n_classes / 5)
        selected_superclasses = random.sample(list(superclass_to_subclass.keys()), n_selected_superclasses)

        print(f'List of the Randomly Selected Superclasses of CIFAR100:\n{selected_superclasses}\n')

        def get_indices_and_mapping(dataset, superclasses, superclass_to_subclass):
            selected_indices = []
            subclass_mapping = {}
            new_label = 0
            for superclass in superclasses:
                for subclass in superclass_to_subclass[superclass]:
                    indices = np.where(np.array(dataset.targets) == subclass)[0]
                    selected_indices.extend(indices)
                    for index in indices:
                        subclass_mapping[index] = new_label
                    new_label += 1
            return selected_indices, subclass_mapping

        train_indices, train_mapping = get_indices_and_mapping(trainset_cifar100, selected_superclasses, superclass_to_subclass)
        test_indices, test_mapping = get_indices_and_mapping(testset_cifar100, selected_superclasses, superclass_to_subclass)

        train_data = trainset_cifar100.data[train_indices]
        train_targets = [train_mapping[i] for i in train_indices]
        test_data = testset_cifar100.data[test_indices]
        test_targets = [test_mapping[i] for i in test_indices]

        # Save the preprocessed data in CIFAR100 format
        os.makedirs('./data_all/cifar100_modified/10cl/cifar100_modified', exist_ok=True)
        def save_cifar100_modified(data, targets, file_name):
            with open(file_name, 'wb') as f:
                pickle.dump({
                    'data': data,
                    'labels': targets
                }, f)

        save_cifar100_modified(train_data, train_targets, './data_all/cifar100_modified/10cl/cifar100_modified/train')
        save_cifar100_modified(test_data, test_targets, './data_all/cifar100_modified/10cl/cifar100_modified/test')

        #Load the Preprocessed Dataset
        class CIFAR100Modified(Dataset):
            def __init__(self, root, train=True, transform=None):
                self.root = root
                self.transform = transform
                self.train = train

                filename = 'train' if train else 'test'
                with open(os.path.join(root, 'cifar100_modified', filename), 'rb') as f:
                    data_dict = pickle.load(f)
                    self.data = data_dict['data']
                    self.targets = data_dict['labels']

            def __len__(self):
                return len(self.data)
    
            def __getitem__(self, idx):
                img = self.data[idx]
                target = self.targets[idx]

                img = Image.fromarray(img) # Convert to PIL Image

                if self.transform:
                    img = self.transform(img)

                # ensure tensor
                if not isinstance(img, torch.Tensor):
                    img = transforms.ToTensor()(img)

                return img, target
        
        # Load the modified dataset without normalization
        class CIFAR100ModifiedNoTransform(Dataset):
            def __init__(self, root, train=True):
                self.root = root
                self.train = train

                # Load the dataset
                filename = 'train' if train else 'test'
                with open(os.path.join(root, 'cifar100_modified', filename), 'rb') as f:
                    data_dict = pickle.load(f)
                    self.data = data_dict['data']
                    self.targets = data_dict['labels']

            def __len__(self):
                return len(self.data)

            def __getitem__(self, idx):
                img = self.data[idx]
                target = self.targets[idx]
                img = transforms.ToTensor()(Image.fromarray(img))
                return img, target

        # DataLoader for the modified dataset without normalization (for calculating mean and std of the modified dataset/subset)
        trainset_cifar100_no_transform = CIFAR100ModifiedNoTransform(root='./data_all/cifar100_modified/10cl', train=True)
        train_loader_no_transform = DataLoader(trainset_cifar100_no_transform, batch_size=128, shuffle=True, num_workers=2)

        def calculate_mean_std(loader):
            mean = 0.0
            std = 0.0
            total_images_count = 0
            for images, _ in loader:
                images_count_in_batch = images.size(0)
                images = images.view(images_count_in_batch, images.size(1), -1)
                mean += images.mean(2).sum(0)
                std += images.std(2).sum(0)
                total_images_count += images_count_in_batch

            mean /= total_images_count
            std /= total_images_count
            return mean, std

        dataset_mean, dataset_std = calculate_mean_std(train_loader_no_transform)  # Calculate mean and std for modified CIFAR100
        print(f'Calculated mean: {dataset_mean}')
        print(f'Calculated std: {dataset_std}\n')

        # Define transformations with the updated normalization values
        
        if augmentation:        
            if augmentation.lower() == 'trivialaugment':
                transform_train = transforms.Compose([
                    transforms.Resize((img_size[0], img_size[1])),
                    transforms.RandomCrop(img_size[0], padding=4),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomApply(
                        [transforms.TrivialAugmentWide(num_magnitude_bins=31, interpolation=InterpolationMode.NEAREST, fill=None)],
                        p=augmentation_probability
                    ),
                    transforms.ToTensor(),
                    transforms.Normalize(dataset_mean.tolist(), dataset_std.tolist())
                ])

            elif augmentation.lower() == 'randaugment':
                transform_train = transforms.Compose([
                    transforms.Resize((img_size[0], img_size[1])),
                    transforms.RandomCrop(img_size[0], padding=4),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomApply(
                        [transforms.RandAugment(num_ops=2, magnitude=9, num_magnitude_bins=31)],
                        p=augmentation_probability
                    ),
                    transforms.ToTensor(),
                    transforms.Normalize(dataset_mean.tolist(), dataset_std.tolist())
                ])
            else:
                transform_train = transforms.Compose([
                    transforms.Resize((img_size[0], img_size[1])),
                    transforms.RandomCrop(img_size[0], padding=4),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize(dataset_mean.tolist(), dataset_std.tolist())
                ])

        else:
            transform_train = transforms.Compose([
                transforms.Resize((img_size[0], img_size[1])),
                transforms.RandomCrop(img_size[0], padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(dataset_mean.tolist(), dataset_std.tolist())
            ])

        transform_test = transforms.Compose([
            transforms.Resize((img_size[0], img_size[1])),
            transforms.ToTensor(),
            transforms.Normalize(dataset_mean.tolist(), dataset_std.tolist())
        ])

        trainset_cifar100_modified = CIFAR100Modified(root='./data_all/cifar100_modified/10cl', train=True, transform=transform_train)
        testset_cifar100_modified = CIFAR100Modified(root='./data_all/cifar100_modified/10cl', train=False, transform=transform_test)

        generator = torch.Generator()
        generator.manual_seed(seed_value)

        def worker_init_fn(worker_id):
            np.random.seed(seed_value + worker_id)

        train_loader = DataLoader(
            trainset_cifar100_modified, batch_size=128, shuffle=True, num_workers=2,
            generator=generator, worker_init_fn=worker_init_fn
        )

        test_loader = DataLoader(
            testset_cifar100_modified, batch_size=128, shuffle=False, num_workers=2,
            generator=generator, worker_init_fn=worker_init_fn
        )

    print(f'Training set size: {len(train_loader.dataset)}')
    print(f'Test set size: {len(test_loader.dataset)}')
    
    dev_loader = None

    # metadata_file to be included here

    return train_loader, dev_loader, test_loader

def load_tinyimagenet(n_classes=200, img_size=None, batch_size=128, seed_value=0, augmentation=None, mixup_alpha=1.0, cutmix_alpha=1.0, augmentation_probability=1.0, metadata_path=None, data_dir=None, num_workers=2):
    set_seed(seed_value)

    def download_and_extract_tiny_imagenet(destination='./datasets'):
        dataset_folder = os.path.join(destination, 'tiny-imagenet-200')
        train_dir = os.path.join(dataset_folder, 'train')
        zip_path = os.path.join(destination, 'tiny-imagenet-200.zip')
        url = 'http://cs231n.stanford.edu/tiny-imagenet-200.zip'

        # Check if dataset already exists
        if os.path.exists(dataset_folder):
            print(f'Tiny ImageNet already exists at: {dataset_folder}')
            return os.path.join(dataset_folder, 'train')

        os.makedirs(destination, exist_ok=True)

        print('Downloading Tiny ImageNet...')
        urllib.request.urlretrieve(url, zip_path)

        print('Extracting Tiny ImageNet...')
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(destination)

        print('Download and extraction complete.')
        return os.path.join(dataset_folder, 'train')

    class TinyImageNetSubset(Dataset):
        def __init__(self, image_paths, labels, transform=None):
            self.image_paths = image_paths
            self.labels = labels
            self.transform = transform

        def __len__(self):
            return len(self.image_paths)

        def __getitem__(self, idx):
            img = Image.open(self.image_paths[idx]).convert('RGB')
            label = self.labels[idx]
            if self.transform:
                img = self.transform(img)
            return img, label

    # Load and filter classes
    def load_class_images(data_dir, selected_classes):
        image_paths = []
        labels = []
        class_to_idx = {cls: i for i, cls in enumerate(selected_classes)}

        for cls in selected_classes:
            cls_dir = os.path.join(data_dir, cls, 'images')
            imgs = [os.path.join(cls_dir, fname) for fname in os.listdir(cls_dir)]
            image_paths.extend(imgs)
            labels.extend([class_to_idx[cls]] * len(imgs))

        return image_paths, labels

    def stratified_split(image_paths, labels, train_ratio=0.8, dev_ratio=0.1, seed=seed_value):
        np.random.seed(seed_value)
        train_paths, dev_paths, test_paths = [], [], []
        train_labels, dev_labels, test_labels = [], [], []

        labels = np.array(labels)
        image_paths = np.array(image_paths)

        for cls in np.unique(labels):
            cls_indices = np.where(labels == cls)[0]
            np.random.shuffle(cls_indices)
            n = len(cls_indices)
            n_train = int(n * train_ratio)
            n_dev = int(n * dev_ratio)

            train_idx = cls_indices[:n_train]
            dev_idx = cls_indices[n_train:n_train + n_dev]
            test_idx = cls_indices[n_train + n_dev:]

            train_paths.extend(image_paths[train_idx])
            train_labels.extend(labels[train_idx])

            dev_paths.extend(image_paths[dev_idx])
            dev_labels.extend(labels[dev_idx])

            test_paths.extend(image_paths[test_idx])
            test_labels.extend(labels[test_idx])

        return (train_paths, train_labels), (dev_paths, dev_labels), (test_paths, test_labels)

    def save_metadata(selected_classes, image_paths, labels, output_path='subset_metadata.txt'):
        class_counts = {cls: 0 for cls in selected_classes}
        for label in labels:
            class_name = selected_classes[label]
            class_counts[class_name] += 1

        with open(output_path, 'w') as f:
            f.write('Selected Classes:\n')
            for i, cls in enumerate(selected_classes):
                f.write(f'{i}: {cls} ({class_counts[cls]} images)\n')

    def compute_mean_std(dataset, batch_size=batch_size):
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)
        mean = 0.0
        std = 0.0
        total_images = 0

        for images, _ in loader:
            batch_size = images.size(0)
            images = images.view(batch_size, 3, -1)
            mean += images.mean(2).sum(0)
            std += images.std(2).sum(0)
            total_images += batch_size

        mean /= total_images
        std /= total_images
        return mean, std

    def create_dataloaders_with_norm(
        data_dir,
        n_classes=50,
        batch_size=64,
        seed_value=seed_value,
        num_workers=2,
        metadata_path=metadata_path):

        generator = torch.Generator()
        generator.manual_seed(seed_value)

        def worker_init_fn(worker_id):
            np.random.seed(seed_value + worker_id)

        # Select classes; ensure only actual directories (class folders) are picked
        all_classes = sorted([
            d for d in os.listdir(data_dir) 
            if os.path.isdir(os.path.join(data_dir, d))
        ])

        if len(all_classes) < n_classes:
            raise ValueError(f'Requested {n_classes} classes, but only found {len(all_classes)} in {data_dir}')
        
        selected_classes = random.sample(all_classes, n_classes)

        image_paths, labels = load_class_images(data_dir, selected_classes)

        save_metadata(selected_classes, image_paths, labels, output_path=metadata_path)

        (train_paths, train_labels), (dev_paths, dev_labels), (test_paths, test_labels) = stratified_split(
            image_paths, labels, seed=seed_value)

        # Compute mean and std from raw train set
        temp_train_dataset = TinyImageNetSubset(train_paths, train_labels, transform=transforms.ToTensor())
        mean, std = compute_mean_std(temp_train_dataset)

        if augmentation:
            if augmentation.lower() == 'trivialaugment':
                transform_train = transforms.Compose([
                    transforms.Resize((img_size[0], img_size[1])),
                    transforms.RandomCrop(img_size[0], padding=4),
                    transforms.RandomApply(
                        [transforms.TrivialAugmentWide(num_magnitude_bins=31, interpolation=InterpolationMode.NEAREST, fill=None)],
                        p=augmentation_probability
                    ),
                    transforms.ToTensor(),
                    transforms.Normalize(mean.tolist(), std.tolist())
                ])
            
            elif augmentation.lower() == 'randaugment':
                transform_train = transforms.Compose([
                    transforms.Resize((img_size[0], img_size[1])),
                    transforms.RandomCrop(img_size[0], padding=4),
                    transforms.RandomApply(
                        [transforms.RandAugment(num_ops=2, magnitude=9, num_magnitude_bins=31)],
                        p=augmentation_probability
                    ),
                    transforms.ToTensor(),
                    transforms.Normalize(mean.tolist(), std.tolist())
                ])
            
            else:
                transform_train = transforms.Compose([
                    transforms.Resize((img_size[0], img_size[1])),
                    transforms.RandomCrop(img_size[0], padding=4),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize(mean.tolist(), std.tolist())
                ])

        else:
            transform_train = transforms.Compose([
                transforms.Resize((img_size[0], img_size[1])),
                transforms.RandomCrop(img_size[0], padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean.tolist(), std.tolist())
            ])

        transform_eval = transforms.Compose([
            transforms.Resize((img_size[0], img_size[1])),
            transforms.ToTensor(),
            transforms.Normalize(mean.tolist(), std.tolist())
        ])

        transform_test = transforms.Compose([
            transforms.Resize((img_size[0], img_size[1])),
            transforms.ToTensor(),
            transforms.Normalize(mean.tolist(), std.tolist())
        ])

        train_dataset = TinyImageNetSubset(train_paths, train_labels, transform=transform_train)
        dev_dataset = TinyImageNetSubset(dev_paths, dev_labels, transform=transform_eval)
        test_dataset = TinyImageNetSubset(test_paths, test_labels, transform=transform_test)

        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, generator=generator, worker_init_fn=worker_init_fn)

        dev_loader = DataLoader(
            dev_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, generator=generator, worker_init_fn=worker_init_fn)

        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, generator=generator, worker_init_fn=worker_init_fn)

        return train_loader, dev_loader, test_loader, mean, std

    data_dir = download_and_extract_tiny_imagenet()

    train_loader, dev_loader, test_loader, mean, std = create_dataloaders_with_norm(
        data_dir=data_dir,
        n_classes=n_classes,
        batch_size=batch_size,
        seed_value=seed_value,
        num_workers=num_workers
        )

    print(f'Training set size: {len(train_loader.dataset)}')
    print(f'Dev set size: {len(dev_loader.dataset)}')
    print(f'Test set size: {len(test_loader.dataset)}')

    return train_loader, dev_loader, test_loader

def load_dataset(
        dataset,
        n_classes,
        img_size,
        batch_size=64,
        seed_value=0,
        num_workers=2,
        metadata_path=None, 
        data_dir=None,
        augmentation=None,
        ):

    if dataset.lower() == 'cifar100':
        train_loader, dev_loader, test_loader = load_cifar100(n_classes=n_classes, img_size=img_size, batch_size=batch_size, seed_value=seed_value, augmentation=None, num_workers=num_workers)
    elif dataset.lower() == 'tinyimagenet':
        train_loader, dev_loader, test_loader = load_tinyimagenet(n_classes=n_classes, img_size=img_size, batch_size=batch_size, seed_value=seed_value, metadata_path=metadata_path, data_dir=None, augmentation=None, num_workers=num_workers)

    return train_loader, dev_loader, test_loader