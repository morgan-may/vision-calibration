import numpy as np
import torch
from torch.serialization import add_safe_globals

import numpy.core.multiarray
add_safe_globals([numpy.core.multiarray.scalar])

def train(model, train_loader, criterion, optimizer, device, scheduler=None):
    model.train()
    running_loss = 0.0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    if scheduler:
        scheduler.step()

    epoch_loss = running_loss / len(train_loader)
    print(f'Loss: {epoch_loss:.4f}')
    return


def cutmix_data(x, y, alpha=1.0, np_rng=None, torch_rng=None):
    '''Compute the cutmix data. Return cutmixed inputs, pairs of targets, and lambda'''
    if np_rng is None:
        np_rng = np.random
    if torch_rng is None:
        torch_rng = torch.default_generator

    if alpha > 0:
        lam = np_rng.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size(0)
    rand_index = torch.randperm(batch_size, generator=torch_rng).to(x.device)

    target_a = y
    target_b = y[rand_index]

    bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(), lam, np_rng)

    x[:, :, bbx1:bbx2, bby1:bby2] = x[rand_index, :, bbx1:bbx2, bby1:bby2]
    return x, target_a, target_b, lam

# for generating random bounding box for CutMix
def rand_bbox(size, lam, np_rng):
    W = size[2]
    H = size[3]
    cut_rat = np.sqrt(1. - lam)

    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    cx = np_rng.randint(W)
    cy = np_rng.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2

def train_cutmix(model, train_loader, criterion, optimizer, device, alpha=1.0, augmentation_probability=1.0, np_rng=None, torch_rng=None, scheduler=None):
    """
    augmentation_probability -> float : Probability that augmentation is applied on a batch
    For reproducibility, the random number generators (RNGs) for both numpy and torch can be passed as arguments.
    For reproducibility, the random number generators (RNGs) could be seeded themselves, before being passed as arguments.
    """
    model.train()
    running_loss = 0.0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        if np_rng.rand() < augmentation_probability:
            # Apply CutMix augmentation:
            inputs, targets_a, targets_b, lam = cutmix_data(inputs, labels, alpha, np_rng, torch_rng)
            outputs = model(inputs)
            loss = lam * criterion(outputs, targets_a) + (1 - lam) * criterion(outputs, targets_b)
        else:
            # No CutMix is applied (standard loss)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    if scheduler:
        scheduler.step()
    
    epoch_loss = running_loss / len(train_loader)
    print(f'Loss: {epoch_loss:.4f}')
    return {
        'numpy': np_rng.get_state(),
        'torch': torch_rng.get_state()
    }

def mixup_data(x, y, alpha=1.0, np_rng=None, torch_rng=None):
    '''Compute the mixup data. Return mixed inputs, pairs of targets, and lambda'''
    '''Produces the same number of synthetic data points as the input dataset, i.e. same as len(x)'''
    if np_rng is None:
        np_rng = np.random
    if torch_rng is None:
        torch_rng = torch.default_generator

    if alpha > 0:
        lam = np_rng.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size()[0]
    index = torch.randperm(batch_size, generator=torch_rng).to(x.device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

def train_mixup(model, train_loader, criterion, optimizer, device, alpha=1.0, augmentation_probability=1.0, np_rng=None, torch_rng=None, scheduler=None):
    """
    augmentation_probability -> float : Probability that augmentation is applied on a batch
    For reproducibility, the random number generators (RNGs) for both numpy and torch can be passed as arguments.
    For reproducibility, the random number generators (RNGs) could be seeded themselves, before being passed as arguments.
    """
    model.train()
    running_loss = 0.0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        if np_rng.rand() < augmentation_probability:
            # Apply mixup augmentation
            inputs, targets_a, targets_b, lam = mixup_data(inputs, labels, alpha, np_rng, torch_rng)
            outputs = model(inputs)
            loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
        else:
            # No mixup is applied (standard loss)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

        optimizer.zero_grad()        
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    if scheduler:
        scheduler.step()

    epoch_loss = running_loss / len(train_loader)
    print(f'Loss: {epoch_loss:.4f}')
    return {
        'numpy': np_rng.get_state(),
        'torch': torch_rng.get_state()
    }