import math

import torch

def flat_then_cosine_scheduler(optimizer, n_epochss, flat_epochs, min_lr_ratio=1e-2): # min_lr_ratio = 0.01 and learning_rate=0.1 means Final LR: 0.001
    """
    Scheduler with flat LR for initial epochs, followed by cosine decay with a minimum LR floor.
    
    Args:
        optimizer: PyTorch optimizer.
        n_epochss: Total number of training epochs.
        flat_epochs: Number of epochs to keep LR flat before decay.
        min_lr_ratio: Minimum LR as a fraction of the initial LR (e.g., 1e-3 means LR decays to 0.001 * base LR).
    """
    def lr_lambda(current_epoch):
        if current_epoch < flat_epochs:
            return 1.0
        progress = float(current_epoch - flat_epochs) / float(max(1, n_epochss - flat_epochs))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return max(min_lr_ratio, cosine)
    
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

def linear_warmup_cosine_scheduler(optimizer, n_epochss, warmup_epochs, min_lr_ratio=1e-2): # min_lr_ratio = 0.01 and learning_rate=0.1 means Final LR: 0.001
    def lr_lambda(current_epoch):
        if current_epoch < warmup_epochs:
            return float(current_epoch) / float(max(1, warmup_epochs))
        progress = float(current_epoch - warmup_epochs) / float(max(1, n_epochss - warmup_epochs))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return max(min_lr_ratio / optimizer.defaults['lr'], cosine)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

def warmup_flat_then_cosine_scheduler(optimizer, n_epochs, warmup_epochs=5, flat_epochs=30, min_lr_ratio=1e-2, warmup_phase_initial_LR=0.0):
    """
    Args:
        warmup_phase_initial_LR: Starting LR ratio (e.g., 0.1 means 10% of base LR).
    """
    def lr_lambda(current_epoch):
        # Linear Warmup Phase
        if current_epoch < warmup_epochs:
            if warmup_epochs > 1:
                progress = float(current_epoch) / float(warmup_epochs - 1)
            else:
                progress = 1.0

            return warmup_phase_initial_LR + progress * (1.0 - warmup_phase_initial_LR)
        
        # Flat Phase
        elif current_epoch < warmup_epochs + flat_epochs:
            return 1.0
        
        # Cosine Decay Phase
        else:
            total_decay_epochs = max(1, n_epochs - (warmup_epochs + flat_epochs))
            progress = float(current_epoch - (warmup_epochs + flat_epochs)) / float(total_decay_epochs)
            progress = min(progress, 1.0) # Cap at 1.0
            
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            
            # Scale cosine to respect the min_lr_ratio floor correctly
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)