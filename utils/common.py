import random, os
from datetime import datetime

import numpy as np
import torch

def set_seed(seed_value):
    torch.cuda.empty_cache()

    torch.manual_seed(seed_value)
    torch.cuda.manual_seed(seed_value)
    torch.cuda.manual_seed_all(seed_value)
    random.seed(seed_value)
    np.random.seed(seed_value)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    torch.cuda.amp # Enable the usage of mixed precision training

def mkdir_timestamp_with_suffix(suffix, log_path=None):
    """
    this function checks if a folder with the name "logs" exists in the current directory 
    and if not, it creates a folder with the name "logs"
    then it creates a folder with the name consisting the current datetime and a user-specified suffix 
    inside the folder "logs".
  
    If a log_path is provided, it creates a subfolder inside the specified log_path instead.
   
    Example usage:
    folder_path = mkdir_timestamp_with_suffix("my_suffix")
    folder_path = mkdir_timestamp_with_suffix("my_suffix", "/path/to/logs")
    """
    logs_folder = log_path if log_path else "logs"
    
    if not os.path.exists(logs_folder):
        os.makedirs(logs_folder)
        print(f"Folder '{logs_folder}' created successfully.")
    
    current_datetime = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    
    folder_name = f"{current_datetime}_{suffix}"
    
    full_path = os.path.join(logs_folder, folder_name) # full path of the new folder inside the logs folder
    
    os.makedirs(full_path, exist_ok=True)
    print(f"Folder '{full_path}' created successfully.")
    
    return full_path  # full path of the created folder