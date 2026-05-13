import sys, os

import pandas as pd
import torch

def settings_logger(seed_value,batch_size,num_workers,lr,log_file_full_path,momentum=None,weight_decay=None):
    """
    lr: learning rate (static)
    """

    with open(log_file_full_path, "w") as log_file:
        stdoutOrigin = sys.stdout
        sys.stdout = log_file

        try:
            print(f"PyTorch version: {torch.__version__}")
            print(f"Using device: {'cuda' if torch.cuda.is_available() else 'cpu'}")

            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                cuda_version = torch.version.cuda
                print(f"GPU: {gpu_name}")
                print(f"CUDA Version: {cuda_version}")
            else:
                print("No GPU or CUDA available")

            print(f"Seed value: {seed_value}")
            print(f"Batch size: {batch_size}")
            print(f"num_workers: {num_workers}")
            print(f"Learning rate (static): {lr}")

        finally:
            sys.stdout.flush()
            sys.stdout = stdoutOrigin

class MetricLogger:
    def __init__(self, csv_filename, csv_file_path):
        self.file_path = os.path.join(csv_file_path, csv_filename)
        self.df = None
        self.column_order = [
            "Accuracy", "ECE", "NLL", "ECE stable-binning", "MCE", "RMSCE", 
            "classwise-ECE", "SCE", "ACE", "SKCE unbiased-linear", "SKCE unbiased-quadratic", "top_k_calibration_error", 
            "overconfidence_error", "Brier score", "Time (Sec)"
        ]
        
        os.makedirs(csv_file_path, exist_ok=True)

    def log_epoch(self, epoch, metrics_dict):
        """
        Logs metrics, sorts columns dynamically on the first call, 
        and appends the row to the CSV file.
        """
        row_data = {"Epoch": epoch}
        row_data.update(metrics_dict)

        # On the first epoch determine the column structure
        if self.df is None:
            provided_keys = list(metrics_dict.keys())
            # Sort keys based on the priority list
            sorted_metrics = [m for m in self.column_order if m in provided_keys]
            extra_keys = [k for k in provided_keys if k not in self.column_order]  # Capture any extra keys not in the priority list
            
            self.columns = ["Epoch"] + sorted_metrics + extra_keys
            self.df = pd.DataFrame(columns=self.columns)

        new_row_df = pd.DataFrame([row_data], columns=self.columns) # Create a single-row DataFrame for the current epoch
        
        self.df = pd.concat([self.df, new_row_df], ignore_index=True) # Append to the internal dataframe track

        # Write to CSV; write header only if the file doesn't exist yet
        write_header = not os.path.exists(self.file_path)
        new_row_df.to_csv(self.file_path, mode='a', index=False, header=write_header)

    def get_df(self):
        """Return the full dataframe accumulated so far."""
        return self.df