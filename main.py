import math, sys, os, traceback
from datetime import datetime
from time import time

import numpy as np
import pandas as pd
import torch
import timm
from sklearn.metrics import accuracy_score
from torch.serialization import add_safe_globals

import numpy.core.multiarray
add_safe_globals([numpy.core.multiarray.scalar])

from utils.common import set_seed, mkdir_timestamp_with_suffix
from utils.loggers import settings_logger, MetricLogger
from utils.datasets import load_dataset
from utils.learning_rate_schedulers import flat_then_cosine_scheduler, warmup_flat_then_cosine_scheduler
import train, test
from metrics.calibration_metrics import compute_calibration_metrics
from metrics.proper_scoring_rules import compute_brier_score
from utils.plot import plot_metric_vs_epoch, plot_calibration_diagrams

run_numbers = [1]#,2,3]

models = {'ResNets': ['resnet18']#,'resnet34'],
        #   'DenseNets': ['densenet121']
        # 'ViTs': ['vit_base_patch16_224']# ['vit_tiny_patch16_224','vit_small_patch16_224']
          }

pretrained_flags = {#'pretrained':True,
                    'RandomWeight':False # i.e. in the case of RandomWeight, pretraining is False
                    }

datasets = ['TinyImageNet'] #['CIFAR100','TinyImageNet']
n_classes_ratios = [0.1] # [1.0, 0.8, 0.5, 0.3, 0.1]
batch_size = 128
num_workers = 2  # number of threads for loading the dataloaders (trainloader and testloader)

augmentations = ['mixup','cutmix','RandAugment','trivialaugment']

n_epochs = 2

flat_epochs = math.floor(n_epochs * 0.2)

learning_rate = 0.05 # static learning rate

n_bins_ece = 15
n_bins_classwise_ece = 100
# -> choose a high #_of_bins for classwise ece to uncover as much as possible calibration error.
gamma_skce_unbiased_linear = 1.0
gamma_skce_unbiased_quadratic = 1.0

font_path = '/home/CAMPUS/d23125656/fonts/TIMES.TTF' # font for plots

if __name__ == '__main__':
    for run_number in run_numbers:
        for augmentation in augmentations:
            for dataset in datasets:
                for pretraining_type, pretrained_flag in pretrained_flags.items():
                    for model_type, model_list in models.items():
                        date_string = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                        main_folder_path = mkdir_timestamp_with_suffix(f'{model_type}_{pretraining_type}_{dataset}_{augmentation}_run{run_number}_{n_epochs}epochs')
                        error_file_name = f'{augmentation}_{dataset}_{model_type}_error_log_{date_string}.txt'
                        error_file_full_path = os.path.join(main_folder_path, error_file_name)
                        with open(error_file_full_path, 'w') as f:
                        
                            if model_type == 'ViTs':
                                img_size = (224, 224) # To resize the image to the expected input size of the selected ViTs
                            else:
                                img_size = (32, 32) if dataset.lower() =='cifar100' else (64, 64)
     
                            for model_name in model_list:
                                date_string = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") # timestampt for naming log files                             
                                folder_path = mkdir_timestamp_with_suffix(f'{model_name}_{augmentation}_{dataset}', main_folder_path)

                                for n_classes_ratio in n_classes_ratios:
                                    if dataset.lower() == 'cifar100':
                                        n_classes = int(n_classes_ratio * 100)
                                    elif dataset.lower() == 'tinyimagenet':
                                        n_classes = int(n_classes_ratio * 200)
                                    
                                    subfolder_path = mkdir_timestamp_with_suffix(f'{n_classes}cl', folder_path)

                                    seed_value = 10 * run_number
                                    set_seed(seed_value)

                                    try:
                                        date_string = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")                                        
                                        log_file_full_path = os.path.join(subfolder_path, f'SETTINGS_LOGS_{model_name}_{dataset}_{date_string}.txt')
                                        settings_logger(seed_value=seed_value,batch_size=batch_size,num_workers=num_workers,lr=learning_rate,log_file_full_path=log_file_full_path)

                                        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

                                        # ====== Train and test the model WITHOUT augmentation =============
                                        textfile_name = f'{augmentation}Less_{model_name}_{dataset}_{n_classes}cl_log.txt'
                                        textfile_full_path = os.path.join(subfolder_path, textfile_name)
                                        stdoutOrigin = sys.stdout
                                        sys.stdout = open(textfile_full_path, 'w')

                                        csv_filename = f'{augmentation}Less_{dataset}_{n_classes}cl_{model_name}_{date_string}.csv'
                                        logger = MetricLogger(csv_filename=csv_filename, csv_file_path=subfolder_path)

                                        model = timm.create_model(model_name, pretrained=pretrained_flag, num_classes=n_classes).to(device)

                                        criterion = torch.nn.CrossEntropyLoss()
                                        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)#, momentum=0.9)

                                        if dataset.lower() == 'cifar100':
                                            scheduler = flat_then_cosine_scheduler(optimizer, n_epochs, flat_epochs)
                                        elif dataset.lower() == 'tinyimagenet':
                                            warmup_epochs = 20 if (augmentation.lower() in ['cutmix', 'trivialaugment'] and model_type.lower() == 'vits') else 10
                                            print(f'warmup_epochs: {warmup_epochs}')
                                            scheduler = warmup_flat_then_cosine_scheduler(optimizer, n_epochs, warmup_epochs=warmup_epochs, flat_epochs=flat_epochs, min_lr_ratio=1e-2)

                                        metadata_path = os.path.join(subfolder_path, f'TinyImageNet_{n_classes}cl_metadata.txt')
                                        train_loader, dev_loader, test_loader = load_dataset(dataset=dataset,n_classes=n_classes, img_size=img_size, batch_size=batch_size, seed_value=seed_value, metadata_path=metadata_path, data_dir=None, augmentation=None, num_workers=num_workers)

                                        for epoch in range(1, n_epochs+1):
                                            print(f'Current time: {datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}')
                                            start_time = time()                                        
                                            train.train(model, train_loader, criterion, optimizer, device, scheduler)
                                        
                                            if dev_loader:
                                                nll_dev, all_logits_dev, all_probs_dev, all_preds_dev, all_labels_dev = test.test(model, dev_loader, criterion, device)
                                                end_time = time()
                                                elapsed_time = end_time-start_time
                                                acc_dev = accuracy_score(all_labels_dev, all_preds_dev)
                                                dict_calibration_metrics_dev = compute_calibration_metrics(probabilities=np.asarray(all_probs_dev),labels=np.asarray(all_labels_dev),metrics_to_compute=['ECE'],n_bins=n_bins_ece)
                                                print(f'Epoch: {epoch}, Current Learning Rate (dynamic):{optimizer.param_groups[0]["lr"]:.6f}, Acc: {acc_dev}, ECE: {dict_calibration_metrics_dev["ECE"]}, NLL: {nll_dev}, Train and Dev time: {elapsed_time}')
                                            
                                            nll, all_logits, all_probs, all_preds, all_labels = test.test(model, test_loader, criterion, device)
                                            end_time = time()
                                            elapsed_time = end_time-start_time

                                            calibration_metrics_to_compute = ['ECE','ECE stable-binning','MCE','RMSCE','classwise-ECE','SCE','ACE','SKCE unbiased-linear','SKCE unbiased-quadratic','top_k_calibration_error','overconfidence_error']
                                            dict_calibration_metrics = compute_calibration_metrics(probabilities=np.asarray(all_probs),labels=np.asarray(all_labels),metrics_to_compute=calibration_metrics_to_compute,k=2,n_bins=n_bins_ece, n_bins_classwise_ece=n_bins_classwise_ece, gamma_skce_unbiased_linear=gamma_skce_unbiased_linear, gamma_skce_unbiased_quadratic=gamma_skce_unbiased_quadratic)
                                            dict_metrics = dict_calibration_metrics
                                            dict_metrics['Accuracy'] = accuracy_score(all_labels, all_preds)
                                            dict_metrics['NLL'] = nll
                                            dict_metrics['Brier score'] = compute_brier_score(probabilities=np.asarray(all_probs),labels=np.asarray(all_labels))
                                            dict_metrics['Time (Sec)'] = elapsed_time
                                            
                                            print(f'Epoch: {epoch}, Current Learning Rate (dynamic):{optimizer.param_groups[0]["lr"]:.6f}, Acc: {dict_metrics["Accuracy"]}, ECE: {dict_metrics["ECE"]}, classwise-ECE: {dict_metrics["classwise-ECE"]}, NLL: {nll}, Train and test time: {elapsed_time}')

                                            # plotting calibration diagrams on certain specified epochs
                                            if epoch in [1, 10, 25, 50, 100] or epoch % 200 == 0 or epoch == n_epochs:
                                                diagram_filename_suffix = f'_{epoch}'
                                                diagram_directory_path = os.path.join(subfolder_path,'DiagramsNoAugment')
                                                print(f'diagram_directory_path: {diagram_directory_path}')
                                                os.makedirs(diagram_directory_path, exist_ok=True)
                                                plot_calibration_diagrams(all_probs, all_labels, plot_parent_directoty_path=diagram_directory_path, plot_filename_suffix=diagram_filename_suffix, n_bins=n_bins_ece)

                                            logger.log_epoch(epoch, dict_metrics) # Log to DataFrame

                                        df_1 = pd.read_csv(os.path.join(subfolder_path, csv_filename))

                                        # ======= Train and test the model WITH augmentation =============
                                        textfile_name2 = f'{augmentation}_{model_name}_{dataset}_{n_classes}cl_log.txt'
                                        textfile2_full_path = os.path.join(subfolder_path, textfile_name2)
                                        stdoutOrigin = sys.stdout
                                        sys.stdout = open(textfile2_full_path, 'w')

                                        csv_filename = f'{augmentation}_{dataset}_{n_classes}cl_{model_name}_{date_string}.csv'
                                        logger = MetricLogger(csv_filename=csv_filename, csv_file_path=subfolder_path)

                                        if augmentation.lower()=='trivialaugment' or augmentation.lower()=='randaugment':
                                            train_loader, dev_loader, test_loader = load_dataset(dataset=dataset,n_classes=n_classes, img_size=img_size, batch_size=batch_size, seed_value=seed_value, metadata_path=metadata_path, data_dir=None, augmentation=None, num_workers=num_workers)
                                            
                                        model = timm.create_model(model_name, pretrained=pretrained_flag, num_classes=n_classes).to(device)

                                        criterion = torch.nn.CrossEntropyLoss()
                                        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

                                        if dataset.lower() == 'cifar100':
                                            scheduler = flat_then_cosine_scheduler(optimizer, n_epochs, flat_epochs)
                                        elif dataset.lower() == 'tinyimagenet':
                                            scheduler = warmup_flat_then_cosine_scheduler(optimizer, n_epochs, warmup_epochs=warmup_epochs, flat_epochs=flat_epochs, min_lr_ratio=1e-2)

                                        # reproducible generators
                                        np_rng = np.random.RandomState(seed_value)
                                        torch_rng = torch.Generator()
                                        torch_rng.manual_seed(seed_value)
                                        
                                        for epoch in range(1, n_epochs+1):
                                            print(f'Current time: {datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}')
                                            start_time = time()

                                            if augmentation.lower()=='cutmix':
                                                train.train_cutmix(model, train_loader, criterion, optimizer, device, alpha=1.0, scheduler=scheduler, np_rng=np_rng, torch_rng=torch_rng)
                                            elif augmentation.lower()=='mixup':
                                                train.train_mixup(model, train_loader, criterion, optimizer, device, alpha=1.0, scheduler=scheduler, np_rng=np_rng, torch_rng=torch_rng)
                                            else:
                                                train.train(model, train_loader, criterion, optimizer, device, scheduler)
                                            
                                            if dev_loader:
                                                nll_dev, all_logits_dev, all_probs_dev, all_preds_dev, all_labels_dev = test.test(model, dev_loader, criterion, device)
                                                end_time = time()
                                                elapsed_time = end_time-start_time
                                                acc_dev = accuracy_score(all_labels_dev, all_preds_dev)
                                                dict_calibration_metrics_dev = compute_calibration_metrics(probabilities=np.asarray(all_probs_dev),labels=np.asarray(all_labels_dev),metrics_to_compute=['ECE'],n_bins=n_bins_ece)
                                                print(f'Epoch: {epoch}, Current Learning Rate (dynamic):{optimizer.param_groups[0]["lr"]:.6f}, Acc: {acc_dev}, ECE: {dict_calibration_metrics_dev["ECE"]}, NLL: {nll_dev}, Train and Dev time: {elapsed_time}')

                                            nll, all_logits, all_probs, all_preds, all_labels = test.test(model, test_loader, criterion, device)
                                            end_time = time()
                                            elapsed_time =  end_time-start_time

                                            calibration_metrics_to_compute = ['ECE','ECE stable-binning','MCE','RMSCE','classwise-ECE','SCE','ACE','SKCE unbiased-linear', 'SKCE unbiased-quadratic','top_k_calibration_error','overconfidence_error']
                                            dict_calibration_metrics = compute_calibration_metrics(probabilities=np.asarray(all_probs),labels=np.asarray(all_labels),metrics_to_compute=calibration_metrics_to_compute,k=2,n_bins=n_bins_ece, n_bins_classwise_ece=n_bins_classwise_ece,  gamma_skce_unbiased_linear=gamma_skce_unbiased_linear, gamma_skce_unbiased_quadratic=gamma_skce_unbiased_quadratic)
                                            dict_metrics = dict_calibration_metrics
                                            dict_metrics['Accuracy'] = accuracy_score(all_labels, all_preds)
                                            dict_metrics['NLL'] = nll
                                            dict_metrics['Brier score'] = compute_brier_score(probabilities=np.asarray(all_probs),labels=np.asarray(all_labels))
                                            dict_metrics['Time (Sec)'] = elapsed_time

                                            print(f'Epoch: {epoch}, Current Learning Rate (dynamic):{optimizer.param_groups[0]["lr"]:.6f}, Acc: {dict_metrics["Accuracy"]}, ECE: {dict_metrics["ECE"]}, classwise-ECE: {dict_metrics["classwise-ECE"]}, NLL: {nll}, Train and test time: {elapsed_time}')

                                            if epoch in [1, 10, 25, 50, 100] or epoch % 200 == 0 or epoch == n_epochs:
                                                diagram_filename_suffix = f'_{epoch}'
                                                diagram_directory_path = os.path.join(subfolder_path,'DiagramsWithAugment')
                                                os.makedirs(diagram_directory_path,exist_ok=True)
                                                plot_calibration_diagrams(all_probs, all_labels, plot_parent_directoty_path=diagram_directory_path, plot_filename_suffix=diagram_filename_suffix, n_bins=n_bins_ece)

                                            logger.log_epoch(epoch, dict_metrics)

                                        df_2 = pd.read_csv(os.path.join(subfolder_path, csv_filename))

                                        plot_name_suffix = f'_{model_name}_{dataset}_{n_classes}cl_{augmentation}_{date_string}.png'
                                        metric_column_names_list = ['Accuracy', 'ECE', 'ECE stable-binning', 'MCE', 'RMSCE', 
                                        'classwise-ECE', 'SCE', 'ACE', 'SKCE unbiased-linear', 'SKCE unbiased-quadratic', 'top_k_calibration_error', 
                                        'overconfidence_error', 'Brier score', 'NLL', 'Time (Sec)']
                                        for metric_column in metric_column_names_list:
                                            try:
                                                plot_file_name = f'plot_{metric_column}{plot_name_suffix}'
                                                plot_metric_vs_epoch(
                                                    df_1,
                                                    df_2,
                                                    metric_column_name = metric_column,
                                                    plot_file_name = plot_file_name,
                                                    label_df_1=f'{dataset} Without Augmentation',
                                                    label_df_2=f'{dataset} With {augmentation} Augmentation',
                                                    plot_file_path= subfolder_path,
                                                    figure_title= f'{model_name} on {dataset} with {str(n_classes)} classes',
                                                    font_path=font_path,
                                                    font_size=10,
                                                    dpi=600,
                                                    file_format='png',
                                                    marker_size=1
                                                )
                                            except:
                                                continue
                                        
                                    except Exception as e:
                                        # Write the error message to the log file
                                        f.write(f'Error in training {model_name} on {dataset}: {str(e)}')
                                        f.write(traceback.format_exc())
                                        f.write('----------------------------------------------------------------------\n')