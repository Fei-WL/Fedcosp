import os

import numpy as np
import torch
import matplotlib.pyplot as plt
import pandas as pd
import math

plt.switch_backend('agg')

from scipy.signal import butter, sosfiltfilt

def lowpass_filter_batch(batch_x, fs, cutoff_ratio=0.25, order=4):
    """
    batch_x: torch.Tensor, shape (B, L, C)
    cutoff_ratio: cutoff / Nyquist, e.g. 0.4, 0.25, 0.1
    """
    x = batch_x.detach().cpu().numpy()

    cutoff_ratio = float(cutoff_ratio)
    sos = butter(order, cutoff_ratio, btype="lowpass", output="sos")
    y = sosfiltfilt(sos, x, axis=1)
    y = np.ascontiguousarray(y)

    return batch_x.new_tensor(y)


def adjust_learning_rate(optimizer, epoch, args):
    # lr = args.learning_rate * (0.2 ** (epoch // 2))
    if args.lradj == 'type1':
        lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch - 1) // 1))}
    elif args.lradj == 'type2':
        lr_adjust = {
            2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6,
            10: 5e-7, 15: 1e-7, 20: 5e-8
        }
    elif args.lradj == "cosine":
        lr_adjust = {epoch: args.learning_rate /2 * (1 + math.cos(epoch / args.train_epochs * math.pi))}
    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        print('Updating learning rate to {}'.format(lr))


class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf if np.__version__ >= '1.17.0' else np.Inf
        self.delta = delta

    def __call__(self, val_loss, model, path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), path + '/' + 'checkpoint.pth')
        self.val_loss_min = val_loss


class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


class StandardScaler():
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return (data * self.std) + self.mean


def visual(true, preds=None, name='./pic/test.pdf'):
    """
    Results visualization
    """
    plt.figure()
    plt.plot(true, label='GroundTruth', linewidth=2)
    if preds is not None:
        plt.plot(preds, label='Prediction', linewidth=2)
    plt.legend()
    plt.savefig(name, bbox_inches='tight')


def adjustment(gt, pred):
    anomaly_state = False
    for i in range(len(gt)):
        if gt[i] == 1 and pred[i] == 1 and not anomaly_state:
            anomaly_state = True
            for j in range(i, 0, -1):
                if gt[j] == 0:
                    break
                else:
                    if pred[j] == 0:
                        pred[j] = 1
            for j in range(i, len(gt)):
                if gt[j] == 0:
                    break
                else:
                    if pred[j] == 0:
                        pred[j] = 1
        elif gt[i] == 0:
            anomaly_state = False
        if anomaly_state:
            pred[i] = 1
    return gt, pred


def cal_accuracy(y_pred, y_true):
    return np.mean(y_pred == y_true)

def add_awgn_by_snr(x, padding_mask=None, snr_db=0):
    """
    Add Gaussian noise by target SNR.

    x: [B, L, C]
    padding_mask: [B, L], 1 for valid timestep, 0 for padding
    snr_db: e.g. 6, 0, -6
    """
    if snr_db is None:
        return x

    if padding_mask is None:
        valid = torch.ones(x.size(0), x.size(1), 1, device=x.device, dtype=x.dtype)
    else:
        valid = padding_mask.unsqueeze(-1).to(device=x.device, dtype=x.dtype)

    valid_count = valid.sum(dim=(1, 2), keepdim=True).clamp(min=1.0) * x.size(-1)
    signal_power = ((x * valid) ** 2).sum(dim=(1, 2), keepdim=True) / valid_count

    snr_linear = 10 ** (snr_db / 10.0)
    noise_power = signal_power / snr_linear
    noise_std = torch.sqrt(noise_power + 1e-12)

    noise = torch.randn_like(x) * noise_std
    noisy_x = x + noise * valid

    return noisy_x

def add_scaled_gaussian_noise(x, padding_mask=None, noise_ratio=0.1):
    """
    Gaussian noise scaled by batch/channel std.

    noise_ratio=0.1 means noise std is 10% of signal std.
    """
    if noise_ratio is None or noise_ratio <= 0:
        return x

    if padding_mask is None:
        valid = torch.ones(x.size(0), x.size(1), 1, device=x.device, dtype=x.dtype)
    else:
        valid = padding_mask.unsqueeze(-1).to(device=x.device, dtype=x.dtype)

    count = valid.sum(dim=(0, 1), keepdim=True).clamp(min=1.0)
    mean = (x * valid).sum(dim=(0, 1), keepdim=True) / count
    var = (((x - mean) * valid) ** 2).sum(dim=(0, 1), keepdim=True) / count
    std = torch.sqrt(var + 1e-12)

    noise = torch.randn_like(x) * std * noise_ratio
    return x + noise * valid