import sys
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from pathlib import Path
from time import time
from datetime import datetime
import numpy as np
import mne
from scipy import signal
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support


PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / 'eegDataset'
OUTPUT_DIR = PROJECT_ROOT / 'output'
MODEL_DIR = OUTPUT_DIR / 'models'
LOG_DIR = OUTPUT_DIR / 'logs'
PLOT_DIR = OUTPUT_DIR / 'plots'

NUM_SUBJECTS = 109
RUNS_PER_SUBJECT = 6
MAX_SEGMENTS = 8
LOWCUT_FREQ = 1.0
HIGHCUT_FREQ = 40.0

DROPOUT_SPATIAL = 0.2
DROPOUT_FC = 0.4
CNN_CHANNELS = [32, 64] 
LSTM_HIDDEN = 512
LSTM_LAYERS = 2

BATCH_SIZE = 64
LEARNING_RATE = 0.001
WEIGHT_DECAY = 5e-5
MAX_EPOCHS = 75
TRAIN_SPLIT = 0.8

EARLY_STOP_PATIENCE = 10
EARLY_STOP_MIN_DELTA = 0.001
LR_SCHEDULER_FACTOR = 0.5
LR_SCHEDULER_PATIENCE = 3

DATA_CACHE = 'data.pkl'
MODEL_FILE = 'model.pth'
HISTORY_FILE = 'history.pkl'
PREDICTIONS_FILE = 'preds.pkl'
REPORT_FILE = 'report.txt'


class Logger:
    def __init__(self, log_dir=LOG_DIR):
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.log_file = Path(log_dir) / f'{timestamp}.log'
        
    def log(self, msg):
        print(msg)
        with open(self.log_file, 'a') as f:
            f.write(msg + '\n')


class EEGDataLoader:
    def __init__(self, base_path, runs_per_subject):
        self.base_path = Path(base_path)
        self.runs_per_subject = runs_per_subject
    
    def load_subject(self, subject_id):
        subject_dir = self.base_path / f'S{subject_id:03d}'
        raw_list = []
        target_sfreq = None
        
        for run in range(1, self.runs_per_subject + 1):
            filepath = subject_dir / f'S{subject_id:03d}R{run:02d}.edf'
            if not filepath.exists():
                continue
                
            raw = mne.io.read_raw_edf(str(filepath), preload=True, verbose=False)
            
            if target_sfreq is None:
                target_sfreq = raw.info['sfreq']
            elif raw.info['sfreq'] != target_sfreq:
                raw.resample(target_sfreq, verbose=False)
            
            raw_list.append(raw)
        
        if raw_list:
            return mne.concatenate_raws(raw_list, verbose=False)
        return None

class EEGPreprocessor:
    def __init__(self, lowcut, highcut):
        self.lowcut = lowcut
        self.highcut = highcut
    
    def filter_signal(self, raw):
        raw.filter(l_freq=self.lowcut, h_freq=self.highcut, verbose=False)
        return raw
    
    def extract_eeg_channels(self, raw):
        eeg_channels = [ch for ch in raw.ch_names 
                       if 'EEG' in ch or ch.startswith(('Fp', 'F', 'C', 'P', 'O', 'T'))]
        if eeg_channels:
            raw.pick_channels(eeg_channels, verbose=False)
        return raw
    
    def set_reference(self, raw):
        raw.set_eeg_reference('average', projection=True, verbose=False)
        raw.apply_proj(verbose=False)
        return raw
    
    def preprocess(self, raw):
        raw = self.extract_eeg_channels(raw)
        raw = self.filter_signal(raw)
        raw = self.set_reference(raw)
        return raw

class FeatureExtractor:
    def __init__(self, segment_length=4.0, overlap=2.0, 
                 window_size=256, window_overlap=128):
        self.segment_length = segment_length
        self.overlap = overlap
        self.window_size = window_size
        self.window_overlap = window_overlap
    
    def segment_data(self, raw, max_segments):
        data = raw.get_data()
        sfreq = raw.info['sfreq']
        
        segment_samples = int(self.segment_length * sfreq)
        overlap_samples = int(self.overlap * sfreq)
        step = segment_samples - overlap_samples
        
        segments = []
        for start in range(0, data.shape[1] - segment_samples + 1, step):
            segments.append(data[:, start:start + segment_samples])
            if len(segments) >= max_segments:
                break
        
        return np.array(segments)
    
    def compute_spectrograms(self, segments, sfreq):
        spectrograms = []
        
        for segment in segments:
            segment_spectrograms = []
            for channel_data in segment:
                f, t, Sxx = signal.spectrogram(
                    channel_data,
                    fs=sfreq,
                    nperseg=self.window_size,
                    noverlap=self.window_overlap
                )
                segment_spectrograms.append(Sxx)
            spectrograms.append(np.array(segment_spectrograms))
        
        return np.array(spectrograms)
    
    def normalize(self, spectrograms):
        mean = spectrograms.mean()
        std = spectrograms.std()
        return (spectrograms - mean) / (std + 1e-8)
    
    def extract_features(self, raw, max_segments):
        segments = self.segment_data(raw, max_segments)
        sfreq = raw.info['sfreq']
        spectrograms = self.compute_spectrograms(segments, sfreq)
        return self.normalize(spectrograms)

def process_dataset(num_subjects, base_path, runs_per_subject, max_segments):
    loader = EEGDataLoader(base_path, runs_per_subject)
    preprocessor = EEGPreprocessor(LOWCUT_FREQ, HIGHCUT_FREQ)
    extractor = FeatureExtractor()
    
    X_list = []
    y_list = []
    
    for subject_id in tqdm(range(1, num_subjects + 1), desc='Processing subjects'):
        raw = loader.load_subject(subject_id)
        if raw is None:
            continue
        
        raw = preprocessor.preprocess(raw)
        features = extractor.extract_features(raw, max_segments)
        
        X_list.extend(features)
        y_list.extend([subject_id - 1] * len(features))
    
    return {
        'X': np.array(X_list),
        'y': np.array(y_list),
        'num_subjects': num_subjects
    }


class EEGNet(nn.Module):
    def __init__(self, num_channels, num_freq_bins, num_time_steps, 
                 num_classes=NUM_SUBJECTS, dropout_rate=DROPOUT_FC):
        super(EEGNet, self).__init__()
        
        self.conv1 = nn.Conv2d(num_channels, 32, kernel_size=(3, 3), padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=(2, 2))
        self.dropout1 = nn.Dropout2d(DROPOUT_SPATIAL)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=(2, 2))
        self.dropout2 = nn.Dropout2d(DROPOUT_SPATIAL)
        
        conv_out_freq = num_freq_bins // 4
        conv_out_time = num_time_steps // 4
        
        self.lstm = nn.LSTM(
            input_size=64 * conv_out_freq,
            hidden_size=LSTM_HIDDEN,
            num_layers=LSTM_LAYERS,
            batch_first=True,
            dropout=DROPOUT_FC if LSTM_LAYERS > 1 else 0
        )
        
        self.dropout3 = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(LSTM_HIDDEN, num_classes)
    
    def forward(self, x):
        x = self.pool1(torch.relu(self.bn1(self.conv1(x))))
        x = self.dropout1(x)
        
        x = self.pool2(torch.relu(self.bn2(self.conv2(x))))
        x = self.dropout2(x)
        
        batch_size, channels, freq, time = x.size()
        x = x.permute(0, 3, 1, 2).contiguous()
        x = x.view(batch_size, time, channels * freq)
        
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        
        x = self.dropout3(x)
        x = self.fc(x)
        
        return x
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

class EarlyStopping:
    def __init__(self, patience=EARLY_STOP_PATIENCE, min_delta=EARLY_STOP_MIN_DELTA, mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.best_epoch = 0
    
    def __call__(self, score, epoch):
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            return False
        
        if self.mode == 'min':
            improved = score < (self.best_score - self.min_delta)
        else:
            improved = score > (self.best_score + self.min_delta)
        
        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
        else:
            self.counter += 1
        
        return self.counter >= self.patience


class EEGDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def create_dataloaders(X, y, batch_size=BATCH_SIZE, train_split=TRAIN_SPLIT):
    dataset = EEGDataset(X, y)
    
    train_size = int(train_split * len(dataset))
    val_size = len(dataset) - train_size
    
    train_dataset, val_dataset = random_split(
        dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                             shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                           shuffle=False, num_workers=0)
    
    return train_loader, val_loader

class Trainer:
    def __init__(self, model, device='cpu', lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY):
        self.model = model.to(device)
        self.device = device
        
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=LR_SCHEDULER_FACTOR,
            patience=LR_SCHEDULER_PATIENCE
        )
        
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rate': []
        }
    
    def train_epoch(self, dataloader):
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(dataloader, desc='  Train', leave=False, ncols=70, 
                   bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}')
        
        for inputs, labels in pbar:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            pbar.set_postfix({'loss': f'{loss.item():.3f}'})
        
        avg_loss = total_loss / len(dataloader)
        accuracy = 100 * correct / total
        
        return avg_loss, accuracy
    
    def validate(self, dataloader):
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            pbar = tqdm(dataloader, desc='  Val', leave=False, ncols=70,
                       bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}')
            
            for inputs, labels in pbar:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        avg_loss = total_loss / len(dataloader)
        accuracy = 100 * correct / total
        
        return avg_loss, accuracy
    
    def fit(self, train_loader, val_loader, epochs=MAX_EPOCHS, early_stopping=None, 
            save_path=MODEL_DIR / MODEL_FILE):
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss, val_acc = self.validate(val_loader)
            
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rate'].append(current_lr)
            
            status = "*" if val_loss < best_val_loss else " "
            print(f"  [{epoch+1:2d}/{epochs}] "
                  f"train {train_loss:.3f}({train_acc:5.1f}%) | "
                  f"val {val_loss:.3f}({val_acc:5.1f}%) {status}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.model.state_dict(), save_path)
            
            if early_stopping is not None:
                if early_stopping(val_loss, epoch):
                    print(f"\n  Early stop at epoch {early_stopping.best_epoch + 1}")
                    break
        
        return self.history
    
    def evaluate(self, dataloader):
        self.model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in dataloader:
                inputs = inputs.to(self.device)
                outputs = self.model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.numpy())
        
        return all_preds, all_labels

sns.set_palette("husl")
plt.style.use('seaborn-v0_8-darkgrid')

def plot_training_history(history, save_path=PLOT_DIR / 'training.png'):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Training Performance Analysis', fontsize=16, fontweight='bold', y=0.995)
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    axes[0, 0].plot(epochs, history['train_loss'], 'o-', label='Training', 
                    linewidth=2, markersize=4, alpha=0.8)
    axes[0, 0].plot(epochs, history['val_loss'], 's-', label='Validation', 
                    linewidth=2, markersize=4, alpha=0.8)
    axes[0, 0].set_xlabel('Epoch', fontsize=11)
    axes[0, 0].set_ylabel('Loss', fontsize=11)
    axes[0, 0].set_title('Model Loss', fontsize=12, fontweight='bold')
    axes[0, 0].legend(frameon=True, shadow=True)
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(epochs, history['train_acc'], 'o-', label='Training', 
                    linewidth=2, markersize=4, alpha=0.8)
    axes[0, 1].plot(epochs, history['val_acc'], 's-', label='Validation', 
                    linewidth=2, markersize=4, alpha=0.8)
    axes[0, 1].set_xlabel('Epoch', fontsize=11)
    axes[0, 1].set_ylabel('Accuracy (%)', fontsize=11)
    axes[0, 1].set_title('Model Accuracy', fontsize=12, fontweight='bold')
    axes[0, 1].legend(frameon=True, shadow=True)
    axes[0, 1].grid(True, alpha=0.3)
    
    loss_diff = np.array(history['val_loss']) - np.array(history['train_loss'])
    axes[1, 0].plot(epochs, loss_diff, 'o-', linewidth=2, markersize=4, 
                    color='coral', alpha=0.8)
    axes[1, 0].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    axes[1, 0].fill_between(epochs, 0, loss_diff, where=(loss_diff > 0), 
                            alpha=0.3, color='red', label='Overfitting region')
    axes[1, 0].set_xlabel('Epoch', fontsize=11)
    axes[1, 0].set_ylabel('Val Loss - Train Loss', fontsize=11)
    axes[1, 0].set_title('Overfitting Monitor', fontsize=12, fontweight='bold')
    axes[1, 0].legend(frameon=True, shadow=True)
    axes[1, 0].grid(True, alpha=0.3)
    
    if 'learning_rate' in history:
        axes[1, 1].plot(epochs, history['learning_rate'], 'o-', linewidth=2, 
                       markersize=4, color='purple', alpha=0.8)
        axes[1, 1].set_xlabel('Epoch', fontsize=11)
        axes[1, 1].set_ylabel('Learning Rate', fontsize=11)
        axes[1, 1].set_title('Learning Rate Schedule', fontsize=12, fontweight='bold')
        axes[1, 1].set_yscale('log')
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

def plot_performance_metrics(y_true, y_pred, save_path=PLOT_DIR / 'performance.png'):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    
    valid_subjects = support > 0
    subjects = np.where(valid_subjects)[0]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Model Performance Metrics', fontsize=16, fontweight='bold', y=0.995)
    
    axes[0, 0].hist(f1[valid_subjects], bins=20, edgecolor='black', alpha=0.7, color='skyblue')
    axes[0, 0].axvline(f1[valid_subjects].mean(), color='red', linestyle='--', 
                       linewidth=2, label=f'Mean: {f1[valid_subjects].mean():.3f}')
    axes[0, 0].set_xlabel('F1-Score', fontsize=11)
    axes[0, 0].set_ylabel('Frequency', fontsize=11)
    axes[0, 0].set_title('F1-Score Distribution Across Subjects', fontsize=12, fontweight='bold')
    axes[0, 0].legend(frameon=True, shadow=True)
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    
    axes[0, 1].scatter(recall[valid_subjects], precision[valid_subjects], 
                      s=support[valid_subjects]*10, alpha=0.6, c=f1[valid_subjects],
                      cmap='viridis', edgecolors='black', linewidth=0.5)
    axes[0, 1].plot([0, 1], [0, 1], 'k--', alpha=0.3)
    axes[0, 1].set_xlabel('Recall', fontsize=11)
    axes[0, 1].set_ylabel('Precision', fontsize=11)
    axes[0, 1].set_title('Precision vs Recall', fontsize=12, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_xlim([0, 1.05])
    axes[0, 1].set_ylim([0, 1.05])
    
    top_indices = np.argsort(f1[valid_subjects])[-10:]
    top_subjects = subjects[top_indices]
    top_f1 = f1[top_subjects]
    
    axes[1, 0].barh(range(10), top_f1, color='lightgreen', edgecolor='black', alpha=0.7)
    axes[1, 0].set_yticks(range(10))
    axes[1, 0].set_yticklabels([f'S{s+1:03d}' for s in top_subjects])
    axes[1, 0].set_xlabel('F1-Score', fontsize=11)
    axes[1, 0].set_title('Top 10 Subjects', fontsize=12, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3, axis='x')
    axes[1, 0].set_xlim([0, 1.05])
    
    bottom_indices = np.argsort(f1[valid_subjects])[:10]
    bottom_subjects = subjects[bottom_indices]
    bottom_f1 = f1[bottom_subjects]
    
    axes[1, 1].barh(range(10), bottom_f1, color='lightcoral', edgecolor='black', alpha=0.7)
    axes[1, 1].set_yticks(range(10))
    axes[1, 1].set_yticklabels([f'S{s+1:03d}' for s in bottom_subjects])
    axes[1, 1].set_xlabel('F1-Score', fontsize=11)
    axes[1, 1].set_title('Bottom 10 Subjects', fontsize=12, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3, axis='x')
    axes[1, 1].set_xlim([0, 1.05])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

def generate_report(y_true, y_pred, history, save_path=OUTPUT_DIR / REPORT_FILE):
    accuracy = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average='macro')
    f1_weighted = f1_score(y_true, y_pred, average='weighted')
    
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    
    valid_subjects = support > 0
    num_errors = np.sum(y_true != y_pred)
    
    best_epoch = np.argmin(history['val_loss']) + 1
    best_val_loss = min(history['val_loss'])
    best_val_acc = max(history['val_acc'])
    
    final_train_loss = history['train_loss'][-1]
    final_val_loss = history['val_loss'][-1]
    loss_gap = final_val_loss - final_train_loss
    overfitting_status = "GOOD" if loss_gap < 0.5 else "MODERATE" if loss_gap < 1.0 else "HIGH"
    
    report = f"""Results Summary

Dataset: PhysioNet EEG Motor Movement/Imagery ({NUM_SUBJECTS} subjects)
Validation: {len(y_true)} samples from {np.sum(valid_subjects)} subjects

Architecture
  CNN-LSTM hybrid | 2 conv + {LSTM_LAYERS} LSTM layers
  Dropout: {DROPOUT_SPATIAL} (spatial) + {DROPOUT_FC} (FC)
  Regularization: L2 ({WEIGHT_DECAY})
  Features: Time-frequency spectrograms

Training
  Epochs: {best_epoch}/{len(history['train_loss'])} (best)
  Val loss: {best_val_loss:.4f} | Val acc: {best_val_acc:.2f}%
  Early stop: {'Yes' if len(history['train_loss']) < MAX_EPOCHS else 'No'}

Overfitting Check
  Train loss: {final_train_loss:.4f} | Val loss: {final_val_loss:.4f}
  Gap: {loss_gap:.4f} [{overfitting_status}]

Performance
  Accuracy: {accuracy*100:.2f}%
  F1-Score: {f1_macro:.3f} (macro) | {f1_weighted:.3f} (weighted)
  Errors: {num_errors}/{len(y_true)} ({(num_errors/len(y_true))*100:.1f}%)

Per-Subject Stats
  F1 mean: {f1[valid_subjects].mean():.3f} | std: {f1[valid_subjects].std():.3f}
  Range: [{f1[valid_subjects].min():.3f}, {f1[valid_subjects].max():.3f}]
  Perfect: {np.sum(f1[valid_subjects] == 1.0)}/{np.sum(valid_subjects)}

Notes
  - {'Model generalizes well' if loss_gap < 0.5 else 'Consider more regularization' if loss_gap < 1.0 else 'Overfitting detected'}
  - {'Consistent across subjects' if f1[valid_subjects].std() < 0.2 else 'Variable subject performance'}
  - Test cross-session robustness recommended
"""
    
    with open(save_path, 'w') as f:
        f.write(report)
    
    return report

def main():
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)
    Path(PLOT_DIR).mkdir(parents=True, exist_ok=True)
    
    log = Logger()
    log.log("\n" + "─" * 60)
    log.log("EEG Person Identification Pipeline")
    log.log("─" * 60)
    
    log.log("\n[1/4] Data Loading")
    cache_path = OUTPUT_DIR / DATA_CACHE
    
    if cache_path.exists():
        log.log("  Loading cached data...")
        with open(cache_path, 'rb') as f:
            data = pickle.load(f)
    else:
        log.log(f"  Processing {NUM_SUBJECTS} subjects...")
        data = process_dataset(
            num_subjects=NUM_SUBJECTS,
            base_path=str(DATA_DIR),
            runs_per_subject=RUNS_PER_SUBJECT,
            max_segments=MAX_SEGMENTS
        )
        with open(cache_path, 'wb') as f:
            pickle.dump(data, f)
    
    X, y = data['X'], data['y']
    log.log(f"  Shape: {X.shape} | Subjects: {len(set(y))}")
    
    log.log("\n[2/4] Model Setup")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    train_loader, val_loader = create_dataloaders(X, y, batch_size=BATCH_SIZE, train_split=TRAIN_SPLIT)
    
    model = EEGNet(
        num_channels=X.shape[1],
        num_freq_bins=X.shape[2],
        num_time_steps=X.shape[3],
        num_classes=NUM_SUBJECTS,
        dropout_rate=DROPOUT_FC
    )
    
    trainer = Trainer(model, device=device, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    early_stopping = EarlyStopping(patience=EARLY_STOP_PATIENCE, min_delta=EARLY_STOP_MIN_DELTA, mode='min')
    
    log.log(f"  Device: {device} | Params: {model.count_parameters():,}")
    log.log(f"  Train: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)}")
    
    log.log("\n[3/4] Training")
    start = time()
    history = trainer.fit(
        train_loader,
        val_loader,
        epochs=MAX_EPOCHS,
        early_stopping=early_stopping,
        save_path=MODEL_DIR / MODEL_FILE
    )
    log.log(f"\n  Done in {time()-start:.1f}s")
    
    with open(OUTPUT_DIR / HISTORY_FILE, 'wb') as f:
        pickle.dump(history, f)
    
    log.log("\n[4/4] Evaluation and Reporting")
    
    best_model_path = MODEL_DIR / MODEL_FILE
    if best_model_path.exists():
        model.load_state_dict(torch.load(best_model_path))
        model = model.to(device)
    else:
        log.log("Warning: Best model weights not found. Using final trained model.")
        
    y_pred, y_true = trainer.evaluate(val_loader)
    
    with open(OUTPUT_DIR / PREDICTIONS_FILE, 'wb') as f:
        pickle.dump({'y_true': y_true, 'y_pred': y_pred}, f)
    
    log.log("  Generating plots and report...")
    plot_training_history(history, save_path=PLOT_DIR / 'training.png')
    plot_performance_metrics(y_true, y_pred, save_path=PLOT_DIR / 'performance.png')
    report = generate_report(y_true, y_pred, history, save_path=OUTPUT_DIR / REPORT_FILE)
    
    log.log("\n" + "─" * 60)
    log.log(report)
    log.log("─" * 60)
    log.log(f"\nLog: {log.log_file}\n")

if __name__ == '__main__':
    if 'mne' not in sys.modules or 'numpy' not in sys.modules:
        try:
            import mne
            import numpy as np
        except ImportError:
            print("Error: Required libraries (mne, numpy) are not installed.")
            sys.exit(1)
            
    main()