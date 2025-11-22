import sys
import pickle
import torch
from pathlib import Path
from time import time

sys.path.insert(0, 'src')

from config import *
from utils import Logger
from data_processing import process_dataset
from models import EEGNet, EarlyStopping
from training import Trainer, create_dataloaders
from visualization import plot_training_history, plot_performance_metrics, generate_report


class EEGPipeline:
    """
    Encapsulates the entire EEG Person Identification pipeline, 
    from data loading and processing to model training and evaluation.
    """
    def __init__(self):
        """Initializes the logger and sets up output directories."""
        self.log = Logger()
        Path('output/models').mkdir(parents=True, exist_ok=True)
        Path('output/plots').mkdir(parents=True, exist_ok=True)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.X, self.y = None, None
        self.train_loader, self.val_loader = None, None
        self.model = None
        self.trainer = None
        self.history = None
        self.y_true, self.y_pred = None, None
        
        self.log.log("\n" + "─" * 60)
        self.log.log("EEG Person Identification Pipeline (Class-based Refactor)")
        self.log.log("─" * 60)

    def _load_or_process_data(self):
        """[1/4] Handles loading cached data or processing the raw dataset."""
        self.log.log("\n[1/4] Data Loading")
        cache_path = OUTPUT_DIR / DATA_CACHE
        
        if cache_path.exists():
            self.log.log("  Loading cached data...")
            with open(cache_path, 'rb') as f:
                data = pickle.load(f)
        else:
            self.log.log(f"  Processing {NUM_SUBJECTS} subjects...")
            data = process_dataset(
                num_subjects=NUM_SUBJECTS,
                base_path=str(DATA_DIR),
                runs_per_subject=RUNS_PER_SUBJECT,
                max_segments=MAX_SEGMENTS
            )
            with open(cache_path, 'wb') as f:
                pickle.dump(data, f)
        
        self.X, self.y = data['X'], data['y']
        self.log.log(f"  Shape: {self.X.shape} | Subjects: {len(set(self.y))}")

    def _setup_model_and_loaders(self):
        """[2/4] Sets up the data loaders, initializes the EEGNet model, and trainer."""
        if self.X is None or self.y is None:
            raise RuntimeError("Data must be loaded before model setup.")
            
        self.log.log("\n[2/4] Model Setup")
        
        self.train_loader, self.val_loader = create_dataloaders(
            self.X, self.y, batch_size=BATCH_SIZE, train_split=TRAIN_SPLIT
        )
        
        self.model = EEGNet(
            num_channels=self.X.shape[1],
            num_freq_bins=self.X.shape[2],
            num_time_steps=self.X.shape[3],
            num_classes=NUM_SUBJECTS,
            dropout_rate=DROPOUT_FC
        )
        
        self.trainer = Trainer(
            self.model, device=self.device, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
        )
        
        self.log.log(f"  Device: {self.device} | Params: {self.model.count_parameters():,}")
        self.log.log(f"  Train: {len(self.train_loader.dataset)} | Val: {len(self.val_loader.dataset)}")
        
    def _train_model(self):
        """[3/4] Trains the model and saves the history."""
        self.log.log("\n[3/4] Training")
        start = time()
        
        early_stopping = EarlyStopping(
            patience=EARLY_STOP_PATIENCE, min_delta=EARLY_STOP_MIN_DELTA, mode='min'
        )
        
        self.history = self.trainer.fit(
            self.train_loader,
            self.val_loader,
            epochs=MAX_EPOCHS,
            early_stopping=early_stopping,
            save_path=str(MODEL_DIR / MODEL_FILE)
        )
        
        self.log.log(f"\n  Done in {time()-start:.1f}s")
        
        with open(OUTPUT_DIR / HISTORY_FILE, 'wb') as f:
            pickle.dump(self.history, f)
            
    def _evaluate_model(self):
        """[4/4] Loads the best model, evaluates it on the validation set, and saves predictions."""
        if self.model is None or self.trainer is None:
            raise RuntimeError("Model must be trained before evaluation.")
            
        self.log.log("\n[4/4] Evaluation")
        
        self.model.load_state_dict(torch.load(MODEL_DIR / MODEL_FILE))
        self.model = self.model.to(self.device)
        
        self.y_pred, self.y_true = self.trainer.evaluate(self.val_loader)
        
        with open(OUTPUT_DIR / PREDICTIONS_FILE, 'wb') as f:
            pickle.dump({'y_true': self.y_true, 'y_pred': self.y_pred}, f)

    def _generate_outputs(self):
        """Generates plots and the final report."""
        plot_training_history(self.history, save_path=str(PLOT_DIR / 'training.png'))
        plot_performance_metrics(self.y_true, self.y_pred, save_path=str(PLOT_DIR / 'performance.png'))
        
        report = generate_report(
            self.y_true, self.y_pred, self.history, save_path=str(OUTPUT_DIR / REPORT_FILE)
        )
        
        self.log.log("\n" + "─" * 60)
        self.log.log(report)
        self.log.log("─" * 60)
        self.log.log(f"\nLog: {self.log.log_file}\n")
        
    def run(self):
        """Executes the entire pipeline sequence."""
        self._load_or_process_data()
        self._setup_model_and_loaders()
        self._train_model()
        self._evaluate_model()
        self._generate_outputs()


if __name__ == '__main__':
    pipeline = EEGPipeline()
    pipeline.run()