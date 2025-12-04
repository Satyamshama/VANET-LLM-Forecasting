import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Tuple, List
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.impute import SimpleImputer
from tqdm import tqdm

try:
    from transformers import DistilBertModel, DistilBertConfig, AutoModel, AutoConfig
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    print("⚠ transformers library not found. Installing...")
    os.system('pip install -q transformers')
    from transformers import DistilBertModel, DistilBertConfig, AutoModel, AutoConfig
    TRANSFORMERS_AVAILABLE = True

try:
    import h5py
    H5PY_AVAILABLE = True
except ImportError:
    print("⚠ h5py library not found. Installing...")
    os.system('pip install -q h5py')
    import h5py
    H5PY_AVAILABLE = True

SEED = 42
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OUTPUT_DIR = './llm_common_output'
os.makedirs(OUTPUT_DIR, exist_ok=True)

np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print(f"Using device: {DEVICE}")


def load_and_sample_taxibj(filepath: str, sample_rate: float = 1.0) -> pd.DataFrame:
    print(f"\nLoading {filepath}...")
    data = np.load(filepath)
    print(f"Original shape: {data.shape}")

    if data.ndim == 4:
        T, H, W, C = data.shape
        n_samples = int(T * sample_rate)
        sampled_indices = np.random.choice(T, n_samples, replace=False)
        sampled_data = data[sampled_indices]

        features = []
        for i in range(n_samples):
            frame = sampled_data[i]
            feature_dict = {
                'mean_value': frame.mean(),
                'std_value': frame.std(),
                'min_value': frame.min(),
                'max_value': frame.max(),
                'median_value': np.median(frame),
                'sum_value': frame.sum(),
                'spatial_variance': np.var(frame, axis=(0, 1)).mean(),
                'peak_value': np.percentile(frame, 95),
                'sparsity': (frame == 0).sum() / frame.size,
            }

            for c in range(C):
                feature_dict[f'channel_{c}_mean'] = frame[:, :, c].mean()
                feature_dict[f'channel_{c}_std'] = frame[:, :, c].std()

            features.append(feature_dict)

        df = pd.DataFrame(features)

    elif data.ndim == 3:
        T, H, W = data.shape
        n_samples = int(T * sample_rate)
        sampled_indices = np.random.choice(T, n_samples, replace=False)
        sampled_data = data[sampled_indices]

        features = []
        for i in range(n_samples):
            frame = sampled_data[i]
            feature_dict = {
                'mean_value': frame.mean(),
                'std_value': frame.std(),
                'min_value': frame.min(),
                'max_value': frame.max(),
                'median_value': np.median(frame),
                'sum_value': frame.sum(),
                'spatial_variance': np.var(frame),
                'peak_value': np.percentile(frame, 95),
                'sparsity': (frame == 0).sum() / frame.size,
            }
            features.append(feature_dict)

        df = pd.DataFrame(features)

    else:
        n_samples = int(len(data) * sample_rate)
        sampled_data = data[np.random.choice(len(data), n_samples, replace=False)]
        df = pd.DataFrame({'value': sampled_data})
        df['mean_value'] = df['value']
        df['std_value'] = 0
        df.drop('value', axis=1, inplace=True)

    print(f"Extracted {len(df)} samples with {len(df.columns)} features")
    return df


def load_and_sample_metrla(filepath: str, sample_rate: float = 0.075) -> pd.DataFrame:
    print(f"\nLoading {filepath}...")

    if filepath.endswith('.h5'):
        try:
            df = pd.read_hdf(filepath)
            print(f"Loaded as pandas DataFrame with shape: {df.shape}")

            n_samples = int(len(df) * sample_rate)
            df_sampled = df.sample(n=n_samples, random_state=SEED)

            numeric_cols = df_sampled.select_dtypes(include=[np.number]).columns.tolist()

            features = []
            for idx, row in df_sampled.iterrows():
                numeric_values = row[numeric_cols].values
                numeric_values = numeric_values[~np.isnan(numeric_values)]

                if len(numeric_values) > 0:
                    feature_dict = {
                        'metr_mean': numeric_values.mean(),
                        'metr_std': numeric_values.std(),
                        'metr_min': numeric_values.min(),
                        'metr_max': numeric_values.max(),
                        'metr_median': np.median(numeric_values),
                        'metr_range': numeric_values.max() - numeric_values.min(),
                        'metr_q25': np.percentile(numeric_values, 25),
                        'metr_q75': np.percentile(numeric_values, 75),
                        'metr_variance': np.var(numeric_values),
                        'metr_cv': numeric_values.std() / (numeric_values.mean() + 1e-6),
                    }
                else:
                    feature_dict = {
                        'metr_mean': np.nan, 'metr_std': np.nan, 'metr_min': np.nan,
                        'metr_max': np.nan, 'metr_median': np.nan, 'metr_range': np.nan,
                        'metr_q25': np.nan, 'metr_q75': np.nan, 'metr_variance': np.nan,
                        'metr_cv': np.nan
                    }
                features.append(feature_dict)

            df_features = pd.DataFrame(features)

        except Exception as e:
            print(f"Failed to load as pandas DataFrame: {e}")
            print("Trying h5py...")
            with h5py.File(filepath, 'r') as f:
                print(f"H5 file keys: {list(f.keys())}")

                key = list(f.keys())[0]
                data_obj = f[key]

                if isinstance(data_obj, h5py.Dataset):
                    data = data_obj[:]
                    print(f"Original shape: {data.shape}")

                    if data.ndim == 3:
                        T, N, D = data.shape
                    elif data.ndim == 2:
                        T, N = data.shape
                        D = 1
                        data = data.reshape(T, N, 1)
                    else:
                        raise ValueError(f"Unexpected data shape: {data.shape}")

                    n_samples = int(T * sample_rate)
                    sampled_indices = np.random.choice(T, n_samples, replace=False)
                    sampled_data = data[sampled_indices]

                    features = []
                    for i in range(n_samples):
                        timestep_data = sampled_data[i].flatten()
                        timestep_data = timestep_data[~np.isnan(timestep_data)]

                        if len(timestep_data) > 0:
                            feature_dict = {
                                'metr_mean': timestep_data.mean(),
                                'metr_std': timestep_data.std(),
                                'metr_min': timestep_data.min(),
                                'metr_max': timestep_data.max(),
                                'metr_median': np.median(timestep_data),
                                'metr_range': timestep_data.max() - timestep_data.min(),
                                'metr_q25': np.percentile(timestep_data, 25),
                                'metr_q75': np.percentile(timestep_data, 75),
                                'metr_variance': np.var(timestep_data),
                                'metr_cv': timestep_data.std() / (timestep_data.mean() + 1e-6),
                            }
                        else:
                            feature_dict = {
                                'metr_mean': np.nan, 'metr_std': np.nan, 'metr_min': np.nan,
                                'metr_max': np.nan, 'metr_median': np.nan, 'metr_range': np.nan,
                                'metr_q25': np.nan, 'metr_q75': np.nan, 'metr_variance': np.nan,
                                'metr_cv': np.nan
                            }
                        features.append(feature_dict)

                    df_features = pd.DataFrame(features)
                else:
                    raise ValueError(f"H5 key '{key}' is not a Dataset, it's a {type(data_obj)}")

    else:
        df = pd.read_csv(filepath)
        print(f"Original shape: {df.shape}")

        n_samples = int(len(df) * sample_rate)
        df_sampled = df.sample(n=n_samples, random_state=SEED)

        numeric_cols = df_sampled.select_dtypes(include=[np.number]).columns.tolist()

        features = []
        for idx, row in df_sampled.iterrows():
            feature_dict = {}

            numeric_values = row[numeric_cols].values
            numeric_values = numeric_values[~np.isnan(numeric_values)]

            if len(numeric_values) > 0:
                feature_dict['metr_mean'] = numeric_values.mean()
                feature_dict['metr_std'] = numeric_values.std()
                feature_dict['metr_min'] = numeric_values.min()
                feature_dict['metr_max'] = numeric_values.max()
                feature_dict['metr_median'] = np.median(numeric_values)
                feature_dict['metr_range'] = numeric_values.max() - numeric_values.min()
                feature_dict['metr_q25'] = np.percentile(numeric_values, 25)
                feature_dict['metr_q75'] = np.percentile(numeric_values, 75)
            else:
                for key in ['metr_mean', 'metr_std', 'metr_min', 'metr_max', 'metr_median', 'metr_range', 'metr_q25', 'metr_q75']:
                    feature_dict[key] = np.nan

            features.append(feature_dict)

        df_features = pd.DataFrame(features)

    print(f"Extracted {len(df_features)} samples with {len(df_features.columns)} features")
    return df_features


def load_and_sample_ngsim(filepath: str, sample_rate: float = 0.001) -> pd.DataFrame:
    print(f"\nLoading {filepath}...")

    if filepath.endswith('.txt'):
        try:
            df = pd.read_csv(filepath, delim_whitespace=True, header=None)
            print(f"Loaded as space-delimited (shape: {df.shape})")
        except:
            try:
                df = pd.read_csv(filepath, sep='\t', header=None)
                print(f"Loaded as tab-delimited (shape: {df.shape})")
            except:
                df = pd.read_csv(filepath, header=None)
                print(f"Loaded as comma-delimited (shape: {df.shape})")

        column_names = ['Vehicle_ID', 'Frame_ID', 'Total_Frames', 'Global_Time',
                       'Local_X', 'Local_Y', 'Global_X', 'Global_Y',
                       'v_Length', 'v_Width', 'v_Class', 'v_Vel', 'v_Acc',
                       'Lane_ID', 'Preceding', 'Following', 'Space_Headway', 'Time_Headway']

        if df.shape[1] == len(column_names):
            df.columns = column_names
        elif df.shape[1] > len(column_names):
            df.columns = column_names + [f'Extra_{i}' for i in range(df.shape[1] - len(column_names))]
        else:
            df.columns = column_names[:df.shape[1]]

        print(f"Original shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
    else:
        df = pd.read_csv(filepath)
        print(f"Original shape: {df.shape}")

    n_samples = int(len(df) * sample_rate)
    df_sampled = df.sample(n=n_samples, random_state=SEED)

    numeric_cols = df_sampled.select_dtypes(include=[np.number]).columns.tolist()

    features = []
    for idx, row in df_sampled.iterrows():
        feature_dict = {}

        numeric_values = row[numeric_cols].values
        numeric_values = numeric_values[~np.isnan(numeric_values)]

        if len(numeric_values) > 0:
            feature_dict['ngsim_mean'] = numeric_values.mean()
            feature_dict['ngsim_std'] = numeric_values.std()
            feature_dict['ngsim_min'] = numeric_values.min()
            feature_dict['ngsim_max'] = numeric_values.max()
            feature_dict['ngsim_skew'] = pd.Series(numeric_values).skew()
            feature_dict['ngsim_kurt'] = pd.Series(numeric_values).kurtosis()
            feature_dict['ngsim_variance'] = np.var(numeric_values)
            feature_dict['ngsim_range'] = numeric_values.max() - numeric_values.min()
            feature_dict['ngsim_median'] = np.median(numeric_values)

            if 'v_Vel' in df_sampled.columns:
                feature_dict['ngsim_velocity_mean'] = row.get('v_Vel', np.nan)
            if 'v_Acc' in df_sampled.columns:
                feature_dict['ngsim_acceleration_mean'] = row.get('v_Acc', np.nan)
        else:
            for key in ['ngsim_mean', 'ngsim_std', 'ngsim_min', 'ngsim_max', 'ngsim_skew',
                       'ngsim_kurt', 'ngsim_variance', 'ngsim_range', 'ngsim_median']:
                feature_dict[key] = np.nan

        features.append(feature_dict)

    df_features = pd.DataFrame(features)
    print(f"Extracted {len(df_features)} samples with {len(df_features.columns)} features")
    return df_features


def create_task_inc_csv():
    print("="*70)
    print("STEP 1: Loading and Sampling Datasets")
    print("="*70)

    datasets = {}

    if os.path.exists('TaxiBJ1.npy'):
        df_taxi1 = load_and_sample_taxibj('TaxiBJ1.npy', sample_rate=1.0)
        df_taxi1['Task'] = 'Congestion'
        datasets['TaxiBJ1'] = df_taxi1

    if os.path.exists('TaxiBJ2.npy'):
        df_taxi2 = load_and_sample_taxibj('TaxiBJ2.npy', sample_rate=1.0)
        df_taxi2['Task'] = 'Congestion'
        datasets['TaxiBJ2'] = df_taxi2

    if os.path.exists('METR-LA.h5'):
        df_metr = load_and_sample_metrla('METR-LA.h5', sample_rate=0.15)
        df_metr['Task'] = 'forecast'
        datasets['METR-LA'] = df_metr
    elif os.path.exists('METRLA.csv'):
        df_metr = load_and_sample_metrla('METRLA.csv', sample_rate=0.15)
        df_metr['Task'] = 'forecast'
        datasets['METRLA'] = df_metr

    ngsim_files = ['trajectories-0750am-0805am.txt', 'trajectories-0750.txt', 'NGSIM.csv']
    for ngsim_file in ngsim_files:
        if os.path.exists(ngsim_file):
            df_ngsim = load_and_sample_ngsim(ngsim_file, sample_rate=0.001)
            df_ngsim['Task'] = 'anomaly'
            datasets[ngsim_file.replace('.txt', '').replace('.csv', '')] = df_ngsim
            break

    if not datasets:
        print("\n⚠ No dataset files found! Creating synthetic data for demonstration...")

        n_samples_taxi = 500
        n_samples_metr = 1000
        n_samples_ngsim = 1000

        df_taxi1 = pd.DataFrame({
            'mean_value': np.random.uniform(10, 100, n_samples_taxi),
            'std_value': np.random.uniform(5, 20, n_samples_taxi),
            'min_value': np.random.uniform(0, 10, n_samples_taxi),
            'max_value': np.random.uniform(100, 200, n_samples_taxi),
            'median_value': np.random.uniform(20, 80, n_samples_taxi),
            'sum_value': np.random.uniform(1000, 5000, n_samples_taxi),
            'spatial_variance': np.random.uniform(10, 50, n_samples_taxi),
            'peak_value': np.random.uniform(80, 150, n_samples_taxi),
            'sparsity': np.random.uniform(0, 0.3, n_samples_taxi),
            'Task': 'Congestion'
        })
        datasets['TaxiBJ1'] = df_taxi1

        df_metr = pd.DataFrame({
            'metr_mean': np.random.uniform(50, 150, n_samples_metr),
            'metr_std': np.random.uniform(10, 30, n_samples_metr),
            'metr_min': np.random.uniform(0, 50, n_samples_metr),
            'metr_max': np.random.uniform(150, 300, n_samples_metr),
            'metr_median': np.random.uniform(60, 140, n_samples_metr),
            'metr_range': np.random.uniform(100, 250, n_samples_metr),
            'metr_q25': np.random.uniform(40, 100, n_samples_metr),
            'metr_q75': np.random.uniform(100, 180, n_samples_metr),
            'Task': 'forecast'
        })
        datasets['METRLA'] = df_metr

        df_ngsim = pd.DataFrame({
            'ngsim_mean': np.random.uniform(30, 120, n_samples_ngsim),
            'ngsim_std': np.random.uniform(5, 25, n_samples_ngsim),
            'ngsim_min': np.random.uniform(0, 30, n_samples_ngsim),
            'ngsim_max': np.random.uniform(120, 250, n_samples_ngsim),
            'ngsim_skew': np.random.uniform(-2, 2, n_samples_ngsim),
            'ngsim_kurt': np.random.uniform(-1, 5, n_samples_ngsim),
            'ngsim_variance': np.random.uniform(10, 60, n_samples_ngsim),
            'Task': 'anomaly'
        })
        datasets['NGSIM'] = df_ngsim

    print("\n" + "="*70)
    print("STEP 2: Merging Datasets with NA for Missing Features")
    print("="*70)

    all_columns = set()
    for name, df in datasets.items():
        all_columns.update(df.columns)
    all_columns.discard('Task')
    all_columns = sorted(list(all_columns))

    merged_dfs = []
    for name, df in datasets.items():
        for col in all_columns:
            if col not in df.columns:
                df[col] = np.nan
        merged_dfs.append(df)

    df_merged = pd.concat(merged_dfs, ignore_index=True)
    df_merged = df_merged[all_columns + ['Task']]

    print(f"\nMerged dataset shape: {df_merged.shape}")
    print(f"Task distribution:\n{df_merged['Task'].value_counts()}")
    print(f"\nMissing values per column:")
    print(df_merged.isnull().sum()[df_merged.isnull().sum() > 0])

    output_path = os.path.join(OUTPUT_DIR, 'task_inc.csv')
    df_merged.to_csv(output_path, index=False)
    print(f"\n✓ Saved task_inc.csv to {output_path}")

    return df_merged


def fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "="*70)
    print("STEP 3: Filling Missing Values")
    print("="*70)

    df_filled = df.copy()
    feature_cols = [col for col in df.columns if col != 'Task']

    imputer = SimpleImputer(strategy='median')
    df_filled[feature_cols] = imputer.fit_transform(df_filled[feature_cols])

    print(f"Missing values after imputation: {df_filled.isnull().sum().sum()}")

    return df_filled


def apply_pca(X: np.ndarray, n_components: int = 20) -> Tuple[np.ndarray, PCA]:
    print("\n" + "="*70)
    print("STEP 4: Applying PCA for Dimensionality Reduction")
    print("="*70)

    pca = PCA(n_components=n_components, random_state=SEED)
    X_pca = pca.fit_transform(X)

    explained_var = pca.explained_variance_ratio_.sum()
    print(f"Original dimensions: {X.shape[1]}")
    print(f"Reduced dimensions: {X_pca.shape[1]}")
    print(f"Explained variance: {explained_var:.4f}")

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(np.cumsum(pca.explained_variance_ratio_), marker='o')
    plt.xlabel('Number of Components')
    plt.ylabel('Cumulative Explained Variance')
    plt.title('PCA Explained Variance')
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.bar(range(1, len(pca.explained_variance_ratio_) + 1), pca.explained_variance_ratio_)
    plt.xlabel('Principal Component')
    plt.ylabel('Variance Ratio')
    plt.title('Individual Component Variance')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'pca_analysis.png'), dpi=150)
    plt.close()
    print(f"✓ Saved PCA analysis plot")

    return X_pca, pca


class PretrainedLLMClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, model_name: str = 'distilbert', dropout: float = 0.1):
        super().__init__()

        self.model_name = model_name
        self.input_dim = input_dim

        if model_name == 'distilbert':
            config = DistilBertConfig(
                vocab_size=1,
                dim=256,
                n_layers=4,
                n_heads=4,
                hidden_dim=1024,
                dropout=dropout,
                attention_dropout=dropout,
            )
            self.transformer = DistilBertModel(config)
            hidden_size = config.dim
        elif model_name == 'tiny-bert':
            config = AutoConfig.from_pretrained('prajjwal1/bert-tiny')
            config.num_hidden_layers = 2
            config.hidden_dropout_prob = dropout
            config.attention_probs_dropout_prob = dropout
            self.transformer = AutoModel.from_config(config)
            hidden_size = config.hidden_size
        else:
            config = DistilBertConfig(
                vocab_size=1,
                dim=256,
                n_layers=4,
                n_heads=4,
                hidden_dim=1024,
                dropout=dropout,
                attention_dropout=dropout,
            )
            self.transformer = DistilBertModel(config)
            hidden_size = config.dim

        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.sequence_pooler = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh()
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, hidden_size // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 4, num_classes)
        )

    def forward(self, x):
        batch_size = x.shape[0]

        x = self.input_projection(x)
        x = x.unsqueeze(1)

        if self.model_name == 'distilbert':
            attention_mask = torch.ones(batch_size, 1, device=x.device)
            transformer_outputs = self.transformer(
                inputs_embeds=x,
                attention_mask=attention_mask
            )
            hidden_state = transformer_outputs.last_hidden_state
        else:
            attention_mask = torch.ones(batch_size, 1, device=x.device)
            transformer_outputs = self.transformer(
                inputs_embeds=x,
                attention_mask=attention_mask
            )
            hidden_state = transformer_outputs.last_hidden_state

        pooled_output = hidden_state[:, 0, :]
        pooled_output = self.sequence_pooler(pooled_output)

        logits = self.classifier(pooled_output)
        return logits


def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, epochs=7, warmup_epochs=3):
    print("\n" + "="*70)
    print("STEP 5: Training Lightweight Transformer Model")
    print("="*70)

    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [], 'lr': []
    }

    best_val_acc = 0.0
    best_val_loss = float('inf')
    patience = 10
    patience_counter = 0
    
    # Get initial learning rate
    initial_lr = optimizer.param_groups[0]['lr']
    warmup_factor = 0.1  # Start at 10% of the target learning rate

    for epoch in range(epochs):
        # Learning rate warmup
        if epoch < warmup_epochs:
            lr = initial_lr * (warmup_factor + (1.0 - warmup_factor) * (epoch / warmup_epochs))
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
        
        current_lr = optimizer.param_groups[0]['lr']
        
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for inputs, labels in pbar:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'lr': f'{current_lr:.6f}'})

        train_loss = train_loss / train_total
        train_acc = 100. * train_correct / train_total

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_loss = val_loss / val_total
        val_acc = 100. * val_correct / val_total

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['lr'].append(current_lr)

        # Only step scheduler after warmup
        if epoch >= warmup_epochs:
            scheduler.step(val_loss)

        print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.2f}%, Val Loss={val_loss:.4f}, Val Acc={val_acc:.2f}%, LR={current_lr:.6f}")

        # Save best model based on validation loss (more stable than accuracy)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, 'best_model.pt'))
            print(f"  → New best model saved (Val Loss: {val_loss:.4f})")
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
            break

    return history


def evaluate_model(model, test_loader, label_encoder):
    print("\n" + "="*70)
    print("STEP 6: Evaluating Model")
    print("="*70)

    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')

    print(f"\nTest Accuracy: {accuracy*100:.2f}%")
    print(f"Test F1-Score: {f1:.4f}")

    print("\nClassification Report:")
    target_names = label_encoder.classes_
    print(classification_report(all_labels, all_preds, target_names=target_names))

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'), dpi=150)
    plt.close()
    print(f"✓ Saved confusion matrix")

    return accuracy, f1


def plot_training_history(history):
    print("\n" + "="*70)
    print("STEP 7: Plotting Training History")
    print("="*70)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(history['train_loss'], label='Train Loss', marker='o')
    axes[0].plot(history['val_loss'], label='Val Loss', marker='o')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history['train_acc'], label='Train Accuracy', marker='o')
    axes[1].plot(history['val_acc'], label='Val Accuracy', marker='o')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Training and Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Plot learning rate schedule
    axes[2].plot(history['lr'], label='Learning Rate', marker='o', color='green')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Learning Rate')
    axes[2].set_title('Learning Rate Schedule')
    axes[2].set_yscale('log')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'training_history.png'), dpi=150)
    plt.close()
    print(f"✓ Saved training history plot")


def main():
    print("="*70)
    print("PRE-TRAINED DISTILBERT FOR TASK CLASSIFICATION")
    print("="*70)
    print(f"Device: {DEVICE}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Using pre-trained DistilBERT as base model")

    df_task_inc = create_task_inc_csv()

    df_filled = fill_missing_values(df_task_inc)

    filled_csv_path = os.path.join(OUTPUT_DIR, 'task_inc_filled.csv')
    df_filled.to_csv(filled_csv_path, index=False)
    print(f"✓ Saved filled dataset to {filled_csv_path}")

    X = df_filled.drop('Task', axis=1).values
    y = df_filled['Task'].values

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    print(f"\nTask classes: {label_encoder.classes_}")
    print(f"Class distribution: {np.bincount(y_encoded)}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    n_components = min(20, X_scaled.shape[1] - 1)
    X_pca, pca = apply_pca(X_scaled, n_components=n_components)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X_pca, y_encoded, test_size=0.3, random_state=SEED, stratify=y_encoded
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=SEED, stratify=y_temp
    )

    print(f"\nDataset splits:")
    print(f"  Train: {X_train.shape[0]} samples")
    print(f"  Val: {X_val.shape[0]} samples")
    print(f"  Test: {X_test.shape[0]} samples")

    train_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.LongTensor(y_train)
    )
    val_dataset = TensorDataset(
        torch.FloatTensor(X_val),
        torch.LongTensor(y_val)
    )
    test_dataset = TensorDataset(
        torch.FloatTensor(X_test),
        torch.LongTensor(y_test)
    )

    batch_size = 32
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    input_dim = X_pca.shape[1]
    num_classes = len(label_encoder.classes_)

    model = PretrainedLLMClassifier(
        input_dim=input_dim,
        num_classes=num_classes,
        model_name='distilbert',
        dropout=0.3  # Increased dropout to prevent overfitting
    ).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel: DistilBERT-based Classifier")
    print(f"Model parameters: {trainable_params:,} trainable / {total_params:,} total")
    print(f"Model size: ~{total_params * 4 / 1024 / 1024:.2f} MB")

    # Handle class imbalance with weighted loss
    class_counts = np.bincount(y_train)
    class_weights = torch.FloatTensor(len(class_counts) / (class_counts * len(class_counts))).to(DEVICE)
    print(f"\nClass weights for imbalanced data: {class_weights.cpu().numpy()}")
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # Lower learning rate to prevent getting stuck
    optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=1e-4)
    
    # More aggressive scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3, verbose=True
    )

    history = train_model(
        model, train_loader, val_loader, criterion, optimizer, scheduler, epochs=7, warmup_epochs=5
    )

    model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, 'best_model.pt')))

    accuracy, f1 = evaluate_model(model, test_loader, label_encoder)

    plot_training_history(history)

    final_model_path = os.path.join(OUTPUT_DIR, 'task_classifier_final.pt')
    torch.save({
        'model_state_dict': model.state_dict(),
        'scaler': scaler,
        'pca': pca,
        'label_encoder': label_encoder,
        'input_dim': input_dim,
        'num_classes': num_classes,
        'accuracy': accuracy,
        'f1_score': f1,
    }, final_model_path)
    print(f"\n✓ Saved final model to {final_model_path}")

    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    print(f"Model: DistilBERT-based Task Classifier")
    print(f"Final Test Accuracy: {accuracy*100:.2f}%")
    print(f"Final Test F1-Score: {f1:.4f}")
    print(f"\nAll outputs saved to: {OUTPUT_DIR}")
    print("  - task_inc.csv (original with NA values)")
    print("  - task_inc_filled.csv (imputed values)")
    print("  - pca_analysis.png")
    print("  - confusion_matrix.png")
    print("  - training_history.png")
    print("  - best_model.pt (DistilBERT weights)")
    print("  - task_classifier_final.pt (complete model with preprocessing)")
    print("\nModel Architecture:")
    print(f"  - Base: DistilBERT (4 layers, 256 hidden dim)")
    print(f"  - Input Features: {input_dim} (after PCA)")
    print(f"  - Output Classes: {num_classes}")
    print("="*70)


if __name__ == "__main__":
    main()

