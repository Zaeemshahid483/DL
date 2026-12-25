# ===== Block 1: Import Libraries =====
import os
import time
import random
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from IPython.display import display


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if device.type == 'cpu':
    torch.set_num_threads(1)

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 180)
FAST_RUN = os.environ.get('TUTORIAL16_FAST', '0') == '1'
MAX_EPOCHS = 12 if FAST_RUN else 1000
print('Device:', device)
print('Run mode:', 'fast test' if FAST_RUN else 'full tutorial')
print('MLP maximum epochs:', MAX_EPOCHS)


def sync():
    if device.type == 'cuda':
        torch.cuda.synchronize()


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ===== Block 2: Load the Dataset =====
data = load_breast_cancer()
X = data.data.astype(np.float64)
y = data.target.astype(np.int64)
names = np.array(data.feature_names)
mean_cols = np.flatnonzero([name.startswith('mean ') for name in names])
error_cols = np.flatnonzero([' error' in name for name in names])
worst_cols = np.flatnonzero([name.startswith('worst ') for name in names])
assert len(mean_cols) == len(error_cols) == len(worst_cols) == 10
assert len(set(np.concatenate([mean_cols, error_cols, worst_cols]))) == 30
print('Samples:', X.shape[0], '| Features:', X.shape[1], '| Classes:', len(data.target_names))
display(pd.DataFrame({'Class': data.target_names, 'Label': [0, 1],
                      'Samples': np.bincount(y)}))
display(pd.DataFrame({'Group': ['Mean', 'Error', 'Worst'],
                      'Features': [len(mean_cols), len(error_cols), len(worst_cols)]}))
print('Educational benchmark only; not a clinical diagnostic system.')


# ===== Block 3: Model and Evaluation Function =====
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
folds = list(cv.split(X, y))
BASE = {'scale': True, 'layers': (32, 16), 'alpha': 1e-3, 'lr': 1e-3, 'seed': 0}
BATCH_SIZE = 200
TOL = 1e-4
PATIENCE = 10


def build(n_features, layers=(32, 16)):
    modules = []
    for width in layers:
        modules.extend([nn.Linear(n_features, width), nn.ReLU()])
        n_features = width
    modules.append(nn.Linear(n_features, 1))
    return nn.Sequential(*modules).to(device)


def as_tensor(values):
    return torch.as_tensor(values, dtype=torch.float32, device=device)


def fit_model(X_train, y_train, cfg):
    set_seed(cfg['seed'])
    scaler = StandardScaler().fit(X_train) if cfg['scale'] else None
    features = scaler.transform(X_train) if scaler is not None else X_train
    xt, yt = as_tensor(features), as_tensor(y_train)
    model = build(xt.shape[1], cfg['layers'])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    criterion = nn.BCEWithLogitsLoss()
    weights = [p for p in model.parameters() if p.ndim > 1]
    best_loss, stale = float('inf'), 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(xt), device=device)
        epoch_total = torch.zeros((), device=device)
        for indices in order.split(BATCH_SIZE):
            xb, yb = xt[indices], yt[indices]
            optimizer.zero_grad()
            loss = criterion(model(xb).squeeze(1), yb)
            if cfg['alpha']:
                # L2 penalty on weight matrices only, not bias vectors.
                loss = loss + cfg['alpha'] / (2 * len(xt)) * sum(
                    w.square().sum() for w in weights)
            loss.backward()
            optimizer.step()
            epoch_total += loss.detach() * len(indices)
        epoch_loss = epoch_total.item() / len(xt)
        if not np.isfinite(epoch_loss):
            raise RuntimeError('Non-finite training loss')
        if epoch_loss < best_loss - TOL:
            stale = 0
        else:
            stale += 1
        best_loss = min(best_loss, epoch_loss)
        if stale > PATIENCE:
            break
    model.eval()
    with torch.no_grad():
        final_loss = criterion(model(xt).squeeze(1), yt).item()
    return model, scaler, epoch, final_loss


def predict(fitted, features):
    model, scaler, _, _ = fitted
    if scaler is not None:
        features = scaler.transform(features)
    model.eval()
    with torch.no_grad():
        return (model(as_tensor(features)).squeeze(1) >= 0).long().cpu().numpy()


def accuracy(fitted, features, labels):
    return 100 * np.mean(predict(fitted, features) == labels)


def noisy_fold(train_x, test_x, sigma, fold_id):
    if sigma == 0:
        return train_x, test_x
    # Derive noise scales from training data only.
    rng = np.random.default_rng(100 + fold_id)
    std = train_x.std(axis=0)
    return (train_x + sigma * rng.normal(size=train_x.shape) * std,
            test_x + sigma * rng.normal(size=test_x.shape) * std)


def evaluate(cfg=None, X_=None, noise=0.0, keep_models=False):
    cfg = BASE.copy() if cfg is None else cfg.copy()
    X_ = X if X_ is None else X_
    scores, losses, epochs, fitted_models = [], [], [], []
    sync()
    start = time.perf_counter()
    for i, (tr, te) in enumerate(folds):
        train_x, test_x = noisy_fold(X_[tr], X_[te], noise, i)
        fitted = fit_model(train_x, y[tr], cfg)
        scores.append(accuracy(fitted, test_x, y[te]))
        losses.append(fitted[3])
        epochs.append(fitted[2])
        params = count_parameters(fitted[0])
        if keep_models:
            fitted_models.append(fitted)
    sync()
    result = {'Accuracy (%)': np.mean(scores), 'Std (pp)': np.std(scores),
              'Parameters': params, 'Train BCE': np.mean(losses),
              'Mean epochs': np.mean(epochs), 'Seconds': time.perf_counter() - start}
    return result, np.array(scores), fitted_models


def config(**kwargs):
    return {**BASE, **kwargs}


def row(label, result, label_col='Variant'):
    return {label_col: label, **result}


def print_row(label, result):
    print(f"{label}: {result['Accuracy (%)']:.2f}% (+/- {result['Std (pp)']:.2f}), "
          f"epochs={result['Mean epochs']:.1f}, time={result['Seconds']:.2f}s")


def show_table(frame):
    rounded = frame.round(4)
    for column in ('alpha', 'lr', 'Learning rate'):
        if column in frame:
            rounded[column] = frame[column].map(lambda value: f'{value:g}')
    display(rounded)


print('Fixed five-fold stratified cross-validation; split seed = 0.')
print('Fold sizes:', [(len(tr), len(te)) for tr, te in folds])
print('Baseline:', BASE)


# ===== Block 4: Train the Full Model (Baseline) =====
base_result, base_scores, base_models = evaluate(keep_models=True)
base_acc = base_result['Accuracy (%)']
base_std = base_result['Std (pp)']
print('Architecture: 30 -> 32 -> 16 -> 1 (ReLU hidden layers, binary logit output)')
print_row('Full model', base_result)
show_table(pd.DataFrame([row('Full model', base_result)]))
show_table(pd.DataFrame({'Fold': np.arange(1, 6), 'Accuracy (%)': base_scores}))


# ===== Block 5: Ablation Study =====
variants = [
    ('- feature scaling', config(scale=False), X),
    ('- second hidden layer', config(layers=(32,)), X),
    ('- L2 regularisation', config(alpha=0.0), X),
    ("- 'mean' features", config(), np.delete(X, mean_cols, axis=1)),
    ("- 'error' features", config(), np.delete(X, error_cols, axis=1)),
    ("- 'worst' features", config(), np.delete(X, worst_cols, axis=1))
]
ablation_rows = [row('Full model', base_result)]
ablation_scores = {'Full model': base_scores}
for name, cfg, features in variants:
    result, scores, _ = evaluate(cfg, features)
    ablation_rows.append(row(name, result))
    ablation_scores[name] = scores
    print_row(name, result)

ablation = pd.DataFrame(ablation_rows)
ablation['Change vs full (pp)'] = ablation['Accuracy (%)'] - base_acc
show_table(ablation)
fold_table = pd.DataFrame(ablation_scores, index=np.arange(1, 6)).T
fold_table.columns = [f'Fold {i}' for i in range(1, 6)]
display(fold_table.round(2))
worst_variant = ablation.iloc[1:].loc[ablation.iloc[1:]['Change vs full (pp)'].idxmin()]
print(f"Largest observed ablation loss: {worst_variant['Variant']} "
      f"({worst_variant['Change vs full (pp)']:+.2f} pp)")


# ===== Block 6: Visualize the Ablation Results =====
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True, gridspec_kw={'width_ratios': [1.5, 1]})
positions = np.arange(len(ablation))
ax[0].errorbar(ablation['Accuracy (%)'], positions, xerr=ablation['Std (pp)'],
               fmt='o', color='#164f82', capsize=3)
ax[0].axvline(base_acc, linestyle='--', color='#21354a', label='Full model')
ax[0].set_yticks(positions, ablation['Variant'])
ax[0].set_ylim(len(positions) - 0.5, -0.5)
ax[0].set_xlabel('5-fold CV accuracy (%)')
ax[0].set_title('Accuracy (mean +/- fold SD)')
ax[0].legend()
colors = np.where(ablation['Change vs full (pp)'] < 0, '#b85146', '#36846c')
ax[1].barh(positions, ablation['Change vs full (pp)'], color=colors)
ax[1].axvline(0, color='black', linewidth=0.8)
ax[1].tick_params(axis='y', labelleft=False)
ax[1].set_title('Change from full model')
ax[1].set_xlabel('Percentage points')
for axis in ax:
    axis.grid(axis='x', alpha=0.25)
fig.tight_layout()
plt.savefig('ablation_results.png', dpi=120, bbox_inches='tight')
plt.show()
plt.close()


# ===== Block 7: Sensitivity to Hyper-parameters =====
lrs = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
alphas = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def sweep(parameter, values):
    rows = []
    for value in values:
        if value == BASE[parameter]:
            result = base_result
        else:
            result, _, _ = evaluate(config(**{parameter: value}))
        rows.append({parameter: value, **result})
        print_row(f'{parameter}={value:g}', result)
    table = pd.DataFrame(rows)
    table['Change vs full (pp)'] = table['Accuracy (%)'] - base_acc
    return table


lr_table = sweep('lr', lrs)
alpha_table = sweep('alpha', alphas)
show_table(lr_table)
show_table(alpha_table)
for table, name in [(lr_table, 'Learning rate'), (alpha_table, 'L2 penalty')]:
    print(f"{name} accuracy range: {table['Accuracy (%)'].min():.2f}% to "
          f"{table['Accuracy (%)'].max():.2f}%")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for axis, table, key, title in [(ax[0], lr_table, 'lr', 'Learning rate'),
                                (ax[1], alpha_table, 'alpha', 'L2 penalty (alpha)')]:
    axis.errorbar(table[key], table['Accuracy (%)'], yerr=table['Std (pp)'],
                  marker='o', capsize=3, color='#164f82')
    axis.set_xscale('log')
    axis.set_xticks(table[key], [f'{v:g}' for v in table[key]], rotation=25)
    axis.axhline(base_acc, linestyle='--', color='gray')
    axis.set_xlabel(title)
    axis.set_ylabel('5-fold CV accuracy (%)')
    axis.set_title('Sensitivity to ' + title.lower())
    axis.grid(alpha=0.25)
fig.tight_layout()
plt.savefig('hyperparameter_sensitivity.png', dpi=120, bbox_inches='tight')
plt.show()
plt.close()


# ===== Block 8: Robustness to Random Seed and Noise =====
seed_rows = []
for seed in range(5):
    result = base_result if seed == BASE['seed'] else evaluate(config(seed=seed))[0]
    seed_rows.append({'Seed': seed, **result})
    print_row(f'Seed {seed}', result)
seed_table = pd.DataFrame(seed_rows)
show_table(seed_table)
print(f"Across-seed mean: {seed_table['Accuracy (%)'].mean():.2f}% "
      f"(+/- {seed_table['Accuracy (%)'].std(ddof=0):.2f} pp)")

noise_rows = [{'Noise (% of train SD)': 0, 'Retrained accuracy (%)': base_acc,
               'Retrained fold SD (pp)': base_std, 'Test-only accuracy (%)': base_acc,
               'Test-only fold SD (pp)': base_std, 'Retrain seconds': base_result['Seconds']}]
for sigma in [0.05, 0.10, 0.20]:
    result, _, _ = evaluate(noise=sigma)
    test_only = []
    for i, (tr, te) in enumerate(folds):
        _, noisy_test = noisy_fold(X[tr], X[te], sigma, i)
        test_only.append(accuracy(base_models[i], noisy_test, y[te]))
    noise_rows.append({'Noise (% of train SD)': int(sigma * 100),
                       'Retrained accuracy (%)': result['Accuracy (%)'],
                       'Retrained fold SD (pp)': result['Std (pp)'],
                       'Test-only accuracy (%)': np.mean(test_only),
                       'Test-only fold SD (pp)': np.std(test_only),
                       'Retrain seconds': result['Seconds']})
noise_table = pd.DataFrame(noise_rows)
show_table(noise_table)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].errorbar(seed_table['Seed'], seed_table['Accuracy (%)'],
               yerr=seed_table['Std (pp)'], fmt='o-', capsize=3)
ax[0].set_xticks(seed_table['Seed'])
ax[0].set_xlabel('Model seed (fixed CV folds)')
ax[0].set_ylabel('5-fold CV accuracy (%)')
ax[0].set_title('Random seed robustness')
for label, metric, error in [('Retrain with noise', 'Retrained accuracy (%)', 'Retrained fold SD (pp)'),
                             ('Noise only at test', 'Test-only accuracy (%)', 'Test-only fold SD (pp)')]:
    ax[1].errorbar(noise_table['Noise (% of train SD)'], noise_table[metric],
                   yerr=noise_table[error], marker='o', capsize=3, label=label)
ax[1].set_xlabel('Gaussian noise (% of training feature SD)')
ax[1].set_ylabel('5-fold CV accuracy (%)')
ax[1].set_title('Input noise robustness')
ax[1].legend()
for axis in ax:
    axis.axhline(base_acc, color='gray', linestyle='--')
    axis.grid(alpha=0.25)
fig.tight_layout()
plt.savefig('seed_and_noise_robustness.png', dpi=120, bbox_inches='tight')
plt.show()
plt.close()


# ===== Block 9: Input Sensitivity (Permutation Importance) =====
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25,
                                         stratify=y, random_state=0)
heldout_model = fit_model(X_tr, y_tr, BASE)
heldout_acc = accuracy(heldout_model, X_te, y_te)
print(f'75/25 split: {len(X_tr)} train, {len(X_te)} test; test accuracy={heldout_acc:.2f}%')
rng = np.random.default_rng(0)
repeats = 20
# Reuse the same permutation orders for all columns.
orders = [rng.permutation(len(X_te)) for _ in range(repeats)]
importance_rows = []
for j, name in enumerate(names):
    drops = []
    for order in orders:
        shuffled = X_te.copy()
        shuffled[:, j] = X_te[order, j]
        drops.append(heldout_acc - accuracy(heldout_model, shuffled, y_te))
    importance_rows.append({'Feature': name, 'Mean drop (pp)': np.mean(drops),
                            'Std (pp)': np.std(drops)})
importance = pd.DataFrame(importance_rows).sort_values('Mean drop (pp)', ascending=False)
show_table(importance.reset_index(drop=True))
top = importance.head(8).iloc[::-1]
plt.figure(figsize=(8, 4.5))
plt.barh(top['Feature'], top['Mean drop (pp)'], color='#164f82')
plt.axvline(0, color='black', linewidth=0.8)
plt.xlabel('Mean accuracy drop when shuffled (pp)')
plt.title('Input sensitivity: top eight permutation importances')
plt.grid(axis='x', alpha=0.25)
plt.tight_layout()
plt.savefig('permutation_importance.png', dpi=120, bbox_inches='tight')
plt.show()
plt.close()
print('Most sensitive feature:', importance.iloc[0]['Feature'])
print('Permutation importance uses one fixed held-out model; correlated features can share information.')


# ===== Block 10: Task 1 - Remove the first hidden layer instead of the second and compare the results =====
first_result, first_scores, _ = evaluate(config(layers=(16,)))
print_row('- first hidden layer', first_result)
second_row = ablation.loc[ablation['Variant'] == '- second hidden layer'].iloc[0].to_dict()
task1 = pd.DataFrame([row('Full (32, 16)', base_result),
                      {**second_row, 'Variant': 'Remove second (32)'},
                      row('Remove first (16)', first_result)])
task1['Change vs full (pp)'] = task1['Accuracy (%)'] - base_acc
show_table(task1)

plt.figure(figsize=(8, 4))
plt.errorbar(task1['Accuracy (%)'], np.arange(len(task1)), xerr=task1['Std (pp)'],
             fmt='o', color='#164f82', capsize=4)
plt.yticks(np.arange(len(task1)), task1['Variant'])
plt.gca().set_ylim(len(task1) - 0.5, -0.5)
plt.axvline(base_acc, linestyle='--', color='gray')
plt.xlabel('5-fold CV accuracy (%)')
plt.title('Task 1: removing either hidden layer')
plt.grid(axis='x', alpha=0.25)
plt.tight_layout()
plt.savefig('task1_hidden_layer_ablation.png', dpi=120, bbox_inches='tight')
plt.show()
plt.close()


# ===== Block 11: Task 2 - Perform a sensitivity analysis on the number of neurons =====
widths = [8, 16, 32, 64, 128]
width_rows = []
for width in widths:
    result = base_result if width == 32 else evaluate(config(layers=(width, 16)))[0]
    width_rows.append({'First layer neurons': width, 'Second layer neurons': 16, **result})
    print_row(f'Width {width}', result)
width_table = pd.DataFrame(width_rows)
width_table['Change vs full (pp)'] = width_table['Accuracy (%)'] - base_acc
show_table(width_table)
print('Highest observed CV accuracy:', width_table.loc[width_table['Accuracy (%)'].idxmax(),
                                                      'First layer neurons'], 'neurons')

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].errorbar(widths, width_table['Accuracy (%)'], yerr=width_table['Std (pp)'],
               marker='o', capsize=3)
ax[0].axhline(base_acc, color='gray', linestyle='--')
ax[0].set_ylabel('5-fold CV accuracy (%)')
ax[0].set_title('Sensitivity to first hidden layer width')
ax[1].plot(widths, width_table['Parameters'], 'o-', color='#36846c')
ax[1].set_ylabel('Trainable parameters')
ax[1].set_title('Model capacity')
for axis in ax:
    axis.set_xticks(widths)
    axis.set_xscale('log', base=2)
    axis.set_xticks(widths, [str(w) for w in widths])
    axis.set_xlabel('First hidden layer neurons')
    axis.grid(alpha=0.25)
fig.tight_layout()
plt.savefig('task2_neuron_sensitivity.png', dpi=120, bbox_inches='tight')
plt.show()
plt.close()


# ===== Block 12: Task 3 - Use your case study in the course and use ablation and sensitivity analysis =====
# Reuse the IMDb sentiment classification case from Tutorial 15.
# Use the same dataset and model architecture, with an independent test set.
dataset_dir = Path(os.environ.get('TUTORIAL16_DATA_DIR', '.tutorial16_data'))
dataset_dir.mkdir(parents=True, exist_ok=True)
dataset_file = dataset_dir / 'imdb.npz'
dataset_url = 'https://storage.googleapis.com/tensorflow/tf-keras-datasets/imdb.npz'
dataset_hash = '69664113be75683a8fe16e3ed0ab59fda8886cb3cd7ada244f7d9544e4676b9f'


def verified(path):
    return path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == dataset_hash


if not verified(dataset_file):
    part = dataset_file.with_suffix('.part')
    for attempt in range(3):
        try:
            with urllib.request.urlopen(dataset_url, timeout=90) as source:
                part.write_bytes(source.read())
            if not verified(part):
                raise ValueError('IMDb checksum mismatch')
            part.replace(dataset_file)
            break
        except Exception as exc:
            part.unlink(missing_ok=True)
            if attempt == 2:
                raise RuntimeError('IMDb download failed after three attempts') from exc
            time.sleep(2 ** attempt)

with np.load(dataset_file, allow_pickle=True) as archive:
    raw_train, raw_test = archive['x_train'], archive['x_test']
    labels_train, labels_test = archive['y_train'], archive['y_test']

VOCAB, MAX_LEN, PAD, START, OOV = 10000, 160, 0, 1, 2
train_ids, val_ids = train_test_split(np.arange(len(raw_train)), test_size=0.2,
                                     random_state=42, stratify=labels_train)
test_ids = np.arange(len(raw_test))


def subset(ids, labels, n):
    return train_test_split(ids, train_size=n, random_state=42,
                            stratify=labels[ids])[0]


if FAST_RUN:
    train_ids = subset(train_ids, labels_train, 512)
    val_ids = subset(val_ids, labels_train, 128)
    test_ids = subset(test_ids, labels_test, 256)


def encode_reviews(reviews):
    output = np.zeros((len(reviews), MAX_LEN), dtype=np.int64)
    for i, review in enumerate(reviews):
        tokens = [START] + [int(w) + 3 if int(w) + 3 < VOCAB else OOV for w in review]
        tokens = tokens[:MAX_LEN]
        output[i, :len(tokens)] = tokens
    return output


sx_train = torch.from_numpy(encode_reviews(raw_train[train_ids]))
sx_val = torch.from_numpy(encode_reviews(raw_train[val_ids]))
sx_test = torch.from_numpy(encode_reviews(raw_test[test_ids]))
sy_train = torch.from_numpy(labels_train[train_ids].astype(np.float32))
sy_val = torch.from_numpy(labels_train[val_ids].astype(np.float32))
sy_test = torch.from_numpy(labels_test[test_ids].astype(np.float32))

print('Case study: Tutorial 15 IMDb sentiment classification')
display(pd.DataFrame({'Split': ['Train', 'Validation', 'Test'],
                      'Reviews': [len(sy_train), len(sy_val), len(sy_test)],
                      'Positive': [int(v.sum()) for v in (sy_train, sy_val, sy_test)]}))
assert not set(train_ids).intersection(val_ids)

CASE_EPOCHS = 1 if FAST_RUN else 5
CASE_BATCH = 128
CASE_BASE = {'hidden': 64, 'dropout': 0.3, 'lr': 1e-3,
             'recurrent': True, 'train_embedding': True}
if device.type == 'cpu':
    torch.set_num_threads(min(4, os.cpu_count() or 1))


class SentimentLSTM(nn.Module):
    def __init__(self, hidden=64, dropout=0.3, recurrent=True, train_embedding=True):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB, 64, padding_idx=PAD)
        self.embedding.weight.requires_grad_(train_embedding)
        self.lstm = nn.LSTM(64, hidden, batch_first=True) if recurrent else None
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden if recurrent else 64, 1)

    def forward(self, x):
        embedded = self.embedding(x)
        lengths = (x != PAD).sum(1).clamp(min=1)
        if self.lstm is not None:
            out, _ = self.lstm(embedded)
            summary = out[torch.arange(x.shape[0], device=x.device), lengths - 1]
        else:
            # Order-insensitive replacement when the recurrent layer is removed.
            summary = (embedded * (x != PAD).unsqueeze(-1)).sum(1) / lengths.unsqueeze(1)
        return self.output(self.dropout(summary)).squeeze(1)


def case_loader(x, y, shuffle=False):
    return torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y),
                batch_size=CASE_BATCH, shuffle=shuffle, pin_memory=device.type == 'cuda',
                generator=torch.Generator().manual_seed(42) if shuffle else None)


case_loss = nn.BCEWithLogitsLoss()


def case_pass(model, loader, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct = 0.0, 0
    with torch.set_grad_enabled(training):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(xb)
            loss = case_loss(logits, yb)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(xb)
            correct += ((logits.detach() >= 0) == (yb >= 0.5)).sum().item()
    n = len(loader.dataset)
    return total_loss / n, 100 * correct / n


def train_case(label, **changes):
    cfg = {**CASE_BASE, **changes}
    set_seed(42)
    model = SentimentLSTM(cfg['hidden'], cfg['dropout'],
                          cfg['recurrent'], cfg['train_embedding']).to(device)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg['lr'])
    train_loader = case_loader(sx_train, sy_train, shuffle=True)
    val_loader = case_loader(sx_val, sy_val)
    best_loss, best_state, best_epoch = float('inf'), None, None
    sync()
    start = time.perf_counter()
    for epoch in range(1, CASE_EPOCHS + 1):
        tr_loss, tr_acc = case_pass(model, train_loader, optimizer)
        va_loss, va_acc = case_pass(model, val_loader)
        if va_loss < best_loss:
            best_loss, best_epoch = va_loss, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f'{label} | epoch {epoch}/{CASE_EPOCHS}: train loss {tr_loss:.4f}, '
              f'train acc {tr_acc:.2f}%, val loss {va_loss:.4f}, val acc {va_acc:.2f}%')
    sync()
    seconds = time.perf_counter() - start
    model.load_state_dict(best_state)
    va_loss, va_acc = case_pass(model, val_loader)
    result = {'Variant': label, 'Parameters': count_parameters(model),
              'Best epoch': best_epoch, 'Final train BCE': tr_loss,
              'Final train accuracy (%)': tr_acc, 'Val BCE': va_loss,
              'Val accuracy (%)': va_acc, 'Seconds': seconds}
    return result, best_state, cfg


case_results = {}
case_results['Full LSTM'] = train_case('Full LSTM')
for label, changes in [('No dropout', {'dropout': 0.0}),
                       ('No LSTM (mean pooling)', {'recurrent': False}),
                       ('Frozen embedding', {'train_embedding': False})]:
    case_results[label] = train_case(label, **changes)

case_ablation = pd.DataFrame([case_results[label][0] for label in
              ['Full LSTM', 'No dropout', 'No LSTM (mean pooling)', 'Frozen embedding']])
case_base_acc = case_results['Full LSTM'][0]['Val accuracy (%)']
case_ablation['Change vs full (pp)'] = case_ablation['Val accuracy (%)'] - case_base_acc
show_table(case_ablation)

case_width_rows = []
for width in [8, 16, 32, 64, 128]:
    label = 'Full LSTM' if width == 64 else f'LSTM width {width}'
    if label not in case_results:
        case_results[label] = train_case(label, hidden=width)
    case_width_rows.append({'Hidden units': width, **case_results[label][0]})
case_width = pd.DataFrame(case_width_rows)
case_width['Change vs full (pp)'] = case_width['Val accuracy (%)'] - case_base_acc
show_table(case_width)

case_lr_rows = []
for rate in [3e-4, 1e-3, 3e-3]:
    label = 'Full LSTM' if rate == 1e-3 else f'LSTM lr {rate:g}'
    if label not in case_results:
        case_results[label] = train_case(label, lr=rate)
    case_lr_rows.append({'Learning rate': rate, **case_results[label][0]})
case_lr = pd.DataFrame(case_lr_rows)
case_lr['Change vs full (pp)'] = case_lr['Val accuracy (%)'] - case_base_acc
show_table(case_lr)

# Select a configuration using validation accuracy only, then test it and the baseline.
chosen = max(case_results, key=lambda key: case_results[key][0]['Val accuracy (%)'])
test_rows = []
for label in dict.fromkeys(['Full LSTM', chosen]):
    result, state, cfg = case_results[label]
    model = SentimentLSTM(cfg['hidden'], cfg['dropout'], cfg['recurrent'],
                          cfg['train_embedding']).to(device)
    model.load_state_dict(state)
    test_loss, test_acc = case_pass(model, case_loader(sx_test, sy_test))
    test_rows.append({'Variant': label, 'Val accuracy (%)': result['Val accuracy (%)'],
                      'Test BCE': test_loss, 'Test accuracy (%)': test_acc})
print('Selected by validation accuracy only:', chosen)
show_table(pd.DataFrame(test_rows))

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
ax[0].barh(case_ablation['Variant'], case_ablation['Change vs full (pp)'],
           color=np.where(case_ablation['Change vs full (pp)'] < 0, '#b85146', '#36846c'))
ax[0].invert_yaxis()
ax[0].axvline(0, color='black', linewidth=0.8)
ax[0].set_xlabel('Change in validation accuracy (pp)')
ax[0].set_title('IMDb ablation')
ax[1].plot(case_width['Hidden units'], case_width['Val accuracy (%)'], 'o-')
ax[1].set_xscale('log', base=2)
ax[1].set_xticks(case_width['Hidden units'], [str(w) for w in case_width['Hidden units']])
ax[1].set_xlabel('LSTM hidden units')
ax[1].set_ylabel('Validation accuracy (%)')
ax[1].set_title('Width sensitivity')
ax[2].semilogx(case_lr['Learning rate'], case_lr['Val accuracy (%)'], 'o-')
ax[2].set_xticks(case_lr['Learning rate'], [f'{v:g}' for v in case_lr['Learning rate']])
ax[2].set_xlabel('Learning rate')
ax[2].set_ylabel('Validation accuracy (%)')
ax[2].set_title('Learning rate sensitivity')
for axis in ax[1:]:
    axis.axhline(case_base_acc, color='gray', linestyle='--')
for axis in ax:
    axis.grid(alpha=0.25)
fig.tight_layout()
plt.savefig('task3_case_study_sensitivity.png', dpi=120, bbox_inches='tight')
plt.show()
plt.close()
print('All tutorial sections and tasks completed.')
