# ===== Block 1: Import Libraries =====
import os
import sys
import time
import random
import hashlib
import json
import re
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, precision_recall_fscore_support,
                             confusion_matrix)
from IPython.display import display

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 160)
pd.set_option('display.max_colwidth', 100)

try:
    import yfinance as yf
except ImportError:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'yfinance'])
    import yfinance as yf


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if device.type == 'cpu':
    torch.set_num_threads(min(4, os.cpu_count() or 1))

# Only for a quick local test; leave unset for the complete tutorial.
FAST_RUN = os.environ.get('TUTORIAL15_FAST', '0') == '1'
print('Device:', device)
print('Run mode:', 'fast test' if FAST_RUN else 'full tutorial')


# ===== Block 2: Fetch Google Stock Data =====
ticker = 'GOOGL'
start_date, end_date = '2010-01-01', '2024-12-01'
df = pd.DataFrame()
for attempt in range(3):
    try:
        df = yf.download(ticker, start=start_date, end=end_date,
                         auto_adjust=False, progress=False, threads=False, timeout=20)
        if not df.empty:
            break
    except Exception as exc:
        print(f'Download attempt {attempt + 1}: {exc}')
    if attempt < 2:
        time.sleep(2 ** attempt)

if df.empty:
    raise RuntimeError('Yahoo Finance returned no data after three attempts. '
                       'Check the connection and run this block again.')

# yfinance can return either one-level or multi-level columns.
close = df['Close']
if isinstance(close, pd.DataFrame):
    close = close[ticker]
close = close.sort_index().dropna()
close = close[~close.index.duplicated(keep='first')]
assert len(close) > 600 and np.isfinite(close.to_numpy()).all()
data = close.to_numpy(dtype=np.float64).reshape(-1, 1)
dates = close.index

print(f'{ticker}: {len(data):,} trading sessions from {dates[0].date()} to {dates[-1].date()}')
print('Price field: Yahoo Finance Close (not dividend-adjusted Adj Close).')
display(df.head())


# ===== Block 3: Preprocess Data =====
sequence_length = 60
train_end = int(len(data) * 0.8)
fit_end = int(train_end * 0.9)

# Fit the scaler only on training prices, never on validation or test prices.
scaler = MinMaxScaler(feature_range=(0, 1))
scaler.fit(data[:fit_end])
scaled_data = scaler.transform(data).astype(np.float32)


def create_sequences(series, target_start, target_end, sequence_length=60):
    indices = np.arange(max(target_start, sequence_length), target_end)
    X = np.stack([series[i - sequence_length:i] for i in indices])
    y = series[indices]
    return X, y, indices


X_train, y_train, train_indices = create_sequences(scaled_data, sequence_length, fit_end)
X_val, y_val, val_indices = create_sequences(scaled_data, fit_end, train_end)
X_test, y_test, test_indices = create_sequences(scaled_data, train_end, len(data))
test_dates = dates[test_indices]

assert X_train.shape[1:] == (60, 1)
assert train_indices[-1] < val_indices[0] < test_indices[0]
assert test_indices[0] == train_end
assert np.array_equal(X_test[0], scaled_data[train_end - 60:train_end])

display(pd.DataFrame([
    ['Training', dates[train_indices[0]].date(), dates[train_indices[-1]].date(), len(X_train)],
    ['Validation', dates[val_indices[0]].date(), dates[val_indices[-1]].date(), len(X_val)],
    ['Test', dates[test_indices[0]].date(), dates[test_indices[-1]].date(), len(X_test)]
], columns=['Split', 'First target date', 'Last target date', 'Sequences']))
print('X_train:', X_train.shape, 'y_train:', y_train.shape)
print('X_val:  ', X_val.shape, 'y_val:  ', y_val.shape)
print('X_test: ', X_test.shape, 'y_test: ', y_test.shape)
print('Training price range:', scaler.data_min_[0], 'to', scaler.data_max_[0])


# ===== Block 4: Build and Compile the LSTM Model =====
class StockModel(nn.Module):
    def __init__(self, recurrent='LSTM'):
        super().__init__()
        if recurrent == 'LSTM':
            layer = nn.LSTM
        elif recurrent == 'Simple RNN':
            layer = nn.RNN
        else:
            raise ValueError(recurrent)
        self.recurrent = layer(input_size=1, hidden_size=50,
                               num_layers=2, batch_first=True)
        self.dense = nn.Linear(50, 25)
        self.output = nn.Linear(25, 1)

    def forward(self, x):
        out, _ = self.recurrent(x)
        return self.output(self.dense(out[:, -1, :]))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


set_seed(42)
lstm = StockModel('LSTM').to(device)
criterion = nn.MSELoss()
learning_rate = 0.001
batch_size = 32
stock_epochs = 1 if FAST_RUN else 10
print(lstm)
print('Trainable parameters:', f'{count_parameters(lstm):,}')
print('Adam learning rate:', learning_rate, '| Loss: MSE')


# ===== Block 5: Train the Model =====
def make_loader(X, y, batch_size, shuffle=False):
    dataset = TensorDataset(torch.as_tensor(X), torch.as_tensor(y))
    generator = torch.Generator().manual_seed(42) if shuffle else None
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      generator=generator, pin_memory=device.type == 'cuda')


def stock_loss(model, loader):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            total += criterion(model(x), y).item() * len(x)
    return total / len(loader.dataset)


def train_stock(model):
    set_seed(42)
    train_loader = make_loader(X_train, y_train, batch_size, shuffle=True)
    val_loader = make_loader(X_val, y_val, batch_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = {'train': [], 'val': []}
    if device.type == 'cuda':
        torch.cuda.synchronize()
    start = time.perf_counter()
    for epoch in range(1, stock_epochs + 1):
        model.train()
        total = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(x)
        train_mse = total / len(train_loader.dataset)
        val_mse = stock_loss(model, val_loader)
        history['train'].append(train_mse)
        history['val'].append(val_mse)
        print(f'Epoch {epoch:02d}/{stock_epochs} | train MSE: {train_mse:.6f} '
              f'| val MSE: {val_mse:.6f}')
    if device.type == 'cuda':
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    print(f'Training time: {seconds:.2f} seconds')
    return history, seconds


lstm_history, lstm_seconds = train_stock(lstm)

plt.figure(figsize=(8, 4))
epochs_axis = range(1, stock_epochs + 1)
plt.plot(epochs_axis, lstm_history['train'], marker='o', label='Training')
plt.plot(epochs_axis, lstm_history['val'], marker='o', label='Validation')
plt.xlabel('Epoch')
plt.ylabel('Scaled MSE')
plt.title('LSTM Training and Validation Loss')
plt.legend()
plt.grid(alpha=0.25)
plt.savefig('lstm_training_loss.png', dpi=120, bbox_inches='tight')
plt.show()
plt.close()


# ===== Block 6: Evaluate and Visualize Predictions =====
def predict_scaled(model, X):
    model.eval()
    predictions = []
    with torch.no_grad():
        for x in torch.as_tensor(X).split(256):
            predictions.append(model(x.to(device)).cpu().numpy())
    return np.concatenate(predictions)


def price_metrics(actual, predicted):
    return {
        'MAE (USD)': mean_absolute_error(actual, predicted),
        'RMSE (USD)': np.sqrt(mean_squared_error(actual, predicted)),
        'R²': r2_score(actual, predicted),
        'MAPE (%)': 100 * np.mean(np.abs((actual - predicted) / actual))
    }


actual = scaler.inverse_transform(y_test).ravel()
lstm_predictions = scaler.inverse_transform(predict_scaled(lstm, X_test)).ravel()
# A persistence baseline predicts tomorrow's price as today's close.
naive_predictions = data[test_indices - 1].ravel()

display(pd.DataFrame([
    {'Model': 'LSTM', **price_metrics(actual, lstm_predictions)},
    {'Model': 'Previous close', **price_metrics(actual, naive_predictions)}
]).round(4))
print(f'Final training MSE: {lstm_history["train"][-1]:.6f}')
print(f'Final validation MSE: {lstm_history["val"][-1]:.6f}')
print(f'Test scaled MSE: {np.mean((predict_scaled(lstm, X_test) - y_test) ** 2):.6f}')

plt.figure(figsize=(12, 5))
plt.plot(test_dates, actual, label='Actual Close', color='tab:blue', linewidth=1.3)
plt.plot(test_dates, lstm_predictions, label='LSTM Prediction', color='tab:red', linewidth=1.2)
plt.title('GOOGL Stock Price Prediction - Held-out Test Set')
plt.xlabel('Trading date')
plt.ylabel('Close price (USD)')
plt.legend()
plt.grid(alpha=0.25)
plt.savefig('lstm_stock_predictions.png', dpi=120, bbox_inches='tight')
plt.show()
plt.close()

display(pd.DataFrame({'Date': test_dates[-5:], 'Actual close': actual[-5:],
                      'LSTM prediction': lstm_predictions[-5:]}).round(2))


# ===== Block 7: Predict Future Prices =====
last_sequence = scaled_data[-sequence_length:].reshape(1, sequence_length, 1)
next_day_price = scaler.inverse_transform(predict_scaled(lstm, last_sequence))[0, 0]

print(f'Last observed trading date: {dates[-1].date()}')
print(f'Last observed close: ${data[-1, 0]:.2f}')
print(f'LSTM prediction for the next trading session: ${next_day_price:.2f}')
print('Historical demonstration only: this is a one-step forecast after the dataset cutoff, '
      'not a current market prediction.')


# ===== Block 8: Task 1 - Compare it with Simple RNN =====
set_seed(42)
rnn = StockModel('Simple RNN').to(device)
print(rnn)
print('Trainable parameters:', f'{count_parameters(rnn):,}')
rnn_history, rnn_seconds = train_stock(rnn)
rnn_predictions = scaler.inverse_transform(predict_scaled(rnn, X_test)).ravel()

comparison = pd.DataFrame([
    {'Model': 'LSTM', 'Parameters': count_parameters(lstm),
     'Final train MSE': lstm_history['train'][-1], 'Final val MSE': lstm_history['val'][-1],
     'Training seconds': lstm_seconds, **price_metrics(actual, lstm_predictions)},
    {'Model': 'Simple RNN', 'Parameters': count_parameters(rnn),
     'Final train MSE': rnn_history['train'][-1], 'Final val MSE': rnn_history['val'][-1],
     'Training seconds': rnn_seconds, **price_metrics(actual, rnn_predictions)},
    {'Model': 'Previous close', 'Parameters': 0, 'Training seconds': 0,
     **price_metrics(actual, naive_predictions)}
])
display(comparison.round(4))
best = comparison.loc[comparison['RMSE (USD)'].idxmin(), 'Model']
print('Lowest test RMSE:', best)
rnn_next = scaler.inverse_transform(predict_scaled(rnn, last_sequence))[0, 0]
display(pd.DataFrame({'Model': ['LSTM', 'Simple RNN', 'Previous close'],
                      'Next-session estimate (USD)': [next_day_price, rnn_next, data[-1, 0]]}).round(2))

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for name, hist in [('LSTM', lstm_history), ('Simple RNN', rnn_history)]:
    ax[0].plot(epochs_axis, hist['train'], marker='o', label=name)
    ax[1].plot(epochs_axis, hist['val'], marker='o', label=name)
for axis, title in zip(ax, ['Training Loss', 'Validation Loss']):
    axis.set_title(title)
    axis.set_xlabel('Epoch')
    axis.set_ylabel('Scaled MSE')
    axis.legend()
    axis.grid(alpha=0.25)
fig.tight_layout()
plt.savefig('task1_rnn_lstm_losses.png', dpi=120, bbox_inches='tight')
plt.show()
plt.close()

plt.figure(figsize=(12, 5))
plt.plot(test_dates, actual, label='Actual Close', color='black', linewidth=1.4)
plt.plot(test_dates, lstm_predictions, label='LSTM', color='tab:blue')
plt.plot(test_dates, rnn_predictions, label='Simple RNN', color='tab:orange')
plt.title('Simple RNN vs LSTM - Identical Test Dates')
plt.xlabel('Trading date')
plt.ylabel('Close price (USD)')
plt.legend()
plt.grid(alpha=0.25)
plt.savefig('task1_rnn_lstm_predictions.png', dpi=120, bbox_inches='tight')
plt.show()
plt.close()

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for axis, metric in zip(ax, ['MAE (USD)', 'RMSE (USD)']):
    axis.bar(comparison['Model'], comparison[metric], color=['tab:blue', 'tab:orange', 'tab:gray'])
    axis.set_title(metric)
    axis.set_ylabel('USD (lower is better)')
    axis.tick_params(axis='x', labelrotation=12)
    axis.grid(axis='y', alpha=0.25)
fig.tight_layout()
plt.savefig('task1_rnn_lstm_errors.png', dpi=120, bbox_inches='tight')
plt.show()
plt.close()


# ===== Block 9: Task 2 - Make a model of LSTM for sentiment analysis =====
# IMDb has 25,000 training and 25,000 test reviews, already encoded as word ranks.
# The archive is from the Keras dataset repository; all model code is PyTorch.
dataset_dir = Path(os.environ.get('TUTORIAL15_DATA_DIR', '.tutorial15_data'))
dataset_dir.mkdir(parents=True, exist_ok=True)
base_url = 'https://storage.googleapis.com/tensorflow/tf-keras-datasets/'


def download_checked(filename, expected_sha256):
    path = dataset_dir / filename
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected_sha256:
        return path
    temporary = path.with_suffix(path.suffix + '.part')
    for attempt in range(3):
        try:
            with urllib.request.urlopen(base_url + filename, timeout=90) as source:
                temporary.write_bytes(source.read())
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected_sha256:
                raise ValueError(f'Checksum mismatch: {filename}')
            temporary.replace(path)
            return path
        except Exception as exc:
            temporary.unlink(missing_ok=True)
            if attempt == 2:
                raise RuntimeError(f'Could not download {filename}') from exc
            time.sleep(2 ** attempt)


imdb_file = download_checked('imdb.npz',
    '69664113be75683a8fe16e3ed0ab59fda8886cb3cd7ada244f7d9544e4676b9f')
# The published checksum is verified before opening the object-array archive.
with np.load(imdb_file, allow_pickle=True) as archive:
    raw_train, labels_train = archive['x_train'], archive['y_train']
    raw_test, labels_test = archive['x_test'], archive['y_test']

vocab_size = 10000
max_len = 160
PAD, START, OOV = 0, 1, 2


def encode_ranked_reviews(reviews):
    X = np.zeros((len(reviews), max_len), dtype=np.int64)
    for i, review in enumerate(reviews):
        tokens = [START] + [int(w) + 3 if int(w) + 3 < vocab_size else OOV for w in review]
        tokens = tokens[:max_len]
        X[i, :len(tokens)] = tokens
    return X


train_ids, val_ids = train_test_split(np.arange(len(raw_train)), test_size=0.2,
                                       stratify=labels_train, random_state=42)
test_ids = np.arange(len(raw_test))


def stratified_subset(ids, labels, size):
    selected, _ = train_test_split(ids, train_size=size,
                                   stratify=labels[ids], random_state=42)
    return selected


if FAST_RUN:
    train_ids = stratified_subset(train_ids, labels_train, 512)
    val_ids = stratified_subset(val_ids, labels_train, 128)
    test_ids = stratified_subset(test_ids, labels_test, 256)

sx_train, sy_train = encode_ranked_reviews(raw_train[train_ids]), labels_train[train_ids].astype(np.float32)
sx_val, sy_val = encode_ranked_reviews(raw_train[val_ids]), labels_train[val_ids].astype(np.float32)
sx_test, sy_test = encode_ranked_reviews(raw_test[test_ids]), labels_test[test_ids].astype(np.float32)
assert not set(train_ids).intersection(val_ids)

display(pd.DataFrame([
    ['Train', len(sy_train), int((sy_train == 0).sum()), int((sy_train == 1).sum())],
    ['Validation', len(sy_val), int((sy_val == 0).sum()), int((sy_val == 1).sum())],
    ['Test', len(sy_test), int((sy_test == 0).sum()), int((sy_test == 1).sum())]
], columns=['Split', 'Reviews', 'Negative', 'Positive']))
print('Vocabulary size:', vocab_size, '| Maximum sequence length:', max_len)


class SentimentLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 64, padding_idx=PAD)
        self.lstm = nn.LSTM(64, 64, batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        out, _ = self.lstm(self.embedding(x))
        # Use the hidden state after the last real token, not the padding.
        lengths = (x != PAD).sum(dim=1).clamp(min=1)
        last = out[torch.arange(x.size(0), device=x.device), lengths - 1]
        return self.output(self.dropout(last)).squeeze(1)


set_seed(42)
sentiment = SentimentLSTM().to(device)
sentiment_criterion = nn.BCEWithLogitsLoss()
sentiment_optimizer = torch.optim.Adam(sentiment.parameters(), lr=0.001)
sentiment_epochs = 1 if FAST_RUN else 5
sentiment_batch_size = 128
s_train_loader = make_loader(sx_train, sy_train, sentiment_batch_size, shuffle=True)
s_val_loader = make_loader(sx_val, sy_val, sentiment_batch_size)
s_test_loader = make_loader(sx_test, sy_test, sentiment_batch_size)
print(sentiment)
print('Trainable parameters:', f'{count_parameters(sentiment):,}')


def sentiment_pass(model, loader, training=False):
    model.train(training)
    total_loss, total_correct = 0.0, 0
    probabilities, labels = [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if training:
                sentiment_optimizer.zero_grad()
            logits = model(x)
            loss = sentiment_criterion(logits, y)
            if training:
                loss.backward()
                sentiment_optimizer.step()
            probs = torch.sigmoid(logits.detach())
            total_loss += loss.item() * len(x)
            total_correct += ((probs >= 0.5) == (y >= 0.5)).sum().item()
            if not training:
                probabilities.extend(probs.cpu().numpy())
                labels.extend(y.cpu().numpy())
    n = len(loader.dataset)
    return total_loss / n, total_correct / n, np.array(probabilities), np.array(labels)


s_history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
best_val_loss, best_state, best_epoch = float('inf'), None, None
if device.type == 'cuda':
    torch.cuda.synchronize()
start = time.perf_counter()
for epoch in range(1, sentiment_epochs + 1):
    tr_loss, tr_acc, _, _ = sentiment_pass(sentiment, s_train_loader, training=True)
    va_loss, va_acc, _, _ = sentiment_pass(sentiment, s_val_loader)
    for key, value in [('train_loss', tr_loss), ('val_loss', va_loss),
                       ('train_acc', tr_acc), ('val_acc', va_acc)]:
        s_history[key].append(value)
    if va_loss < best_val_loss:
        best_val_loss, best_epoch = va_loss, epoch
        best_state = {key: value.detach().cpu().clone()
                      for key, value in sentiment.state_dict().items()}
    print(f'Epoch {epoch:02d}/{sentiment_epochs} | loss: {tr_loss:.4f} '
          f'| acc: {tr_acc:.2%} | val loss: {va_loss:.4f} | val acc: {va_acc:.2%}')

if device.type == 'cuda':
    torch.cuda.synchronize()
sentiment_seconds = time.perf_counter() - start
sentiment.load_state_dict(best_state)
test_loss, test_acc, probabilities, labels = sentiment_pass(sentiment, s_test_loader)
predicted_labels = (probabilities >= 0.5).astype(int)
precision, recall, f1, _ = precision_recall_fscore_support(
    labels, predicted_labels, average='binary', zero_division=0)
print(f'Best validation epoch: {best_epoch} | Training time: {sentiment_seconds:.2f} seconds')
display(pd.DataFrame([{
    'Parameters': count_parameters(sentiment), 'Test loss': test_loss,
    'Accuracy (%)': 100 * accuracy_score(labels, predicted_labels),
    'Precision (%)': 100 * precision, 'Recall (%)': 100 * recall, 'F1 (%)': 100 * f1,
    'Training seconds': sentiment_seconds
}]).round(4))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
e = range(1, sentiment_epochs + 1)
ax[0].plot(e, s_history['train_loss'], marker='o', label='Training')
ax[0].plot(e, s_history['val_loss'], marker='o', label='Validation')
ax[0].set_title('Binary Cross-Entropy Loss')
ax[0].set_ylabel('Loss')
ax[1].plot(e, np.array(s_history['train_acc']) * 100, marker='o', label='Training')
ax[1].plot(e, np.array(s_history['val_acc']) * 100, marker='o', label='Validation')
ax[1].set_title('Sentiment Classification Accuracy')
ax[1].set_ylabel('Accuracy (%)')
for axis in ax:
    axis.set_xlabel('Epoch')
    axis.legend()
    axis.grid(alpha=0.25)
fig.tight_layout()
plt.savefig('task2_sentiment_training.png', dpi=120, bbox_inches='tight')
plt.show()
plt.close()

cm = confusion_matrix(labels, predicted_labels, labels=[0, 1])
fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(cm, cmap='Blues')
for i in range(2):
    for j in range(2):
        ax.text(j, i, f'{cm[i, j]:,}', ha='center', va='center',
                color='white' if cm[i, j] > cm.max() / 2 else 'black')
ax.set_xticks([0, 1], ['Negative', 'Positive'])
ax.set_yticks([0, 1], ['Negative', 'Positive'])
ax.set_xlabel('Predicted sentiment')
ax.set_ylabel('True sentiment')
ax.set_title('IMDb Test Confusion Matrix')
fig.colorbar(im, ax=ax)
fig.tight_layout()
plt.savefig('task2_sentiment_confusion_matrix.png', dpi=120, bbox_inches='tight')
plt.show()
plt.close()

word_index_file = download_checked('imdb_word_index.json',
    '027313fe9a320280f3bf0fac5baf58c4a683cf39a7ed9c3d3d3912bde4284cf6')
word_index = json.loads(word_index_file.read_text())


def encode_text(text):
    words = re.findall(r"[a-z0-9']+", text.lower())
    ranks = [word_index.get(word, vocab_size) for word in words]
    return encode_ranked_reviews([ranks])[0]


sample_reviews = [
    'The movie was wonderful and the acting was excellent. I loved the story.',
    'A boring and disappointing film. The plot was terrible and the acting was awful.',
    'The story was slow at first but the ending was good.',
    'The actors were good but the film was dull and predictable.'
]
sample_x = np.stack([encode_text(review) for review in sample_reviews])
sentiment.eval()
with torch.no_grad():
    sample_probs = torch.sigmoid(sentiment(torch.as_tensor(sample_x, device=device))).cpu().numpy()
display(pd.DataFrame({
    'Example review': sample_reviews,
    'Predicted sentiment': np.where(sample_probs >= 0.5, 'Positive', 'Negative'),
    'P(positive)': sample_probs.round(4)
}))
print('All tutorial sections and tasks completed.')
