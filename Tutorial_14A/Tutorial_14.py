# ===== Block 1: Import libraries =====
import re
import time
import random
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, precision_recall_fscore_support

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(42)
print('Device:', device)


# ===== Block 2: Prepare the dataset =====
# Sample data
sentences = [
    "Barack Obama was born in Hawaii",
    "Google is based in Mountain View"
]

# One label per word. Two corrections to the tutorial's labels:
# - the first sentence had 7 labels for 6 words (an extra "O", probably for the full stop, which the
#   tokenizer removes). Keras' pad_sequences then cut the first label, so every label moved one word.
# - "View" (part of Mountain View) was labelled "O" instead of "LOCATION".
labels = [
    ["PERSON", "PERSON", "O", "O", "O", "LOCATION"],          # Labels for the first sentence
    ["ORGANIZATION", "O", "O", "O", "LOCATION", "LOCATION"]   # Labels for the second sentence
]


class Tokenizer:
    # Converts words into integers, like Keras' Tokenizer: 0 is kept for padding, and unknown words get
    # the index of the OOV ("out of vocabulary") token instead of being dropped from the sentence.
    def __init__(self, lower=True, oov_token='<OOV>'):
        self.lower = lower
        self.oov_token = oov_token
        self.word_index = {}

    def split(self, text):
        return re.findall(r"[A-Za-z0-9']+", text.lower() if self.lower else text)

    def fit_on_texts(self, texts):
        counts = Counter(w for t in texts for w in self.split(t))
        words = [self.oov_token] + [w for w, _ in counts.most_common()]
        self.word_index = {w: i + 1 for i, w in enumerate(words)}

    def texts_to_sequences(self, texts):
        oov = self.word_index[self.oov_token]
        return [[self.word_index.get(w, oov) for w in self.split(t)] for t in texts]


def pad_sequences(sequences, maxlen=None, value=0):
    # Padding (and cutting) at the end of the sentence, so the words always keep their positions
    maxlen = maxlen or max(len(s) for s in sequences)
    return np.array([list(s[:maxlen]) + [value] * (maxlen - len(s[:maxlen])) for s in sequences])


# Check that every word has exactly one label
tokenizer_check = Tokenizer()
for s, l in zip(sentences, labels):
    assert len(tokenizer_check.split(s)) == len(l), (s, l)

# Tokenizing the sentences (converting words into integers)
tokenizer = Tokenizer(lower=True)
tokenizer.fit_on_texts(sentences)
X = tokenizer.texts_to_sequences(sentences)

# Padding the sequences to have the same length
X = pad_sequences(X)

# Encode the labels
label_encoder = LabelEncoder()
label_encoder.fit(["O", "PERSON", "LOCATION", "ORGANIZATION"])

# Convert labels to numerical values (LabelEncoder sorts the classes alphabetically)
y = [label_encoder.transform(label) for label in labels]

# Pad the labels so that they match the shape of the input sequences (X).
# Padded positions get the label -100, which the loss and accuracy ignore.
PAD_LABEL = -100
y = pad_sequences(y, maxlen=X.shape[1], value=PAD_LABEL)

print('Word index:', tokenizer.word_index)
print('Label encoding:', dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_))))
print('X =', X.tolist())
print('y =', y.tolist())
for s, xs, ys in zip(sentences, X, y):
    print(' | '.join(f'{w}={label_encoder.classes_[t]}' for w, t in zip(tokenizer.split(s), ys)))


# ===== Block 3: Build the RNN model =====
class RNNTagger(nn.Module):
    def __init__(self, vocab_size, num_classes, embedding_dim=50, units=50, dropout=0.1):
        super().__init__()
        # Embedding layer: convert words into dense vectors
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        # Simple RNN layer (tanh), returning its output at every time step (return_sequences=True)
        self.rnn = nn.RNN(embedding_dim, units, batch_first=True)
        # Dropout to avoid overfitting
        self.dropout = nn.Dropout(dropout)
        # Dense layer applied at every time step (TimeDistributed): one score per class for every word.
        # The softmax is applied in the loss (cross-entropy) and when predicting.
        self.classifier = nn.Linear(units, num_classes)

    def forward(self, x):
        out, _ = self.rnn(self.embedding(x))  # (batch, words, units)
        return self.classifier(self.dropout(out))  # (batch, words, classes)


def summary(model):
    print(f"{'Layer':12} {'Parameters':>11}")
    for name, module in model.named_children():
        print(f"{name:12} {sum(p.numel() for p in module.parameters()):11,}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")


# Model definition
set_seed(42)
model = RNNTagger(vocab_size=len(tokenizer.word_index) + 1, num_classes=len(label_encoder.classes_),
                  embedding_dim=50, units=50).to(device)
print(model)
summary(model)


# ===== Block 4: Train the model =====
def token_accuracy(logits, targets):
    mask = targets != PAD_LABEL
    return ((logits.argmax(-1) == targets) & mask).sum().item(), mask.sum().item()


def train_model(model, X, y, epochs=3, batch_size=2, lr=1e-3, X_val=None, y_val=None, verbose=True):
    # Adam ('adam' in Keras, learning rate 0.001) and sparse categorical cross-entropy
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    X, y = torch.tensor(X, dtype=torch.long), torch.tensor(y, dtype=torch.long)
    history = {'loss': [], 'accuracy': [], 'val_accuracy': [], 'val_f1': []}
    start = time.time()
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(X))
        total_loss, correct, count = 0.0, 0, 0
        for k in range(0, len(X), batch_size):
            idx = order[k:k + batch_size]
            xb, yb = X[idx].to(device), y[idx].to(device)
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1), ignore_index=PAD_LABEL)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            c, n = token_accuracy(logits, yb)
            total_loss += loss.item() * n
            correct += c
            count += n
        history['loss'].append(total_loss / count)
        history['accuracy'].append(correct / count)
        msg = f"Epoch {epoch + 1}/{epochs} - loss: {history['loss'][-1]:.4f} - accuracy: {history['accuracy'][-1]:.4f}"
        if X_val is not None:
            scores = evaluate(model, X_val, y_val)
            history['val_accuracy'].append(scores['accuracy'])
            history['val_f1'].append(scores['entity_f1'])
            msg += f" - val_accuracy: {scores['accuracy']:.4f} - val_entity_F1: {scores['entity_f1']:.4f}"
        if verbose:
            print(msg)
    history['time'] = time.time() - start
    return history


def evaluate(model, X, y):
    # Accuracy over all real words, and F1 score of the entity classes (PERSON, LOCATION, ORGANIZATION)
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.long, device=device)).cpu()
    targets = torch.tensor(y)
    mask = targets != PAD_LABEL
    pred, true = logits.argmax(-1)[mask].numpy(), targets[mask].numpy()
    entity_ids = [i for i, c in enumerate(label_encoder.classes_) if c != 'O']
    p, r, f1, _ = precision_recall_fscore_support(true, pred, labels=entity_ids, average='macro', zero_division=0)
    return {'accuracy': float((pred == true).mean()), 'entity_f1': float(f1), 'entity_precision': float(p),
            'entity_recall': float(r), 'pred': pred, 'true': true}


# Train the model
history = train_model(model, X, y, epochs=3, batch_size=2)


# ===== Block 5: Test the model with a new sentence =====
def predict_sentences(model, tokenizer, sentences, maxlen):
    # Predict the label of every word; returns the words, their labels and the class probabilities
    seq = pad_sequences(tokenizer.texts_to_sequences(sentences), maxlen=maxlen)
    model.eval()
    with torch.no_grad():
        probs = F.softmax(model(torch.tensor(seq, dtype=torch.long, device=device)), dim=-1).cpu().numpy()
    results = []
    for s, p in zip(sentences, probs):
        words = tokenizer.split(s)[:maxlen]
        results.append((words, label_encoder.inverse_transform(p[:len(words)].argmax(-1)), p[:len(words)]))
    return results


def plot_probabilities(words, probs, title):
    plt.figure(figsize=(1.3 * len(words) + 2, 3.2))
    plt.imshow(probs.T, cmap='Blues', vmin=0, vmax=1, aspect='auto')
    for i in range(len(words)):
        for j in range(probs.shape[1]):
            plt.text(i, j, f'{probs[i, j]:.2f}', ha='center', va='center',
                     color='white' if probs[i, j] > 0.6 else 'black', fontsize=9)
    plt.xticks(range(len(words)), words)
    plt.yticks(range(probs.shape[1]), label_encoder.classes_)
    plt.colorbar(label='Probability')
    plt.title(title)
    plt.tight_layout()
    plt.show()


# Test with a new sentence ("went" and "to" are not in the training data: they become the OOV token)
test_sentence = ["Barack Obama went to Hawaii"]
print('Test sequence:', tokenizer.texts_to_sequences(test_sentence))

# Predicting the NER labels for the test sentence
words, decoded_predictions, probs = predict_sentences(model, tokenizer, test_sentence, maxlen=X.shape[1])[0]

# Display results
for word, label in zip(words, decoded_predictions):
    print(f"Word: {word} - Predicted Label: {label}")

plot_probabilities(words, probs, 'Tutorial model (3 epochs): probability of each label for every word')

# The tutorial trains for only 3 epochs on 2 sentences (3 weight updates). The same model trained for 100 epochs:
set_seed(42)
model_100 = RNNTagger(len(tokenizer.word_index) + 1, len(label_encoder.classes_)).to(device)
history_100 = train_model(model_100, X, y, epochs=100, batch_size=2, verbose=False)
print(f"\nAfter 100 epochs - loss: {history_100['loss'][-1]:.4f} - accuracy: {history_100['accuracy'][-1]:.4f}")
words, decoded_predictions, probs = predict_sentences(model_100, tokenizer, test_sentence, maxlen=X.shape[1])[0]
for word, label in zip(words, decoded_predictions):
    print(f"Word: {word} - Predicted Label: {label}")
plot_probabilities(words, probs, 'Same model after 100 epochs')


# ===== Block 6: Task 1 - Make your own dataset =====
# Entities are written as [words](LABEL); all other words are "O"
train_data = [
    "[Nikola Tesla](PERSON) was born in [Smiljan](LOCATION)",
    "[Elon Musk](PERSON) founded [SpaceX](ORGANIZATION) in [California](LOCATION)",
    "[Marie Curie](PERSON) worked in [Paris](LOCATION)",
    "[Toyota](ORGANIZATION) builds cars in [Japan](LOCATION)",
    "[Abdus Salam](PERSON) was born in [Jhang](LOCATION)",
    "[NUST](ORGANIZATION) is located in [Islamabad](LOCATION)",
    "[Ali Raza](PERSON) is an engineer at [Siemens](ORGANIZATION)",
    "[Ayesha Khan](PERSON) lives in [Lahore](LOCATION)",
    "[General Electric](ORGANIZATION) makes turbines in [Boston](LOCATION)",
    "[Henry Ford](PERSON) started [Ford](ORGANIZATION) in [Detroit](LOCATION)",
    "[Isaac Newton](PERSON) studied in [England](LOCATION)",
    "[Google](ORGANIZATION) opened an office in [Karachi](LOCATION)",
    "[Sara Ahmed](PERSON) joined [Toyota](ORGANIZATION) last year",
    "the meeting was held in [Peshawar](LOCATION)",
    "[Bilal Hassan](PERSON) visited [Tokyo](LOCATION) with [Usman Ali](PERSON)",
    "[Microsoft](ORGANIZATION) hired [Fatima Noor](PERSON)",
    "[James Watt](PERSON) improved the steam engine in [Scotland](LOCATION)",
    "[Boeing](ORGANIZATION) designs aircraft in [Seattle](LOCATION)",
    "[Hamza Malik](PERSON) works for [Boeing](ORGANIZATION)",
    "[Rolls Royce](ORGANIZATION) tests engines in [Derby](LOCATION)",
    "the conference in [Islamabad](LOCATION) was organized by [NUST](ORGANIZATION)",
    "[Zainab Iqbal](PERSON) moved from [Multan](LOCATION) to [Dubai](LOCATION)",
    "[Tesla](ORGANIZATION) produces batteries in [Nevada](LOCATION)",
    "[Rudolf Diesel](PERSON) invented the diesel engine in [Germany](LOCATION)",
    "[Honda](ORGANIZATION) has a factory in [Lahore](LOCATION)",
    "[Omar Farooq](PERSON) is a student at [NUST](ORGANIZATION)",
    "[Orville Wright](PERSON) flew the first plane in [Kitty Hawk](LOCATION)",
    "[Siemens](ORGANIZATION) is based in [Munich](LOCATION)",
    "[Hina Shah](PERSON) teaches at [LUMS](ORGANIZATION) in [Lahore](LOCATION)",
    "[Amazon](ORGANIZATION) delivers packages in [London](LOCATION)",
    "[Ahmed Raza](PERSON) and [Sana Tariq](PERSON) went to [Quetta](LOCATION)",
    "[Airbus](ORGANIZATION) builds planes in [Toulouse](LOCATION)",
    "[Thomas Edison](PERSON) worked in [New Jersey](LOCATION)",
    "[Samsung](ORGANIZATION) sells phones in [Pakistan](LOCATION)",
    "[Danish Ali](PERSON) is the manager of [Suzuki](ORGANIZATION)",
    "the engineers from [Siemens](ORGANIZATION) arrived in [Karachi](LOCATION)",
    "[Kamran Saeed](PERSON) repaired the pump in [Faisalabad](LOCATION)",
    "[Intel](ORGANIZATION) makes chips in [Arizona](LOCATION)",
    "[Mariam Aslam](PERSON) was born in [Rawalpindi](LOCATION)",
    "[Apple](ORGANIZATION) is based in [Cupertino](LOCATION)",
]

# Test sentences: known entities in new sentences, and some entities the model has never seen
test_data = [
    "[Ayesha Khan](PERSON) works at [Google](ORGANIZATION) in [Islamabad](LOCATION)",
    "[Henry Ford](PERSON) was born in [Michigan](LOCATION)",
    "[Siemens](ORGANIZATION) opened an office in [Lahore](LOCATION)",
    "[Bilal Hassan](PERSON) is a student at [LUMS](ORGANIZATION)",
    "[Boeing](ORGANIZATION) hired [Zainab Iqbal](PERSON)",
    "[Usman Ali](PERSON) moved from [Karachi](LOCATION) to [London](LOCATION)",
    "[Nikola Tesla](PERSON) worked in [New York](LOCATION)",
    "[Tesla](ORGANIZATION) is based in [Texas](LOCATION)",
    "[Imran Qureshi](PERSON) lives in [Hyderabad](LOCATION)",
    "[Toyota](ORGANIZATION) designs engines in [Japan](LOCATION)",
    "[Fatima Noor](PERSON) joined [Honda](ORGANIZATION) last year",
    "the meeting was organized by [Microsoft](ORGANIZATION) in [Dubai](LOCATION)",
    "[Rudolf Diesel](PERSON) studied in [Munich](LOCATION)",
    "[Nestle](ORGANIZATION) has a factory in [Sheikhupura](LOCATION)",
    "[Sara Ahmed](PERSON) visited [Paris](LOCATION) with [Hamza Malik](PERSON)",
    "[Airbus](ORGANIZATION) tests planes in [Hamburg](LOCATION)",
]


def parse(line, splitter):
    # "[Henry Ford](PERSON) was born in [Michigan](LOCATION)" -> sentence text + one label per word
    words, tags = [], []
    for m in re.finditer(r"\[([^\]]+)\]\((\w+)\)|(\S+)", line):
        if m.group(1):
            for w in splitter.split(m.group(1)):
                words.append(w)
                tags.append(m.group(2))
        else:
            for w in splitter.split(m.group(3)):
                words.append(w)
                tags.append('O')
    return ' '.join(words), tags


splitter = Tokenizer()
train_sentences, train_labels = zip(*[parse(line, splitter) for line in train_data])
test_sentences, test_labels = zip(*[parse(line, splitter) for line in test_data])

my_tokenizer = Tokenizer(lower=True)
my_tokenizer.fit_on_texts(train_sentences)  # only the training sentences
MAXLEN = max(len(splitter.split(s)) for s in train_sentences + test_sentences)
X_train = pad_sequences(my_tokenizer.texts_to_sequences(train_sentences), maxlen=MAXLEN)
y_train = pad_sequences([label_encoder.transform(l) for l in train_labels], maxlen=MAXLEN, value=PAD_LABEL)
X_test = pad_sequences(my_tokenizer.texts_to_sequences(test_sentences), maxlen=MAXLEN)
y_test = pad_sequences([label_encoder.transform(l) for l in test_labels], maxlen=MAXLEN, value=PAD_LABEL)

all_train = [t for l in train_labels for t in l]
all_test = [t for l in test_labels for t in l]
oov = my_tokenizer.word_index[my_tokenizer.oov_token]
unseen = sorted({w for s in test_sentences for w in splitter.split(s) if w not in my_tokenizer.word_index})
print(f'Training: {len(train_sentences)} sentences, {len(all_train)} words | Test: {len(test_sentences)} sentences, {len(all_test)} words')
print(f'Vocabulary: {len(my_tokenizer.word_index)} words (including <OOV>) | sentence length: {MAXLEN}')
print(f"{'Label':14} {'Train':>6} {'Test':>6}")
for c in label_encoder.classes_:
    print(f"{c:14} {all_train.count(c):6} {all_test.count(c):6}")
print('Test words never seen in training (they become <OOV>):', unseen)


# ===== Block 7: Task 1 - Train and test the model on the dataset =====
BASE = {'units': 50, 'epochs': 30, 'lr': 1e-3}  # the tutorial's units, learning rate and batch size; more epochs

set_seed(42)
my_model = RNNTagger(len(my_tokenizer.word_index) + 1, len(label_encoder.classes_), units=BASE['units']).to(device)
summary(my_model)
my_history = train_model(my_model, X_train, y_train, epochs=BASE['epochs'], batch_size=2, lr=BASE['lr'],
                         X_val=X_test, y_val=y_test, verbose=False)
for e in [0, 4, 9, 19, 29]:
    print(f"Epoch {e + 1}/{BASE['epochs']} - loss: {my_history['loss'][e]:.4f} - accuracy: {my_history['accuracy'][e]:.4f}"
          f" - test accuracy: {my_history['val_accuracy'][e]:.4f} - test entity F1: {my_history['val_f1'][e]:.4f}")

scores = evaluate(my_model, X_test, y_test)
print(f"\nTest accuracy: {scores['accuracy']:.4f} | entity precision: {scores['entity_precision']:.4f} | "
      f"entity recall: {scores['entity_recall']:.4f} | entity F1: {scores['entity_f1']:.4f}\n")
print(classification_report(scores['true'], scores['pred'], labels=range(len(label_encoder.classes_)),
                            target_names=label_encoder.classes_, digits=3, zero_division=0))

# Words that were wrong, and whether they were known to the model
predictions = predict_sentences(my_model, my_tokenizer, test_sentences, MAXLEN)
errors = [(w, t, p, 'unseen' if w not in my_tokenizer.word_index else 'seen')
          for (words, preds, _), tags in zip(predictions, test_labels) for w, t, p in zip(words, tags, preds) if t != p]
print(f'{len(errors)} wrong words out of {len(all_test)}:')
for w, t, p, s in errors:
    print(f'  {w:12} true: {t:13} predicted: {p:13} ({s} word)')


# ===== Block 8: Task 1 - Visualize the results =====
TAG_COLORS = {'PERSON': '#9ecae1', 'LOCATION': '#a1d99b', 'ORGANIZATION': '#fdd0a2', 'O': '#f0f0f0'}


def draw_tagged(ax, y, words, tags, wrong=None):
    x = 0
    for k, (w, t) in enumerate(zip(words, tags)):
        edge = 'red' if wrong is not None and wrong[k] else 'none'
        ax.text(x, y, w, family='monospace', fontsize=10, va='center',
                bbox=dict(boxstyle='round,pad=0.25', facecolor=TAG_COLORS[t], edgecolor=edge, linewidth=2))
        x += len(w) + 2


def show_predictions(model, tokenizer, sentences, labels, title):
    preds = predict_sentences(model, tokenizer, sentences, MAXLEN)
    width = max(sum(len(w) + 2 for w in words) for words, _, _ in preds)
    fig, ax = plt.subplots(figsize=(max(10, 0.095 * width + 2), 0.75 * len(sentences) + 1))
    for k, ((words, p, _), tags) in enumerate(zip(preds, labels)):
        y = -k
        ax.text(-1, y, 'True' if k == 0 else '', ha='right', va='center', fontsize=9)
        draw_tagged(ax, y + 0.18, words, tags)
        draw_tagged(ax, y - 0.18, words, p, wrong=[a != b for a, b in zip(tags, p)])
    ax.set_xlim(-1, width)
    ax.set_ylim(-len(sentences) + 0.4, 0.6)
    ax.axis('off')
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, label=t) for t, c in TAG_COLORS.items()]
    handles.append(plt.Rectangle((0, 0), 1, 1, facecolor='white', edgecolor='red', linewidth=2, label='wrong'))
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=5, frameon=False)
    ax.set_title(title + '\n(top line of each pair: true labels, bottom line: predicted labels)')
    plt.tight_layout()
    plt.show()


show_predictions(my_model, my_tokenizer, test_sentences, test_labels, 'Test sentences: true and predicted labels')

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(range(1, BASE['epochs'] + 1), my_history['loss'])
plt.title('Training loss')
plt.xlabel('Epoch')
plt.grid()
plt.subplot(1, 2, 2)
plt.plot(range(1, BASE['epochs'] + 1), my_history['accuracy'], label='Training accuracy')
plt.plot(range(1, BASE['epochs'] + 1), my_history['val_accuracy'], label='Test accuracy')
plt.plot(range(1, BASE['epochs'] + 1), my_history['val_f1'], label='Test entity F1')
plt.title('Accuracy and F1')
plt.xlabel('Epoch')
plt.ylim(0, 1.02)
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

words, _, probs = predict_sentences(my_model, my_tokenizer, [test_sentences[8]], MAXLEN)[0]
plot_probabilities(words, probs, f'"{test_sentences[8]}": probability of each label (Imran, Qureshi, Hyderabad are unseen words)')


# ===== Block 9: Task 2 - Change the number of units, epochs and learning rate =====
experiments = {
    'units': [5, 20, 50, 100, 200],
    'epochs': [3, 10, 30, 100],
    'lr': [1e-4, 1e-3, 1e-2, 1e-1],
}
results = {}
for param, values in experiments.items():
    for v in values:
        cfg = dict(BASE, **{param: v})  # change one setting at a time, keep the others at the base values
        set_seed(42)
        m = RNNTagger(len(my_tokenizer.word_index) + 1, len(label_encoder.classes_), units=cfg['units']).to(device)
        h = train_model(m, X_train, y_train, epochs=cfg['epochs'], batch_size=2, lr=cfg['lr'],
                        X_val=X_test, y_val=y_test, verbose=False)
        s = evaluate(m, X_test, y_test)
        results[(param, v)] = {'cfg': cfg, 'params': sum(p.numel() for p in m.parameters()), 'history': h,
                               'train_acc': h['accuracy'][-1], 'train_loss': h['loss'][-1], **s}

for param, values in experiments.items():
    print(f"\nChanging {param} (others: {', '.join(f'{k}={v:g}' for k, v in BASE.items() if k != param)})")
    print(f"{param:>8} {'Parameters':>11} {'Train loss':>11} {'Train acc':>10} {'Test acc':>9} {'Entity F1':>10} {'Time (s)':>9}")
    for v in values:
        r = results[(param, v)]
        print(f"{v:8g} {r['params']:11,} {r['train_loss']:11.4f} {r['train_acc']:10.4f} {r['accuracy']:9.4f} "
              f"{r['entity_f1']:10.4f} {r['history']['time']:9.1f}")


# ===== Block 10: Task 2 - Visualize the results =====
fig, axes = plt.subplots(2, 3, figsize=(17, 9))
titles = {'units': 'Number of RNN units', 'epochs': 'Number of epochs', 'lr': 'Learning rate'}
for c, (param, values) in enumerate(experiments.items()):
    # top: training loss per epoch for every value
    for v in values:
        h = results[(param, v)]['history']
        axes[0, c].plot(range(1, len(h['loss']) + 1), h['loss'], label=f'{param} = {v:g}')
    axes[0, c].set_title(f'{titles[param]}: training loss')
    axes[0, c].set_xlabel('Epoch')
    axes[0, c].set_yscale('log')
    axes[0, c].legend(fontsize=8)
    axes[0, c].grid()
    # bottom: final test accuracy and entity F1
    xs = np.arange(len(values))
    axes[1, c].bar(xs - 0.2, [results[(param, v)]['accuracy'] for v in values], width=0.4, label='Test accuracy')
    axes[1, c].bar(xs + 0.2, [results[(param, v)]['entity_f1'] for v in values], width=0.4, label='Test entity F1')
    for i, v in enumerate(values):
        axes[1, c].text(i + 0.2, results[(param, v)]['entity_f1'] + 0.01, f"{results[(param, v)]['entity_f1']:.2f}",
                        ha='center', fontsize=8)
    axes[1, c].set_xticks(xs, [f'{v:g}' for v in values])
    axes[1, c].set_title(f'{titles[param]}: test results')
    axes[1, c].set_xlabel(param)
    axes[1, c].set_ylim(0, 1.05)
    axes[1, c].legend(fontsize=8, loc='lower right')
    axes[1, c].grid(axis='y')
plt.tight_layout()
plt.show()

best_key = max(results, key=lambda k: (results[k]['entity_f1'], results[k]['accuracy']))
best = results[best_key]
print('Best setting:', ', '.join(f'{k}={v:g}' for k, v in best['cfg'].items()),
      f"| test accuracy {best['accuracy']:.4f} | entity F1 {best['entity_f1']:.4f}")
