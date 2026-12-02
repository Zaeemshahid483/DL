# ===== Block 1: Import libraries =====
import re
import math
import time
import random
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from IPython.display import display

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(42)
print('Device:', device)


# ===== Block 2: Prepare data =====
# Sample English and Urdu data (you would load a full dataset here)
english_sentences = [
    "Hello, how are you?",
    "I am fine, thank you!",
    "What is your name?",
    "I love programming."
]

urdu_sentences = [
    "ہیلو، آپ کیسے ہیں؟",
    "میں ٹھیک ہوں، شکریہ",
    "آپ کا نام کیا ہے؟",
    "مجھے پروگرامنگ پسند ہے۔"
]

PAD, OOV, START, END = '<pad>', '<OOV>', '<start>', '<end>'


class Tokenizer:
    # Words and punctuation become separate tokens, so "programming." and "programming" are the same word
    # (the tutorial's filters='' kept the punctuation attached to the words).
    # Index 0 = padding, 1 = unknown word, 2 = start of sentence, 3 = end of sentence.
    def __init__(self, pattern, lower=False):
        self.pattern = re.compile(pattern)
        self.lower = lower
        self.word_index = {PAD: 0, OOV: 1, START: 2, END: 3}

    def split(self, text):
        return self.pattern.findall(text.lower() if self.lower else text)

    def fit_on_texts(self, texts):
        for word, _ in Counter(w for t in texts for w in self.split(t)).most_common():
            self.word_index.setdefault(word, len(self.word_index))
        self.index_word = {i: w for w, i in self.word_index.items()}

    def texts_to_sequences(self, texts):
        return [[self.word_index.get(w, 1) for w in self.split(t)] for t in texts]


def pad_sequences(sequences, maxlen, value=0):
    return np.array([list(s[:maxlen]) + [value] * (maxlen - len(s[:maxlen])) for s in sequences])


# Tokenizer setup for English and Urdu
tokenizer_en = Tokenizer(r"[a-z0-9']+|[^\sa-z0-9']", lower=True)
tokenizer_ur = Tokenizer(r"[^\s،؟۔!?.,]+|[،؟۔!?.,]")

# Fit tokenizers on the data
tokenizer_en.fit_on_texts(english_sentences)
tokenizer_ur.fit_on_texts(urdu_sentences)

# Padding the sequences so they have the same length
max_len = 10  # Maximum length of sentences


def prepare(english, urdu, max_len=max_len):
    # Encoder input: the English words. Decoder input: <start> + Urdu words.
    # Decoder target: Urdu words + <end>, i.e. the decoder input shifted one word to the left,
    # so at every step the decoder learns to predict the NEXT Urdu word.
    X = pad_sequences(tokenizer_en.texts_to_sequences(english), max_len)
    y = tokenizer_ur.texts_to_sequences(urdu)
    y_in = pad_sequences([[2] + s for s in y], max_len + 1)
    y_out = pad_sequences([s + [3] for s in y], max_len + 1)
    return X, y_in, y_out


X_pad, y_in, y_out = prepare(english_sentences, urdu_sentences)

# Vocabulary sizes
vocab_size_en = len(tokenizer_en.word_index)
vocab_size_ur = len(tokenizer_ur.word_index)
print(f"English Vocabulary Size: {vocab_size_en}")
print(f"Urdu Vocabulary Size: {vocab_size_ur}")
print('\nEnglish tokens:', [tokenizer_en.split(s) for s in english_sentences])
print('Urdu tokens:   ', [tokenizer_ur.split(s) for s in urdu_sentences])
print('\nFirst pair as integers:')
print('  encoder input :', X_pad[0].tolist())
print('  decoder input :', y_in[0].tolist(), ' (starts with <start> = 2)')
print('  decoder target:', y_out[0].tolist(), ' (ends with <end> = 3)')


# ===== Block 3: Build the encoder-decoder model =====
class Encoder(nn.Module):
    # Processes the English sentence; its final hidden state summarizes the whole sentence
    def __init__(self, vocab_size, embedding_dim=128, units=256):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.rnn = nn.RNN(embedding_dim, units, batch_first=True)

    def forward(self, x):
        out, _ = self.rnn(self.embedding(x))
        lengths = (x != 0).sum(1).clamp(min=1)
        state_h = out[torch.arange(len(x)), lengths - 1]  # hidden state after the last real word (not the padding)
        return state_h.unsqueeze(0)


class Decoder(nn.Module):
    # Writes the Urdu sentence word by word, starting from the encoder's state
    def __init__(self, vocab_size, embedding_dim=128, units=256):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.rnn = nn.RNN(embedding_dim, units, batch_first=True)
        self.dense = nn.Linear(units, vocab_size)  # one score per Urdu word (softmax in the loss)

    def forward(self, y, state):
        out, state = self.rnn(self.embedding(y), state)
        return self.dense(out), state


class Seq2Seq(nn.Module):
    def __init__(self, vocab_en, vocab_ur, embedding_dim=128, units=256):
        super().__init__()
        self.encoder = Encoder(vocab_en, embedding_dim, units)
        self.decoder = Decoder(vocab_ur, embedding_dim, units)

    def forward(self, x, y_in):
        return self.decoder(y_in, self.encoder(x))[0]


def summary(model):
    print(f"{'Layer':22} {'Parameters':>11}")
    for name, module in model.named_modules():
        if isinstance(module, (nn.Embedding, nn.RNN, nn.Linear)):
            print(f"{name:22} {sum(p.numel() for p in module.parameters()):11,}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")


# Create the model
set_seed(42)
model = Seq2Seq(vocab_size_en, vocab_size_ur, embedding_dim=128, units=256).to(device)
print(model)
summary(model)


# ===== Block 4: Train the model =====
def train_seq2seq(model, X, y_in, y_out, epochs=100, batch_size=32, lr=1e-3, verbose_every=10):
    # Adam ('adam') and sparse categorical cross-entropy; padding is ignored in the loss and accuracy
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    X, y_in, y_out = (torch.tensor(a, dtype=torch.long) for a in (X, y_in, y_out))
    history = {'loss': [], 'accuracy': []}
    start = time.time()
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(X))
        total, correct, count = 0.0, 0, 0
        for k in range(0, len(X), batch_size):
            idx = order[k:k + batch_size]
            xb, yi, yo = X[idx].to(device), y_in[idx].to(device), y_out[idx].to(device)
            logits = model(xb, yi)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yo.reshape(-1), ignore_index=0)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            mask = yo != 0
            total += loss.item() * mask.sum().item()
            correct += ((logits.argmax(-1) == yo) & mask).sum().item()
            count += mask.sum().item()
        history['loss'].append(total / count)
        history['accuracy'].append(correct / count)
        if verbose_every and (epoch == 0 or (epoch + 1) % verbose_every == 0):
            print(f"Epoch {epoch + 1}/{epochs} - loss: {history['loss'][-1]:.4f} - accuracy: {history['accuracy'][-1]:.4f}")
    history['time'] = time.time() - start
    return history


# Train the model
history = train_seq2seq(model, X_pad, y_in, y_out, epochs=100)

# Plot the loss and accuracy
plt.figure(figsize=(8, 4))
plt.plot(history['loss'], label='Train Loss')
plt.plot(history['accuracy'], label='Train Accuracy')
plt.xlabel('Epoch')
plt.title('Training loss and accuracy')
plt.legend()
plt.grid()
plt.show()


# ===== Block 5: Generate translations =====
def translate(model, sentences, max_len=max_len):
    # Greedy decoding: start with <start>, predict the most likely next Urdu word, feed it back in,
    # and stop at <end>. (The tutorial gave the decoder only zeros, which it never saw in training.)
    if isinstance(sentences, str):
        sentences = [sentences]
    model.eval()
    X = torch.tensor(pad_sequences(tokenizer_en.texts_to_sequences(sentences), max_len), dtype=torch.long, device=device)
    with torch.no_grad():
        state = model.encoder(X)
        token = torch.full((len(X), 1), 2, dtype=torch.long, device=device)  # <start>
        outputs = []
        for _ in range(max_len + 1):
            logits, state = model.decoder(token, state)
            token = logits[:, -1].argmax(-1, keepdim=True)
            outputs.append(token)
    outputs = torch.cat(outputs, 1).cpu().tolist()
    translations = []
    for seq in outputs:
        words = []
        for i in seq:
            if i == 3:  # <end>
                break
            words.append(tokenizer_ur.index_word.get(i, ''))
        translations.append(words)
    return translations


def join_urdu(words):
    return re.sub(r'\s+([،؟۔!?.,])', r'\1', ' '.join(words))  # no space before punctuation


# Example Translation
print(join_urdu(translate(model, " I love Programming")[0]))

display(pd.DataFrame({'English': english_sentences + ['I love Programming'],
                      'Reference': urdu_sentences + ['مجھے پروگرامنگ پسند ہے۔'],
                      'Translation': [join_urdu(t) for t in translate(model, english_sentences + ['I love Programming'])]}))


# ===== Block 6: Comparison with the tutorial's original training setup =====
# The tutorial gives the decoder the Urdu answer itself as input (y_pad), and as target the answer shifted
# one word to the RIGHT (y_shifted[:, 1:] = y_pad[:, :-1]). At every step the target is the word the decoder
# was given one step earlier, so it only learns to repeat its previous input, not to translate.
y_pad = pad_sequences(tokenizer_ur.texts_to_sequences(urdu_sentences), max_len)
y_shifted = np.zeros_like(y_pad)
y_shifted[:, 1:] = y_pad[:, :-1]  # Shift Urdu sequence by one token

set_seed(42)
model_orig = Seq2Seq(vocab_size_en, vocab_size_ur).to(device)
optimizer = torch.optim.Adam(model_orig.parameters(), lr=1e-3)
Xt, yp, ys = (torch.tensor(a, dtype=torch.long, device=device) for a in (X_pad, y_pad, y_shifted))
for epoch in range(100):
    model_orig.train()
    logits = model_orig(Xt, yp)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ys.reshape(-1))  # Keras counts the padding too
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
acc = (logits.argmax(-1) == ys).float().mean().item()
print(f'Tutorial setup after 100 epochs - loss: {loss.item():.4f} - accuracy: {acc:.4f}')

# The tutorial's translate(): the decoder only gets zeros
model_orig.eval()
with torch.no_grad():
    out = model_orig(Xt, torch.zeros_like(yp)).argmax(-1).cpu().tolist()
orig_translations = [' '.join(w for w in (tokenizer_ur.index_word.get(i, '') for i in seq) if w not in ('', PAD)) for seq in out]
display(pd.DataFrame({'English': english_sentences, 'Reference': urdu_sentences,
                      "Tutorial's setup": orig_translations,
                      'Corrected setup': [join_urdu(t) for t in translate(model, english_sentences)]}))


# ===== Block 7: Task 1 - Make your own dataset =====
# English-Urdu sentence pairs built from sentence patterns with correct Urdu grammar
subjects = [  # English subject, verb "to be", Urdu subject, Urdu verb "to be"
    ("I", "am", "میں", "ہوں"), ("You", "are", "آپ", "ہیں"), ("He", "is", "وہ", "ہے"),
    ("She", "is", "وہ", "ہے"), ("We", "are", "ہم", "ہیں"), ("They", "are", "وہ", "ہیں"),
]
complements = [  # English (singular subject), English (plural subject), Urdu
    ("a student", "students", "طالب علم"), ("an engineer", "engineers", "انجینئر"),
    ("a doctor", "doctors", "ڈاکٹر"), ("a pilot", "pilots", "پائلٹ"),
    ("happy", "happy", "خوش"), ("sick", "sick", "بیمار"), ("busy", "busy", "مصروف"), ("ready", "ready", "تیار"),
    ("at home", "at home", "گھر پر"), ("in the office", "in the office", "دفتر میں"),
    ("in the class", "in the class", "کلاس میں"), ("from Pakistan", "from Pakistan", "پاکستان سے"),
]
likers = [  # English subject, verb, Urdu "to me / to you / ..."
    ("I", "like", "مجھے"), ("You", "like", "آپ کو"), ("He", "likes", "اسے"),
    ("She", "likes", "اسے"), ("We", "like", "ہمیں"), ("They", "like", "انہیں"),
]
things = [("tea", "چائے"), ("coffee", "کافی"), ("cricket", "کرکٹ"), ("football", "فٹ بال"),
          ("programming", "پروگرامنگ"), ("music", "موسیقی"), ("pizza", "پیزا")]

pairs = []
for en_s, be, ur_s, ur_be in subjects:
    for single, plural, ur_c in complements:
        comp = plural if en_s in ("We", "They") else single
        pairs.append((f"{en_s} {be} {comp}.", f"{ur_s} {ur_c} {ur_be}۔"))
for en_s, verb, ur_s in likers:
    for en_t, ur_t in things:
        pairs.append((f"{en_s} {verb} {en_t}.", f"{ur_s} {ur_t} پسند ہے۔"))

# Test set: 20% of the pairs, chosen at random. They are new sentences, but every word in them
# also appears in the training sentences, so the model has to combine known words in a new way.
rng = random.Random(42)
rng.shuffle(pairs)
n_test = len(pairs) // 5
test_pairs, train_pairs = pairs[:n_test], pairs[n_test:] + list(zip(english_sentences, urdu_sentences))

# Rebuild the tokenizers on the training sentences only
tokenizer_en = Tokenizer(r"[a-z0-9']+|[^\sa-z0-9']", lower=True)
tokenizer_ur = Tokenizer(r"[^\s،؟۔!?.,]+|[،؟۔!?.,]")
tokenizer_en.fit_on_texts([e for e, _ in train_pairs])
tokenizer_ur.fit_on_texts([u for _, u in train_pairs])
unknown = {w for e, _ in test_pairs for w in tokenizer_en.split(e) if w not in tokenizer_en.word_index}

X_train, yin_train, yout_train = prepare(*zip(*train_pairs))
X_test, yin_test, yout_test = prepare(*zip(*test_pairs))
print(f'Sentence pairs: {len(pairs) + 4} | training: {len(train_pairs)} | test: {len(test_pairs)}')
print(f'English vocabulary: {len(tokenizer_en.word_index)} | Urdu vocabulary: {len(tokenizer_ur.word_index)}')
print('Unknown words in the test sentences:', unknown if unknown else 'none')
display(pd.DataFrame(train_pairs[:8], columns=['English', 'Urdu']))


# ===== Block 8: Task 1 - Train and test the model on the dataset =====
def corpus_bleu(references, hypotheses, max_n=4):
    # BLEU score (0-100): how many 1- to 4-word sequences of the translations also appear in the references
    clipped, totals = [0] * max_n, [0] * max_n
    ref_len = hyp_len = 0
    for ref, hyp in zip(references, hypotheses):
        ref_len += len(ref)
        hyp_len += len(hyp)
        for n in range(1, max_n + 1):
            h = Counter(tuple(hyp[i:i + n]) for i in range(len(hyp) - n + 1))
            r = Counter(tuple(ref[i:i + n]) for i in range(len(ref) - n + 1))
            clipped[n - 1] += sum(min(c, r[g]) for g, c in h.items())
            totals[n - 1] += max(len(hyp) - n + 1, 0)
    if hyp_len == 0:
        return 0.0
    log_p = sum(math.log((clipped[i] or 0.1) / totals[i]) if totals[i] else math.log(1e-9) for i in range(max_n)) / max_n
    brevity = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len)
    return 100 * brevity * math.exp(log_p)


def evaluate_translations(model, pairs):
    hyps = translate(model, [e for e, _ in pairs])
    refs = [tokenizer_ur.split(u) for _, u in pairs]
    exact = sum(h == r for h, r in zip(hyps, refs)) / len(pairs)
    return {'bleu': corpus_bleu(refs, hyps), 'exact': exact, 'hyps': hyps, 'refs': refs}


BASE = {'units': 256, 'epochs': 100, 'lr': 1e-3}  # the tutorial's settings
set_seed(42)
my_model = Seq2Seq(len(tokenizer_en.word_index), len(tokenizer_ur.word_index), units=BASE['units']).to(device)
summary(my_model)
my_history = train_seq2seq(my_model, X_train, yin_train, yout_train, epochs=BASE['epochs'], lr=BASE['lr'], verbose_every=20)

train_scores = evaluate_translations(my_model, train_pairs)
test_scores = evaluate_translations(my_model, test_pairs)
print(f"\nTraining sentences: BLEU {train_scores['bleu']:.1f} | exactly correct: {train_scores['exact'] * 100:.1f}%")
print(f"Test sentences:     BLEU {test_scores['bleu']:.1f} | exactly correct: {test_scores['exact'] * 100:.1f}%")

results_table = pd.DataFrame({'English': [e for e, _ in test_pairs], 'Reference': [u for _, u in test_pairs],
                              'Translation': [join_urdu(h) for h in test_scores['hyps']],
                              'Correct': ['yes' if h == r else 'no' for h, r in zip(test_scores['hyps'], test_scores['refs'])]})
display(results_table)


# ===== Block 9: Task 1 - Visualize the results =====
plt.figure(figsize=(13, 4))
plt.subplot(1, 2, 1)
plt.plot(my_history['loss'], label='Train Loss')
plt.plot(my_history['accuracy'], label='Train Accuracy')
plt.xlabel('Epoch')
plt.title('Own dataset: training loss and accuracy')
plt.legend()
plt.grid()

# Word-level comparison: for each test sentence, how many words of the reference were produced in the right place
plt.subplot(1, 2, 2)
word_acc = [sum(a == b for a, b in zip(h, r)) / len(r) for h, r in zip(test_scores['hyps'], test_scores['refs'])]
colors = ['tab:green' if a == 1 else 'tab:orange' if a >= 0.5 else 'tab:red' for a in word_acc]
plt.barh(range(len(word_acc)), word_acc, color=colors)
plt.yticks(range(len(word_acc)), [e for e, _ in test_pairs], fontsize=8)
plt.gca().invert_yaxis()
plt.xlim(0, 1)
plt.xlabel('Share of reference words in the right position')
plt.title('Test sentences: word-level accuracy')
plt.tight_layout()
plt.show()

# Translate a few new sentences
new_sentences = ['She is a doctor.', 'They like cricket.', 'I am an engineer.', 'We are in the office.',
                 'He likes programming.', 'You are from Pakistan.']
display(pd.DataFrame({'English': new_sentences, 'Translation': [join_urdu(t) for t in translate(my_model, new_sentences)]}))


# ===== Block 10: Task 2 - Change the number of units, epochs and learning rate =====
experiments = {
    'units': [32, 64, 128, 256, 512],
    'epochs': [10, 30, 100, 300],
    'lr': [1e-4, 1e-3, 1e-2, 1e-1],
}
results = {}
for param, values in experiments.items():
    for v in values:
        cfg = dict(BASE, **{param: v})  # change one setting at a time
        set_seed(42)
        m = Seq2Seq(len(tokenizer_en.word_index), len(tokenizer_ur.word_index), units=cfg['units']).to(device)
        h = train_seq2seq(m, X_train, yin_train, yout_train, epochs=cfg['epochs'], lr=cfg['lr'], verbose_every=0)
        tr, te = evaluate_translations(m, train_pairs), evaluate_translations(m, test_pairs)
        results[(param, v)] = {'cfg': cfg, 'params': sum(p.numel() for p in m.parameters()), 'history': h,
                               'train_bleu': tr['bleu'], 'train_exact': tr['exact'],
                               'test_bleu': te['bleu'], 'test_exact': te['exact']}

for param, values in experiments.items():
    print(f"\nChanging {param} (others: {', '.join(f'{k}={v:g}' for k, v in BASE.items() if k != param)})")
    print(f"{param:>8} {'Parameters':>11} {'Final loss':>11} {'Train BLEU':>11} {'Train exact':>12} "
          f"{'Test BLEU':>10} {'Test exact':>11} {'Time (s)':>9}")
    for v in values:
        r = results[(param, v)]
        print(f"{v:8g} {r['params']:11,} {r['history']['loss'][-1]:11.4f} {r['train_bleu']:11.1f} "
              f"{r['train_exact'] * 100:11.1f}% {r['test_bleu']:10.1f} {r['test_exact'] * 100:10.1f}% {r['history']['time']:9.1f}")


# ===== Block 11: Task 2 - Visualize the results =====
fig, axes = plt.subplots(2, 3, figsize=(17, 9))
titles = {'units': 'Number of RNN units', 'epochs': 'Number of epochs', 'lr': 'Learning rate'}
for c, (param, values) in enumerate(experiments.items()):
    for v in values:
        h = results[(param, v)]['history']
        axes[0, c].plot(range(1, len(h['loss']) + 1), h['loss'], label=f'{param} = {v:g}')
    axes[0, c].set_title(f'{titles[param]}: training loss')
    axes[0, c].set_xlabel('Epoch')
    axes[0, c].set_yscale('log')
    axes[0, c].legend(fontsize=8)
    axes[0, c].grid()
    xs = np.arange(len(values))
    axes[1, c].bar(xs - 0.2, [results[(param, v)]['train_bleu'] for v in values], width=0.4, label='Train BLEU')
    axes[1, c].bar(xs + 0.2, [results[(param, v)]['test_bleu'] for v in values], width=0.4, label='Test BLEU')
    for i, v in enumerate(values):
        axes[1, c].text(i + 0.2, results[(param, v)]['test_bleu'] + 1, f"{results[(param, v)]['test_bleu']:.0f}",
                        ha='center', fontsize=8)
    axes[1, c].set_xticks(xs, [f'{v:g}' for v in values])
    axes[1, c].set_title(f'{titles[param]}: BLEU score')
    axes[1, c].set_xlabel(param)
    axes[1, c].set_ylim(0, 105)
    axes[1, c].legend(fontsize=8)
    axes[1, c].grid(axis='y')
plt.tight_layout()
plt.show()

best_key = max(results, key=lambda k: (results[k]['test_bleu'], results[k]['test_exact']))
print('Best setting:', ', '.join(f'{k}={v:g}' for k, v in results[best_key]['cfg'].items()),
      f"| test BLEU {results[best_key]['test_bleu']:.1f} | test exactly correct {results[best_key]['test_exact'] * 100:.1f}%")


# ===== Block 12: Task 3 - One-to-many RNN for baby name generation: data =====
boy_names = """Ahmed Ali Hassan Hussain Bilal Usman Umar Hamza Zain Saad Faisal Imran Kamran Salman Adnan Asad
Danish Ehsan Farhan Fahad Haris Irfan Junaid Khalid Mohsin Nabeel Naveed Owais Qasim Rizwan Sami Shahid Tariq
Waqas Yasir Zubair Abdullah Arham Ayaan Rayyan Shayan Talha Huzaifa Ibrahim Ismail Yousuf Musa Idrees Haroon
Saif Raza Waleed Taha Zaid Anas Hammad Jawad Kashif Sohail Babar Ammar Arsalan Fawad Jibran Murtaza Noman
Rehan Shoaib Tahir Zeeshan Aamir Bashir Daniyal Ghulam Hadi Ilyas Mustafa Nasir Rashid Umair""".split()
girl_names = """Ayesha Fatima Zainab Maryam Hira Sana Amna Khadija Sara Hafsa Iqra Mahnoor Aiman Alishba Anaya
Areeba Bushra Dua Eman Fiza Hina Huma Javeria Kinza Laiba Mehwish Nadia Noor Rabia Saba Samina Shazia Sidra
Tooba Uzma Warda Yusra Zara Zoya Anum Asma Benish Farah Hadia Inaya Komal Lubna Madiha Maham Nimra Rida Saima
Sobia Tayyaba Unaiza Wajeeha Zunaira Aleena Aqsa Esha Haniya Rimsha Sadia Shiza Abeera Minahil Arfa Mehak
Nida Rubab Sumbul Tania Urooj Zartasha Aliya Bisma Dania Hajra Iman Rameen""".split()

names = [(n.lower(), 0) for n in boy_names] + [(n.lower(), 1) for n in girl_names]  # 0 = boy, 1 = girl
GENDERS = ['boy', 'girl']
chars = ['<pad>', '<start>', '<end>'] + sorted({c for n, _ in names for c in n})
char_index = {c: i for i, c in enumerate(chars)}
NAME_LEN = max(len(n) for n, _ in names) + 1

# Input sequence: <start> + letters; target: letters + <end> (the next letter at every step)
name_in = pad_sequences([[1] + [char_index[c] for c in n] for n, _ in names], NAME_LEN)
name_out = pad_sequences([[char_index[c] for c in n] + [2] for n, _ in names], NAME_LEN)
name_gender = np.array([g for _, g in names])
print(f'{len(boy_names)} boy names and {len(girl_names)} girl names | {len(chars) - 3} letters | longest name: {NAME_LEN - 1} letters')
print('Example:', names[0][0], '-> input', name_in[0].tolist(), '| target', name_out[0].tolist())


# ===== Block 13: Task 3 - Build and train the one-to-many RNN =====
class NameGenerator(nn.Module):
    # One-to-many: ONE input (boy or girl) sets the starting hidden state of the RNN, which then outputs
    # MANY letters, one per step. Each generated letter is fed back in as the input of the next step.
    def __init__(self, n_chars, n_genders=2, embedding_dim=32, units=128):
        super().__init__()
        self.gender_to_state = nn.Embedding(n_genders, units)   # the single input -> initial hidden state
        self.char_embedding = nn.Embedding(n_chars, embedding_dim, padding_idx=0)
        self.rnn = nn.RNN(embedding_dim, units, batch_first=True)
        self.dense = nn.Linear(units, n_chars)                  # score of every possible next letter

    def initial_state(self, gender):
        return torch.tanh(self.gender_to_state(gender)).unsqueeze(0)

    def forward(self, gender, chars_in, state=None):
        state = self.initial_state(gender) if state is None else state
        out, state = self.rnn(self.char_embedding(chars_in), state)
        return self.dense(out), state


set_seed(42)
name_model = NameGenerator(len(chars)).to(device)
summary(name_model)

optimizer = torch.optim.Adam(name_model.parameters(), lr=3e-3)
G, Xi, Yo = (torch.tensor(a, dtype=torch.long) for a in (name_gender, name_in, name_out))
name_history = []
for epoch in range(200):
    name_model.train()
    order = torch.randperm(len(G))
    total, count = 0.0, 0
    for k in range(0, len(G), 32):
        idx = order[k:k + 32]
        logits, _ = name_model(G[idx].to(device), Xi[idx].to(device))
        yo = Yo[idx].to(device)
        loss = F.cross_entropy(logits.reshape(-1, len(chars)), yo.reshape(-1), ignore_index=0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * (yo != 0).sum().item()
        count += (yo != 0).sum().item()
    name_history.append(total / count)
    if epoch == 0 or (epoch + 1) % 50 == 0:
        print(f'Epoch {epoch + 1}/200 - loss: {name_history[-1]:.4f}')

plt.figure(figsize=(7, 3.5))
plt.plot(name_history)
plt.title('Name generator: training loss')
plt.xlabel('Epoch')
plt.grid()
plt.show()


# ===== Block 14: Task 3 - Generate baby names =====
def generate_name(model, gender, temperature=1.0, prefix='', max_len=NAME_LEN + 3):
    # Give the gender once, then sample one letter at a time until <end>.
    # Temperature < 1 picks likely letters (safer names); > 1 picks unusual letters (more creative names).
    model.eval()
    with torch.no_grad():
        g = torch.tensor([GENDERS.index(gender)], device=device)
        state = model.initial_state(g)
        token = torch.tensor([[1]], device=device)  # <start>
        name, steps = '', []
        for i in range(max_len):
            logits, state = model(g, token, state)
            probs = F.softmax(logits[0, -1] / temperature, dim=-1)
            if i < len(prefix):
                nxt = char_index[prefix[i]]
            else:
                probs[0] = probs[1] = 0  # never output <pad> or <start>
                nxt = torch.multinomial(probs / probs.sum(), 1).item()
            steps.append(probs.cpu().numpy())
            if nxt == 2:
                break
            name += chars[nxt]
            token = torch.tensor([[nxt]], device=device)
    return name.capitalize(), steps


known = {n for n, _ in names}
set_seed(1)
rows = []
for gender in GENDERS:
    for temperature in [0.5, 1.0, 1.5]:
        generated = [generate_name(name_model, gender, temperature)[0] for _ in range(10)]
        new = [n for n in generated if n.lower() not in known]
        rows.append({'Gender': gender, 'Temperature': temperature,
                     'Generated names (* = not in the training list)':
                         ', '.join(n + ('*' if n.lower() not in known else '') for n in generated),
                     'New names': f'{len(new)}/10'})
display(pd.DataFrame(rows))

print('Names that start with a given letter:')
for gender, letter in [('boy', 'z'), ('girl', 'z'), ('boy', 'm'), ('girl', 'm')]:
    print(f"  {gender} names starting with {letter.upper()}:",
          ', '.join(generate_name(name_model, gender, 1.0, prefix=letter)[0] for _ in range(6)))

# How many generated names are new, for each temperature (200 names per setting)
temps = [0.3, 0.5, 0.8, 1.0, 1.3, 1.6]
new_share = {g: [] for g in GENDERS}
for gender in GENDERS:
    for t in temps:
        gen = [generate_name(name_model, gender, t)[0].lower() for _ in range(200)]
        new_share[gender].append(np.mean([n not in known for n in gen]) * 100)

plt.figure(figsize=(13, 4.5))
plt.subplot(1, 2, 1)
for gender in GENDERS:
    plt.plot(temps, new_share[gender], marker='o', label=gender)
plt.title('Share of generated names that are not in the training list')
plt.xlabel('Temperature')
plt.ylabel('New names (%)')
plt.ylim(0, 100)
plt.legend()
plt.grid()

# What the RNN "thinks" at every step while generating one girl name
set_seed(3)
name, steps = generate_name(name_model, 'girl', 1.0)
probs = np.array(steps)[:, 3:]  # letters only
plt.subplot(1, 2, 2)
plt.imshow(probs.T, aspect='auto', cmap='Blues')
plt.yticks(range(len(chars) - 3), chars[3:], fontsize=7)
plt.xticks(range(len(steps)), list(name.lower()) + ['<end>'])
plt.xlabel('Letter chosen at each step')
plt.title(f'Probability of each next letter while generating "{name}"')
plt.colorbar(label='Probability')
plt.tight_layout()
plt.show()
