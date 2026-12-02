# Tutorial 14_B – English to Urdu Translation Using an RNN

## Objective
Understand the architecture of an RNN encoder-decoder, implement it for English-to-Urdu translation, and visualize its results. Then develop a one-to-many RNN that generates baby names.

**Encoder-decoder (sequence-to-sequence) model:** translation turns one sequence of words into another sequence, which can have a different length and word order. Two RNNs are used:
- the **encoder** reads the English sentence word by word, and its final hidden state is a summary of the whole sentence;
- the **decoder** starts from this summary and writes the Urdu sentence one word at a time, each time predicting the next word from the words it has already written.

The tutorial was given in TensorFlow/Keras and has been implemented here in **PyTorch**, following the same steps.

## Files
| File | Description |
|---|---|
| `Tutorial_14B.py` | Complete code, split into numbered blocks |
| `Tutorial_14B_Colab.ipynb` | The same code as a Colab notebook, with outputs |
| `*.png` | Output plots |

## Prepare Data
The tutorial's 4 English-Urdu sentence pairs were tokenized and padded to a maximum length of 10. Words and punctuation are separate tokens, and four special tokens are used: `<pad>` (0), `<OOV>` for unknown words (1), `<start>` (2) and `<end>` (3). Both vocabularies have 22 tokens.

```
encoder input : [8, 4, 9, 10, 5, 6, 0, 0, 0, 0]        Hello , how are you ?
decoder input : [2, 8, 4, 5, 9, 10, 6, 0, 0, 0, 0]     <start> ہیلو ، آپ کیسے ہیں ؟
decoder target: [8, 4, 5, 9, 10, 6, 3, 0, 0, 0, 0]     ہیلو ، آپ کیسے ہیں ؟ <end>
```

## Build the Encoder-Decoder Model
The same sizes as the tutorial (**208,918 parameters**):
- **Encoder:** Embedding (128) → SimpleRNN (256 units); its hidden state after the last real word is passed to the decoder.
- **Decoder:** Embedding (128) → SimpleRNN (256 units), starting from the encoder's state → Dense layer with one output per Urdu word.

## Train the Model
Adam (learning rate 0.001) and sparse categorical cross-entropy for 100 epochs. The training accuracy reached 100% after 10 epochs, and the loss fell from 3.07 to 0.0025.

## Generate Translations
| English | Reference | Translation |
|---|---|---|
| Hello, how are you? | ہیلو، آپ کیسے ہیں؟ | ہیلو، آپ کیسے ہیں؟ ✓ |
| I am fine, thank you! | میں ٹھیک ہوں، شکریہ | میں ٹھیک ہوں، شکریہ ✓ |
| What is your name? | آپ کا نام کیا ہے؟ | آپ کا نام کیا ہے؟ ✓ |
| I love programming. | مجھے پروگرامنگ پسند ہے۔ | مجھے پروگرامنگ پسند ہے۔ ✓ |
| I love Programming *(no full stop)* | مجھے پروگرامنگ پسند ہے۔ | ہیلو، آپ کیسے ہیں؟ ✗ |

The model translates all 4 training sentences perfectly. But the tutorial's test sentence, "I love Programming" **without the full stop**, was translated as "Hello, how are you?". With only 4 training sentences, the model has memorized 4 whole sentences rather than learning how words translate. Every training sentence ends with punctuation, so the missing full stop gives the encoder a summary it has never seen, and the decoder writes the wrong memorized sentence. The model needs many more sentences to learn real translation, as Task 1 shows.

### Corrections to the tutorial's code
As written, the tutorial's code cannot learn to translate:
1. **The training targets were shifted the wrong way.** The decoder was given the Urdu answer itself as input, and as target the answer shifted one word to the *right*. At every step the correct output was the word the decoder had been given one step earlier, so it only learned to repeat its previous input. Here, the decoder input is `<start>` + the Urdu words and the target is the Urdu words + `<end>`, so at every step the decoder learns to predict the **next** word.
2. **The decoder got only zeros when translating.** The tutorial's `translate()` gave the decoder an input of zeros, which it never saw during training. Here, translation starts with `<start>`, picks the most likely next word, feeds it back in, and stops at `<end>` (greedy decoding).
3. **Punctuation was attached to the words.** With `filters=''`, "programming." and "programming" were different words, so the tutorial's own test sentence contained an unknown word, which Keras silently dropped. Here, punctuation is a separate token.

**The tutorial's original setup was also trained, for comparison.** It reached a training accuracy of **100%** but produced broken translations, such as "ہیلو کا آپ کیا ہیں ؟ ؟" for "Hello, how are you?" and only "مجھے" for "I love programming.". This shows why accuracy measured with the answer given to the decoder is misleading. The corrected setup translated all 4 sentences perfectly.

## Task 1 – Make your own dataset and test it with the model
A dataset of **118 English-Urdu sentence pairs** was built from sentence patterns with correct Urdu grammar, plus the tutorial's 4 sentences:
- "I am a student." → "میں طالب علم ہوں۔", "They are in the office." → "وہ دفتر میں ہیں۔": 6 subjects × 12 complements (professions, feelings, places), with the Urdu verb changing with the subject (ہوں، ہے، ہیں).
- "She likes cricket." → "اسے کرکٹ پسند ہے۔": 6 subjects × 7 things, where the subject changes form in Urdu (مجھے، آپ کو، اسے، ہمیں، انہیں).

**96 pairs** were used for training and **22** were kept for testing. The test sentences are new, but every word in them appears in the training sentences, so the model has to combine known words in new ways. Translations were scored with **BLEU** (0–100), the standard translation score, which counts how many 1- to 4-word sequences of the translation also appear in the reference translation, and with the share of sentences translated exactly right.

| | BLEU | Exactly correct |
|---|---|---|
| Training sentences | 100.0 | 100.0% |
| **Test sentences** | **87.3** | **86.4% (19 of 22)** |

The model translated **19 of the 22 new sentences exactly right**, with the correct Urdu word order and the correct verb form for every subject: "They are in the class." → "وہ کلاس میں ہیں۔", "I am an engineer." → "میں انجینئر ہوں۔", "They like coffee." → "انہیں کافی پسند ہے۔". So with enough examples it learned to combine words, not just to memorize sentences.

**All 3 mistakes follow the same pattern:** "You like coffee.", "You like football." and "You like music." were all translated as "آپ کو چائے پسند ہے۔" ("You like tea."). The grammar is correct, but the object is wrong. The training data had only one "You like…" sentence, "You like tea.", so the model learned "you like" as a fixed phrase that always ends with tea.

## Task 2 – Change the number of units, epochs and learning rate
Starting from the tutorial's settings (256 units, 100 epochs, learning rate 0.001), one setting was changed at a time:

| Units | Parameters | Train BLEU | Test BLEU | Test exactly correct |
|---|---|---|---|---|
| 32 | 25,586 | 25.6 | 9.0 | 0.0% |
| 64 | 41,650 | 63.6 | 10.2 | 0.0% |
| 128 | 86,066 | 100.0 | 82.1 | 77.3% |
| **256** | 224,050 | 100.0 | **87.3** | **86.4%** |
| 512 | 696,626 | 100.0 | 81.2 | 72.7% |

| Epochs | Final loss | Train BLEU | Test BLEU | Test exactly correct |
|---|---|---|---|---|
| 10 | 0.8142 | 32.7 | 8.3 | 0.0% |
| 30 | 0.1302 | 100.0 | 64.5 | 45.5% |
| **100** | 0.0048 | 100.0 | **87.3** | **86.4%** |
| 300 | 0.0007 | 100.0 | 87.3 | 86.4% |

| Learning rate | Final loss | Train BLEU | Test BLEU | Test exactly correct |
|---|---|---|---|---|
| 0.0001 | 0.6147 | 60.0 | 10.7 | 0.0% |
| **0.001** | 0.0048 | 100.0 | **87.3** | **86.4%** |
| 0.01 | 0.0004 | 100.0 | 64.8 | 50.0% |
| 0.1 | 1.8166 | 14.5 | 13.0 | 0.0% |

- **Units:** with 32 or 64 units, the hidden state is too small to hold the meaning of a sentence, and the model could not even learn the training sentences. 128 to 512 units all learned them perfectly, and **256 units (the tutorial's value) translated new sentences best**. 512 units was slightly worse: the bigger model memorized the training sentences more and generalized less.
- **Epochs:** 10 epochs were far too few, and 30 epochs were enough to learn the training sentences but not to translate new ones well. The test results improved up to 100 epochs; 300 epochs lowered the loss further but did not change any translation.
- **Learning rate:** 0.0001 was too slow to learn in 100 epochs. 0.001 gave the best results. **0.01 reached a lower training loss but translated new sentences worse** (64.8 BLEU), so a lower loss does not always mean a better model. 0.1 was too high: the loss jumped up and down and never fell below 1.5.
- **Best setting:** the tutorial's settings, 256 units, 100 epochs and a learning rate of 0.001.

## Task 3 – One-to-many RNN for baby name generation
A **one-to-many** RNN takes one input and produces a sequence of outputs. Here the single input is the gender (boy or girl), which sets the starting hidden state of the RNN. The RNN then outputs a name one letter at a time, feeding each letter back in as the input for the next step, until it outputs `<end>`.

**Data and training:** 80 boy names and 80 girl names common in Pakistan (23 different letters, up to 8 letters long). The model has 25,178 parameters and was trained for 200 epochs; the loss fell from 2.96 to 0.72 per letter.

**Generation:** each next letter is sampled from the RNN's probabilities. The **temperature** controls how adventurous the sampling is.

| Gender | Temperature | Example names (* = not in the training list) | New names |
|---|---|---|---|
| Boy | 0.5 | Ibrahim, Adnan, Ayaan, Faisal, Tahir, Jibran | 0/10 |
| Boy | 1.0 | Ammar, Shahid, Farhan, Rayyan, Ehsan, Fawad | 2/10 |
| Boy | 1.5 | Umar, Junaid, Talha, Qasim, Husa*, Farhan | 2/10 |
| Girl | 0.5 | Rida, Hina, Shiza, Shazia, Alishba, Alishba | 0/10 |
| Girl | 1.0 | Junaid, Zainab, Minahil, Sadia, Zartasha | 0/10 |
| Girl | 1.5 | Huma, Anum, Sara, Numrtajreel*, Hajrah* | 2/10 |

Names starting with a chosen letter: Zubair, Zaid, Zeeshan (boys, Z); Zara, Zoya (girls, Z); Musa, Mohsin, Murtaza, Mustafa, Mohsis* (boys, M); Minahil, Mehak, Mehsha*, Mihra* (girls, M).

- **At low temperatures, the model mostly repeats names from the training list.** With only 160 names, it learned many of them by heart. Out of 200 names per setting, almost none were new at temperatures 0.3–0.5, about 5% at 1.0, about 20% at 1.3 and about 32% at 1.6.
- **The new names show what the RNN learned about name patterns.** Some are realistic, such as Hajrah (a spelling of Hajra), Mehsha, Mihra and Mohsis. At high temperatures, some are not realistic, such as Numrtajreel, because unlikely letters are picked too often.
- **The gender input mostly works, but not always:** "Junaid" and "Zain" (boy names) were also generated as girl names. Boy and girl names share many letter patterns, and one input at the start has to be remembered through the whole name.
- **The letter probability heatmap** shows the RNN's choices while generating "Eman": after "E", it was split between "m" (Eman) and "s" (Esha), and once "Em" was written, it was almost certain the next letters were "a", "n" and `<end>`.

## How to Run
Upload `Tutorial_14B_Colab.ipynb` to Google Colab (File → Upload notebook) and run all cells. The data is in the notebook, so nothing needs to be uploaded. A GPU (Runtime → Change runtime type → T4 GPU) makes Task 2 faster, but everything also runs on a CPU.

## Requirements
Python 3, PyTorch, NumPy, pandas, Matplotlib (all preinstalled in Google Colab)

## Output

### Training loss and accuracy (tutorial sentences)
![Tutorial training](tutorial_training.png)

### Task 1 – Training curves and word-level accuracy of the test sentences
![Task 1](task1_training_and_word_accuracy.png)

### Task 2 – Changing the units, epochs and learning rate
![Task 2](task2_units_epochs_learning_rate.png)

### Task 3 – Name generator training loss
![Task 3 training loss](task3_name_training_loss.png)

### Task 3 – New names per temperature, and letter probabilities while generating a name
![Task 3 generation](task3_new_names_and_letter_probabilities.png)
