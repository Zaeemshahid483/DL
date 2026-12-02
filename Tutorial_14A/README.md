# Tutorial 14_A – Building a Simple RNN for Named Entity Recognition (NER)

## Objective
Understand the architecture of a recurrent neural network (RNN), implement one, and visualize its results.

**Named Entity Recognition (NER)** means finding the names in a sentence and labelling each word with its type: **PERSON**, **LOCATION**, **ORGANIZATION**, or **O** (not an entity).

An **RNN** reads a sentence one word at a time. At every word it combines the word with a **hidden state**, a memory of the words it has already read, and passes the new hidden state on to the next word. This lets the label of a word depend on the words before it: in "lives in Hyderabad", the words "lives in" suggest that the next word is a location.

The tutorial was given in TensorFlow/Keras and has been implemented here in **PyTorch**, following the same steps.

## Files
| File | Description |
|---|---|
| `Tutorial_14.py` | Complete code, split into numbered blocks |
| `Tutorial_14_Colab.ipynb` | The same code as a Colab notebook, with outputs |
| `*.png` | Output plots |

## Prepare the Dataset
The two example sentences, "Barack Obama was born in Hawaii" and "Google is based in Mountain View", were tokenized (each word becomes an integer) and padded to the same length. The labels were converted to integers with a `LabelEncoder`, which sorts them alphabetically: **LOCATION = 0, O = 1, ORGANIZATION = 2, PERSON = 3**.

```
barack=PERSON | obama=PERSON | was=O | born=O | in=O | hawaii=LOCATION
google=ORGANIZATION | is=O | based=O | in=O | mountain=LOCATION | view=LOCATION
```

### Corrections to the tutorial's code
Four problems in the tutorial's code would make the model learn or show the wrong labels. They were fixed:
1. **Too many labels for the first sentence.** "Barack Obama was born in Hawaii" has 6 words but 7 labels; the extra "O" is probably for the full stop, which the tokenizer removes.
2. **Labels shifted by one word.** Keras' `pad_sequences` cuts extra items from the *start* by default. Because of problem 1, it removed the first "PERSON", so Obama was labelled O, "in" was labelled LOCATION and Hawaii was labelled O. Here, padding and cutting are done at the end.
3. **"View" was labelled O**, although "Mountain View" is a location. Both words are now LOCATION.
4. **Unknown words disappeared.** In the test sentence, "went" and "to" are not in the training data. Keras' Tokenizer drops unknown words, so the sentence became 3 numbers, and the printed predictions no longer matched the words. Here, unknown words get an `<OOV>` ("out of vocabulary") token, so every word keeps its position. Padded positions are also ignored by the loss, instead of being counted as the label 0 (LOCATION).

## Build the RNN Model
An Embedding layer (each word becomes a vector of 50 numbers), a Simple RNN layer with 50 units that returns its output at every word, Dropout (0.1), and a Dense layer applied to every word (TimeDistributed) that gives one score per label. The model has **5,954 parameters**. The RNN layer has 5,100 of them, 50 more than in Keras, because PyTorch's RNN uses two bias vectors instead of one.

## Train the Model
Adam (learning rate 0.001) and sparse categorical cross-entropy, 3 epochs, batch size 2:

```
Epoch 1/3 - loss: 1.4984 - accuracy: 0.3333
Epoch 2/3 - loss: 1.4174 - accuracy: 0.1667
Epoch 3/3 - loss: 1.3947 - accuracy: 0.2500
```

## Test the Model with a New Sentence
| Word | After 3 epochs (tutorial) | After 100 epochs |
|---|---|---|
| barack | LOCATION | **PERSON** |
| obama | PERSON | **PERSON** |
| went *(unknown word)* | PERSON | **O** |
| to *(unknown word)* | ORGANIZATION | **O** |
| hawaii | LOCATION | **LOCATION** |

With only 2 sentences, 3 epochs are just 3 weight updates, so the tutorial's model is still guessing: the loss barely fell from its starting value, and its predictions are almost random. Trained for 100 epochs, the same model labels every word correctly, including the two words it has never seen.

## Task 1 – Make your own dataset and test it with the model
A new dataset was written by hand, with famous engineers and scientists, Pakistani and international companies, universities and cities:
- **Training set:** 40 sentences (243 words), such as "[Henry Ford] started [Ford] in [Detroit]".
- **Test set:** 16 different sentences (95 words). Some use known names in new sentences ("Ayesha Khan works at Google in Islamabad"). Others contain 9 words the model has never seen (Imran, Qureshi, Hyderabad, Michigan, New York, Texas, Nestle, Sheikhupura, Hamburg), which become the `<OOV>` token.

| Label | Training words | Test words |
|---|---|---|
| PERSON | 50 | 22 |
| LOCATION | 37 | 15 |
| ORGANIZATION | 27 | 10 |
| O | 129 | 48 |

The model was trained with the tutorial's units, learning rate and batch size, but for 30 epochs (13,754 parameters, under 2 seconds of training).

| Label | Precision | Recall | F1 |
|---|---|---|---|
| LOCATION | 1.000 | 0.800 | 0.889 |
| O | 0.940 | 0.979 | 0.959 |
| ORGANIZATION | 0.769 | 1.000 | 0.870 |
| PERSON | 0.950 | 0.864 | 0.905 |

**Test accuracy: 92.6%** (88 of 95 words correct) and **entity F1: 0.888**. The entity F1 is the average F1 of PERSON, LOCATION and ORGANIZATION; it is lower than the accuracy because half the words are O, which is the easiest label.

- **The RNN uses context to label words it has never seen.** 6 of the 9 unseen test words were labelled correctly. "Hyderabad", "Michigan", "Texas", "Sheikhupura" and "Hamburg" all come after words like "in" or "born in", and the model labelled them LOCATION (99% sure for Hyderabad).
- **Unseen words at the start of a sentence failed.** "Imran Qureshi lives in Hyderabad" begins with two unknown words. A Simple RNN only reads from left to right, so for the first words it has no context yet, and the `<OOV>` token itself was never seen during training. It labelled Imran as ORGANIZATION and Qureshi as O. "York" in "New York" was also wrong (ORGANIZATION).
- **Some known words were confused** in new sentences: "London" after "moved from Karachi to", and "Paris" after "visited" were labelled O, and "Fatima" at the start of a sentence was labelled ORGANIZATION.

## Task 2 – Change the number of units, epochs and learning rate
Starting from the Task 1 settings (50 units, 30 epochs, learning rate 0.001), one setting was changed at a time:

| Units | Parameters | Train accuracy | Test accuracy | Entity F1 |
|---|---|---|---|---|
| 5 | 8,759 | 0.864 | 0.821 | 0.685 |
| **20** | 9,974 | 0.979 | **0.926** | **0.894** |
| 50 | 13,754 | 1.000 | 0.926 | 0.888 |
| 100 | 24,054 | 1.000 | 0.905 | 0.857 |
| 200 | 59,654 | 1.000 | 0.853 | 0.796 |

| Epochs | Train loss | Train accuracy | Test accuracy | Entity F1 |
|---|---|---|---|---|
| 3 | 0.8371 | 0.700 | 0.705 | 0.559 |
| 10 | 0.3193 | 0.926 | 0.884 | 0.855 |
| 30 | 0.0263 | 1.000 | 0.926 | 0.888 |
| **100** | 0.0012 | 1.000 | **0.937** | **0.896** |

| Learning rate | Train loss | Train accuracy | Test accuracy | Entity F1 |
|---|---|---|---|---|
| 0.0001 | 0.7473 | 0.720 | 0.695 | 0.550 |
| 0.001 | 0.0263 | 1.000 | 0.926 | 0.888 |
| **0.01** | 0.0004 | 1.000 | **0.947** | **0.937** |
| 0.1 | 0.3663 | 0.947 | 0.874 | 0.788 |

- **Units:** 5 units were too few to learn the task (underfitting, training accuracy only 86%). 20 and 50 units worked best. With 100 and 200 units, the model reached 100% training accuracy but got worse on the test sentences (F1 down to 0.796): with only 40 training sentences, a bigger model memorizes them instead of learning general patterns (overfitting).
- **Epochs:** 3 epochs, as in the tutorial, were far too few (F1 0.559). The results improved up to 30 epochs and only slightly after that (0.896 at 100 epochs).
- **Learning rate:** 0.0001 was too low: after 30 epochs the model had learned little (F1 0.550). **0.01 gave the best result of all runs** (test accuracy 94.7%, entity F1 0.937), learning fastest while staying stable. 0.1 was too high: the training loss jumped up and down instead of falling steadily, and the F1 dropped to 0.788.
- **Best setting:** 50 units, 30 epochs and a learning rate of 0.01.

With only 95 test words, one word more or less changes the accuracy by about 1%, so small differences between runs are not significant. The model could be improved with more training sentences, a **bidirectional RNN** (which also reads from right to left, giving context to the first words of a sentence), and an LSTM or GRU layer, which remembers context better than a Simple RNN.

## How to Run
Upload `Tutorial_14_Colab.ipynb` to Google Colab (File → Upload notebook) and run all cells. The dataset is in the notebook, so nothing needs to be uploaded, and the models train in seconds even without a GPU.

## Requirements
Python 3, PyTorch, scikit-learn, NumPy, Matplotlib (all preinstalled in Google Colab)

## Output

### Tutorial model after 3 epochs: probability of each label
![Tutorial model after 3 epochs](tutorial_probabilities_3_epochs.png)

### Same model after 100 epochs
![Tutorial model after 100 epochs](tutorial_probabilities_100_epochs.png)

### Task 1 – Test sentences: true and predicted labels
![Test predictions](task1_test_predictions.png)

### Task 1 – Training curves
![Training curves](task1_training_curves.png)

### Task 1 – A sentence with unseen words
![Unseen words](task1_unseen_words_probabilities.png)

### Task 2 – Changing the units, epochs and learning rate
![Task 2](task2_units_epochs_learning_rate.png)
