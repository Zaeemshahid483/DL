# Tutorial 15 – Long Short-Term Memory (LSTM)

## Objective
Understand the architecture of LSTM, implement it, and visualize the results.

**Long Short-Term Memory (LSTM):** an LSTM is a recurrent neural network with a hidden state and a separate cell state that carry information from one time step to the next. Three gates control the information that flows through the cell:
- the **forget gate** decides which old information to keep;
- the **input gate** decides which new information to write into the cell state;
- the **output gate** decides which part of the cell state becomes the hidden state.

A Simple RNN updates only its hidden state at every time step. The LSTM's gated cell state helps it retain useful information across longer sequences. Both models are used here to predict Google stock prices, and an LSTM is also used to classify movie reviews as positive or negative.

The tutorial was given in TensorFlow/Keras and has been implemented here in **PyTorch**, following the same steps. All results are from the complete Google Colab run on the T4 GPU.

## Files
| File | Description |
|---|---|
| `Tutorial_15.py` | Complete code, split into numbered blocks |
| `Tutorial_15_Colab.ipynb` | The same code as a Colab notebook, with outputs |
| `*.png` | Seven output plots |

## Import Libraries
PyTorch is used to build and train the recurrent models. NumPy and pandas prepare the data, Matplotlib plots the results, scikit-learn scales the prices and calculates evaluation metrics, and yfinance downloads historical stock data. A random seed of 42 is used.

## Fetch Google Stock Data
Historical daily data for Alphabet's Class A stock (**GOOGL**) was downloaded from Yahoo Finance from 1 January 2010 to 1 December 2024 (end date excluded). The dataset contains **3,753 trading sessions**, from 4 January 2010 to 29 November 2024. Only the Close price, not the dividend-adjusted Adj Close price, is used for prediction.

## Preprocess Data
The first 80% of the prices form the development period and the final 20% form the test period. The last 10% of the development period is reserved for validation. MinMaxScaler is fitted only on training prices, which range from **$10.91 to $85.87**.

The previous **60 trading sessions** are used to predict the next closing price. Each input therefore has a shape of (60, 1) and each target is one value. The first 60 observations are used as history for the first training target.

| Split | First target date | Last target date | Sequences | Input shape |
|---|---|---|---:|---|
| Training | 2010-03-31 | 2020-09-24 | 2,641 | (2641, 60, 1) |
| Validation | 2020-09-25 | 2021-12-03 | 301 | (301, 60, 1) |
| Test | 2021-12-06 | 2024-11-29 | 751 | (751, 60, 1) |

The first validation and test windows use the preceding 60 observed prices, including history from an earlier split where necessary. This is done without using any future price. The scaler maps the training range to 0–1, but later prices can scale above 1 if they are higher than the training maximum. That becomes important when comparing the predictions with prices in 2024.

## Build and Compile the LSTM Model
The same layer sizes as the tutorial (**32,301 trainable parameters** in PyTorch):
- **LSTM 1:** 50 units, returning a hidden state at every time step.
- **LSTM 2:** 50 units, reading the first layer's hidden-state sequence.
- **Dense:** 25 linear units, using the final hidden state of the second LSTM.
- **Dense:** 1 linear output, predicting the next scaled closing price.

The two recurrent layers are implemented as a stacked PyTorch LSTM with `num_layers=2`. PyTorch uses separate input and recurrent bias vectors, so the parameter count is slightly different from the equivalent Keras model.

## Train the Model
Adam (learning rate 0.001), mean squared error (MSE), batch size 32 and **10 epochs**, as in the tutorial. Training took **3.17 seconds** on the Colab GPU.

| Epoch | Training MSE | Validation MSE |
|---|---:|---:|
| 1 | 0.022679 | 0.124435 |
| 2 | 0.000461 | 0.068719 |
| 5 | 0.000351 | 0.042149 |
| 8 | 0.000304 | 0.011374 |
| 10 | 0.000350 | 0.014912 |

The training loss fell quickly, while the validation loss improved more slowly and fluctuated near the end of training. Epoch 8 had the lowest validation loss, but the model at epoch 10 was used for evaluation to follow the tutorial's fixed training schedule. The test set was not used to choose the weights.

## Evaluate and Visualize Predictions
The predictions and actual test prices were converted back to USD using the fitted scaler. The final scaled test MSE was **0.041581**.

| Model | MAE (USD) | RMSE (USD) | R² | MAPE |
|---|---:|---:|---:|---:|
| LSTM | 12.1516 | 15.2848 | 0.6499 | 8.3415% |
| Previous close | 1.9025 | 2.5786 | 0.9900 | 1.4974% |

MAE measures the average absolute error, RMSE puts more weight on large errors, R² compares the model with predicting the mean of the test prices, and MAPE measures the average absolute percentage error. The previous-close baseline simply predicts each next price as the last price in the input window.

The last five test predictions:

| Date | Actual close (USD) | LSTM prediction (USD) |
|---|---:|---:|
| 2024-11-22 | 164.76 | 146.38 |
| 2024-11-25 | 167.65 | 145.43 |
| 2024-11-26 | 169.12 | 144.68 |
| 2024-11-27 | 169.23 | 144.16 |
| 2024-11-29 | 168.95 | 143.78 |

The LSTM follows the general direction of the price series, especially when prices fall towards the end of 2022. But it consistently underestimates the higher closing prices in 2023 and 2024. The training maximum was only $85.87, so the model has to extrapolate beyond the range of values it learned during training. It also produces a smoother prediction curve than the actual prices.

The previous-close baseline performs substantially better. Its RMSE is only $2.58 compared with $15.28 for the LSTM. This is a useful comparison because stock prices often remain close to their previous day's value. Following the general trend does not mean a model can predict the next day's price accurately.

These are **one-step-ahead predictions**: every test window uses actual preceding prices. They are not predictions of an entire future price sequence using only the model's earlier outputs.

## Predict Future Prices
The last 60 observed closing prices were passed through the LSTM to predict the next trading session.

| Last observed date | Last observed close | LSTM next-session prediction |
|---|---:|---:|
| 29 November 2024 | $168.95 | $143.49 |

The model predicted a value below the last observed closing price, consistent with the underestimation seen near the end of its test predictions. The next actual closing price is outside the tutorial's dataset, so the accuracy of this final prediction was not measured. This is a historical demonstration after the dataset cutoff, not a current stock forecast.

### Corrections to the tutorial's code
1. **The scaler was fitted on all prices before splitting the data.** This leaked information about the test period into training. Here, the scaler is fitted only on training prices.
2. **The test set was used as validation data.** A separate chronological validation period is now taken from the first 80% of the data. The final test set is kept separate from model development.
3. **The first 60 test targets were skipped.** The original code created sequences separately inside the test split. Here, the first test prediction uses the preceding 60 prices, so all 751 test targets can be evaluated without looking into the future.
4. **The price column depended on the yfinance version.** The code explicitly selects GOOGL's Close column with `auto_adjust=False` and handles multi-level columns returned by newer versions.
5. **The tutorial plotted predictions without reporting numerical errors.** The updated plot is aligned with actual trading dates, and MAE, RMSE, R², MAPE and the previous-close baseline are added.

## Task 1 – Compare it with Simple RNN
The two LSTM layers were replaced by two Simple RNN layers with 50 units each. The dense layers, data splits, sequence length, learning rate, batch size, seed and number of epochs were unchanged. Both models were trained for 10 epochs using the same training batch order.

| Model | Parameters | Final train MSE | Final val MSE | Training time |
|---|---:|---:|---:|---:|
| LSTM | 32,301 | 0.000350 | 0.014912 | 3.17 s |
| Simple RNN | 9,051 | 0.000158 | 0.015756 | 2.34 s |

| Model | MAE (USD) | RMSE (USD) | R² | MAPE |
|---|---:|---:|---:|---:|
| **LSTM** | **12.1516** | **15.2848** | **0.6499** | **8.3415%** |
| Simple RNN | 12.6862 | 15.8186 | 0.6250 | 8.7039% |
| **Previous close** | **1.9025** | **2.5786** | **0.9900** | **1.4974%** |

| Model | Next-session estimate |
|---|---:|
| LSTM | $143.49 |
| Simple RNN | $141.79 |
| Previous close | $168.95 |

- **Capacity:** the LSTM has 32,301 parameters compared with 9,051 in the Simple RNN. Both have the same hidden width, but the LSTM needs additional parameters for its gates and candidate cell update. This is an equal-width comparison, not an equal-parameter comparison.
- **Training:** the Simple RNN trained faster and reached a lower training loss (0.000158 compared with 0.000350). However, the LSTM reached a slightly lower final validation loss and had better test results. A lower training loss does not necessarily mean a better prediction on unseen data.
- **Test performance:** the LSTM's RMSE was slightly lower than that of the Simple RNN ($15.28 compared with $15.82). Its gated memory may help it learn the price sequence, but one experiment does not establish that the LSTM is generally superior.
- **Extrapolation:** both models underestimated the higher 2024 prices and produced very similar prediction curves. Neither model learned to extrapolate well beyond the training price range.
- **Best result:** LSTM performed best among the two recurrent networks, but the simple previous-close baseline achieved the lowest test error overall. The recurrent models did not beat this baseline.

## Task 2 – Make a model of LSTM for sentiment analysis
A sentiment classifier reads a sequence of words and gives the whole sequence one label: negative (0) or positive (1). This is a **many-to-one** classification problem, unlike stock prediction, which predicts a continuous value.

**Data:** the IMDb movie review dataset has 25,000 labeled training reviews and 25,000 labeled test reviews, equally split between positive and negative reviews. The pre-tokenized dataset was downloaded from the Keras dataset repository. Word ranks were mapped into a vocabulary of 10,000 entries, including special tokens for padding, start and unknown words. Reviews were truncated to 160 tokens or padded on the right.

| Split | Reviews | Negative | Positive |
|---|---:|---:|---:|
| Training | 20,000 | 10,000 | 10,000 |
| Validation | 5,000 | 2,500 | 2,500 |
| Test | 25,000 | 12,500 | 12,500 |

**Model:** Embedding (64) → LSTM (64 units) → Dropout (0.3) → Dense (1), with **673,345 trainable parameters**. The hidden state after the last real token is used, rather than the hidden state after padding. The output is converted into a positive-sentiment probability by the sigmoid function. A probability of at least 0.5 is classified as positive.

Adam (learning rate 0.001), binary cross-entropy with logits, batch size 128 and 5 epochs. Training took **4.05 seconds** on the Colab GPU. The model from epoch 5 had the lowest validation loss and was restored for testing.

| Epoch | Train loss | Train accuracy | Val loss | Val accuracy |
|---|---:|---:|---:|---:|
| 1 | 0.6821 | 54.62% | 0.6626 | 59.20% |
| 2 | 0.5775 | 70.50% | 0.5474 | 72.32% |
| 3 | 0.4795 | 78.06% | 0.4812 | 77.78% |
| 4 | 0.3991 | 83.11% | 0.4456 | 79.82% |
| 5 | 0.3592 | 85.16% | 0.4415 | 81.16% |

| Test loss | Accuracy | Precision | Recall | F1 score |
|---:|---:|---:|---:|---:|
| 0.4309 | **81.248%** | 80.7753% | 82.016% | 81.3909% |

**Confusion matrix (25,000 test reviews):**

| Actual sentiment | Predicted negative | Predicted positive |
|---|---:|---:|
| Negative | 10,060 | 2,440 |
| Positive | 2,248 | 10,252 |

The model correctly classified **20,312 of the 25,000 reviews**. It recognized 82.016% of the positive reviews and 80.48% of the negative reviews.

| Example review | Predicted sentiment | P(positive) |
|---|---|---:|
| The movie was wonderful and the acting was excellent. I loved the story. | Positive | 0.8888 |
| A boring and disappointing film. The plot was terrible and the acting was awful. | Negative | 0.0258 |
| The story was slow at first but the ending was good. | Negative | 0.4692 |
| The actors were good but the film was dull and predictable. | Negative | 0.1158 |

- **Learning:** the validation accuracy rose from 59.20% to 81.16%. The test accuracy of 81.248% is close to the validation accuracy, indicating similar performance on the held-out reviews.
- **Overfitting:** the training accuracy reached 85.16%, which is 4 percentage points higher than the validation accuracy. The gap widened in the last two epochs, and validation loss improved more slowly, suggesting that further training could lead to overfitting. Validation loss was still decreasing at epoch 5.
- **Misclassifications:** 2,440 negative reviews were predicted as positive and 2,248 positive reviews were predicted as negative. The two error counts are relatively similar, with slightly more false positives.
- **Mixed sentiment:** the two clearly positive and negative examples were classified as expected. The third example received a positive probability of 0.4692, so the model classified it as negative despite the positive ending. This illustrates the difficulty of deciding the overall sentiment when an opinion changes within a sentence.
- **Long reviews:** truncating reviews at 160 tokens can remove later information. The LSTM can use the order of words within its input, but it cannot use information that was truncated or identify sentiment perfectly in every context.

## How to Run
Upload `Tutorial_15_Colab.ipynb` to Google Colab (File → Upload notebook) and run all cells. Select a T4 GPU (Runtime → Change runtime type → T4 GPU) for faster training. The data is downloaded automatically, so nothing else needs to be uploaded.

The Python script contains the same nine blocks and can also be run with `python Tutorial_15.py`. If Yahoo Finance temporarily rate-limits requests, the download is retried automatically; rerun Block 2 if all attempts fail.

## Requirements
Python 3, PyTorch, NumPy, pandas, Matplotlib, scikit-learn, IPython and yfinance. The code installs yfinance automatically if it is missing.

## Output

### LSTM training and validation loss
![LSTM training loss](lstm_training_loss.png)

### Actual and predicted GOOGL closing prices
![LSTM stock predictions](lstm_stock_predictions.png)

### Task 1 – Training and validation loss of LSTM and Simple RNN
![RNN LSTM losses](task1_rnn_lstm_losses.png)

### Task 1 – Test price predictions
![RNN LSTM predictions](task1_rnn_lstm_predictions.png)

### Task 1 – Test MAE and RMSE compared with the previous-close baseline
![RNN LSTM errors](task1_rnn_lstm_errors.png)

### Task 2 – Sentiment classification loss and accuracy
![Sentiment training](task2_sentiment_training.png)

### Task 2 – Test confusion matrix
![Sentiment confusion matrix](task2_sentiment_confusion_matrix.png)
