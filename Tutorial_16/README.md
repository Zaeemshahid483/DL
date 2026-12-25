# Tutorial 16 – Ablation and Sensitivity Analysis (Neural Network Classifier)

## Objective
Understand how to perform an ablation study and sensitivity analysis, and visualize and interpret the results.

An **ablation study** removes one component at a time and measures how the model's performance changes. **Sensitivity analysis** changes a hyperparameter or perturbs an input to see how strongly the model responds.

The tutorial's scikit-learn MLP classifier was implemented in **PyTorch**, following the original section order. All 12 blocks were executed successfully on a Google Colab T4 GPU.

## Files

| File | Description |
|---|---|
| `Tutorial_16.py` | Complete Python implementation in numbered blocks |
| `Tutorial_16_Colab.ipynb` | Executed Colab notebook with all results and plots |
| `README.md` | Method, results and interpretation |
| `*.png` | Seven plots extracted from the executed notebook |

## Import Libraries
PyTorch builds and trains the networks. NumPy and pandas prepare data and display results; scikit-learn supplies the dataset, stratified splits and scaling; Matplotlib generates the plots. A seed of 42 is set for reproducibility. The breast cancer experiment uses the tutorial's model and split seed of 0 unless the model seed is being varied.

## Load the Dataset
The Breast Cancer Wisconsin dataset contains **569 samples, 30 features and two classes**.

| Class | Label | Samples |
|---|---:|---:|
| Malignant | 0 | 212 |
| Benign | 1 | 357 |

There are three groups of 10 features: mean, error and worst. They describe properties such as radius, texture, perimeter, smoothness and concavity. The full model uses all 30 features. This is an educational classification benchmark, not a clinical diagnostic system.

## Model and Evaluation Function
The baseline architecture is 30 → 32 → 16 → 1, with ReLU in the hidden layers and a binary output logit. Its trainable parameter count is **1,537**.

| Setting | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| L2 penalty (alpha) | 0.001 |
| Batch size | 200 |
| Maximum epochs | 1,000 |
| Early stopping | Training-loss tolerance 0.0001, patience 10 |
| Loss | Binary cross-entropy with logits |
| Evaluation | Five-fold stratified cross-validation |

L2 regularisation applies to weights, not biases, and is normalized by training-fold size. Scaling is fitted using only training-fold data. The same five shuffled folds (split seed 0) are used for all variants: four folds contain 455 training and 114 test samples, and one contains 456 training and 113 test samples.

Accuracy is reported as the mean of the five test-fold accuracies, with their standard deviation (SD) in percentage points (pp). The training BCE is unregularized. These fold SDs describe variability, not confidence intervals or statistical significance. The sensitivity sweeps are exploratory comparisons, not an independent evaluation after hyperparameter selection.

## Train the Full Model (Baseline)
The full model includes scaling, both hidden layers, L2 regularisation and every input feature.

| Metric | Result |
|---|---:|
| Mean accuracy | **97.5392%** |
| Fold SD | 1.9540 pp |
| Parameters | 1,537 |
| Final mean training BCE | 0.0064 |
| Mean epochs | 279.4 |
| Evaluation time | 25.6427 s |

The five fold accuracies were 93.8596%, 98.2456%, 99.1228%, 99.1228% and 97.3451%. The full model correctly classified most observations, although performance varied between folds.

## Ablation Study
Each variant removes one component from the baseline and is retrained on the same five folds. Removing a feature group leaves 20 input features.

| Variant | Parameters | Accuracy (%) | Fold SD (pp) | Train BCE | Mean epochs | Change (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Full model | 1,537 | 97.5392 | 1.9540 | 0.0064 | 279.4 | 0.0000 |
| No scaling | 1,537 | 93.4995 | 1.8000 | 0.1665 | 137.0 | -4.0397 |
| No second hidden layer | 1,025 | 97.5392 | 1.7014 | 0.0203 | 381.8 | 0.0000 |
| No L2 | 1,537 | 97.5392 | 1.9540 | 0.0070 | 267.4 | 0.0000 |
| No mean features | 1,217 | 97.3638 | 0.5549 | 0.0063 | 285.4 | -0.1754 |
| No error features | 1,217 | 97.1868 | 0.6632 | 0.0084 | 386.6 | -0.3524 |
| No worst features | 1,217 | 94.9045 | 2.4414 | 0.0071 | 426.0 | -2.6347 |

- **Scaling:** removing it caused the largest accuracy drop (4.04 pp), and the training BCE increased. Features measured on very different scales can make optimization difficult.
- **Hidden layers:** removing the second layer reduced the parameter count from 1,537 to 1,025 without changing mean accuracy. The fold scores were not identical, however.
- **L2 regularisation:** removing the baseline L2 penalty did not change the measured mean accuracy. This does not establish that regularisation is unnecessary at other strengths.
- **Feature groups:** removing the worst features caused the largest feature-group drop (2.63 pp). Removing mean or error features had smaller effects, consistent with the remaining groups retaining useful information.

## Visualize the Ablation Results
The first subplot compares mean cross-validation accuracy, with error bars showing the fold SD. A dashed line marks the baseline. The second subplot shows accuracy changes from the baseline in percentage points. Scaling and the worst feature group had the largest observed effects. Small differences and overlapping error bars do not establish equivalence.

## Sensitivity to Hyper-parameters
The learning rate is varied while L2 is held at 0.001. The L2 penalty is then varied while the learning rate is held at 0.001. The baseline and the five folds remain the same.

| Learning rate | Accuracy (%) | Fold SD (pp) | Train BCE | Mean epochs |
|---|---:|---:|---:|---:|
| 0.0001 | 97.7146 | 1.6280 | 0.0577 | 569.8 |
| 0.0003 | 97.5392 | 1.7014 | 0.0285 | 411.8 |
| 0.001 | 97.5392 | 1.9540 | 0.0064 | 279.4 |
| 0.003 | 97.1868 | 1.5121 | 0.0029 | 142.6 |
| 0.01 | 96.8374 | 1.9681 | 0.0006 | 77.0 |
| 0.03 | 97.3638 | 1.4679 | 0.0001 | 49.4 |

- The highest observed score was 97.7146% at 0.0001, but this also required the most epochs.
- Increasing the learning rate reduced the number of epochs and training loss. However, the 0.01 setting achieved the lowest held-out accuracy (96.8374%). Lower training loss did not guarantee better generalization.
- The accuracy range was only about 0.88 pp across the tested learning rates.

| L2 penalty (alpha) | Accuracy (%) | Fold SD (pp) | Train BCE | Mean epochs |
|---|---:|---:|---:|---:|
| 0.00001 | 97.5392 | 1.9540 | 0.0068 | 271.4 |
| 0.0001 | 97.5392 | 1.9540 | 0.0070 | 268.6 |
| 0.001 | 97.5392 | 1.9540 | 0.0064 | 279.4 |
| 0.01 | 97.5392 | 1.9540 | 0.0067 | 277.2 |
| 0.1 | 97.5392 | 1.9540 | 0.0079 | 264.8 |
| 1.0 | 98.2425 | 1.4678 | 0.0135 | 302.6 |

Alpha 1.0 achieved the highest observed accuracy (98.2425%), about 0.70 pp above the baseline. A stronger weight penalty may help reduce overfitting, but the result does not establish that alpha 1.0 is superior on an independent dataset. Both sweeps use logarithmic horizontal axes in the plot.

## Robustness to Random Seed and Noise
**Random seed:** the train/test fold assignments stay fixed, and only the model initialization and training seed are changed.

| Model seed | Accuracy (%) | Fold SD (pp) |
|---|---:|---:|
| 0 | 97.5392 | 1.9540 |
| 1 | 97.8916 | 1.4245 |
| 2 | 97.5392 | 1.5097 |
| 3 | 97.7162 | 1.5284 |
| 4 | 97.3622 | 2.0031 |

Across these seeds, mean accuracy was 97.61% with SD 0.18 pp. This is small compared with the fold-to-fold variation, suggesting that the baseline is reasonably stable to the tested initialization seeds.

**Input noise:** Gaussian noise is scaled using each training fold's feature standard deviations. In one experiment the model is retrained with noisy inputs; in the other, a clean-trained model is evaluated on noisy test inputs.

| Noise level | Retrained accuracy (%) | Fold SD (pp) | Test-only accuracy (%) | Fold SD (pp) |
|---|---:|---:|---:|---:|
| 0% | 97.5392 | 1.9540 | 97.5392 | 1.9540 |
| 5% | 97.3622 | 1.7575 | 97.7146 | 1.7199 |
| 10% | 97.0113 | 1.8081 | 97.1868 | 2.0330 |
| 20% | 97.1883 | 1.7005 | 96.8359 | 1.9704 |

The mean accuracy remained above 96.8% at every tested noise level. At 20% noise, retraining gave a slightly higher score than test-only corruption, consistent with adaptation to noisy inputs. The observed scores did not decrease monotonically with noise, and the small differences should be interpreted in light of fold variation.

## Input Sensitivity (Permutation Importance)
A separate stratified 75/25 split (426 training and 143 test samples) was used for permutation importance. The baseline achieved **95.80%** accuracy on this holdout. Each feature was independently shuffled 20 times without retraining; the mean drop in test accuracy measures the fitted model's reliance on that feature.

| Feature | Mean accuracy drop (pp) | SD (pp) |
|---|---:|---:|
| radius error | 0.9790 | 1.0697 |
| area error | 0.9790 | 0.8955 |
| worst smoothness | 0.8392 | 0.6485 |
| fractal dimension error | 0.8042 | 0.8355 |
| worst texture | 0.7692 | 0.8818 |
| concave points error | 0.5944 | 0.8057 |
| perimeter error | 0.4196 | 0.8392 |
| concavity error | 0.3497 | 0.4691 |

Radius error and area error tied for the largest mean drop. The plot shows the eight highest mean drops, and the notebook reports all 30 features. Some features had negative importance, including mean fractal dimension (-0.7692 pp). This is not proof that those features are useless: correlated features can share information, and the holdout is small. These results measure model reliance, not a causal or medical effect.

### Corrections to the tutorial's code
1. The original noise calculation used the complete dataset's standard deviations. Here the noise scale is derived from each training fold only, avoiding access to test-fold statistics.
2. The original noise test retrained the model on corrupted data. A separate test-only corruption experiment was added to measure robustness without retraining.
3. Overlapping fold standard deviations are not proof of equivalent performance. Differences are described as observed changes, without a claim of statistical significance.
4. The original scikit-learn MLP was implemented using PyTorch, with a binary logit, explicit L2 regularisation and training-loss stopping. Initialization, batch handling and stopping differ slightly, so the results need not match the original screenshots numerically.
5. All plots are saved before display, and metric tables include accuracy, loss, parameters, epochs and evaluation time.

## Task 1 – Remove the first hidden layer instead of the second and compare the results
Removing the second hidden layer leaves 32 neurons; removing the first leaves 16 neurons. Both models are trained using the same procedure as the full two-layer model.

| Architecture | Parameters | Accuracy (%) | Fold SD (pp) | Train BCE | Mean epochs | Change (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Full (32, 16) | 1,537 | 97.5392 | 1.9540 | 0.0064 | 279.4 | 0.0000 |
| Remove second (32) | 1,025 | 97.5392 | 1.7014 | 0.0203 | 381.8 | 0.0000 |
| Remove first (16) | 513 | 97.5392 | 1.5097 | 0.0324 | 378.8 | 0.0000 |

- All three architectures achieved the same mean accuracy, although their fold-level results and training losses differed.
- The single 16-neuron layer has only 513 parameters, about one-third of the baseline count, and had the lowest observed fold SD.
- The smaller networks had higher training BCE but comparable mean held-out accuracy. The dataset appears manageable with a simpler network under these settings, although identical means alone do not prove equivalent performance.

## Task 2 – Perform a sensitivity analysis on the number of neurons
The first hidden layer is varied while the second remains fixed at 16 neurons. Everything else is kept unchanged.

| First-layer neurons | Parameters | Accuracy (%) | Fold SD (pp) | Train BCE | Mean epochs | Change (pp) |
|---|---:|---:|---:|---:|---:|---:|
| 8 | 409 | 97.1883 | 1.2886 | 0.0150 | 392.0 | -0.3509 |
| 16 | 785 | 97.7177 | 1.9682 | 0.0089 | 302.6 | +0.1785 |
| 32 | 1,537 | 97.5392 | 1.9540 | 0.0064 | 279.4 | 0.0000 |
| 64 | 3,041 | 97.5408 | 1.4020 | 0.0060 | 231.6 | +0.0016 |
| 128 | 6,049 | 97.3638 | 1.3590 | 0.0037 | 177.4 | -0.1754 |

- **Best observed width:** 16 neurons achieved 97.7177% with only 785 parameters, about half the baseline's parameter count.
- The 8-neuron model had the lowest observed mean accuracy. Its smaller capacity may limit the complexity of the boundary it can learn.
- Increasing the width reduced training loss and the number of epochs. The 128-neuron network had the lowest training BCE but did not improve the test accuracy, so more parameters did not necessarily improve generalization.
- Runtime is included in the notebook. The reused baseline includes initial GPU overhead, so the recorded times should not be treated as controlled speed benchmarks.

## Task 3 – Use your case study in the course and use ablation and sensitivity analysis
The IMDb sentiment classifier from Tutorial 15 was used as the course case study because no separately named case study was identified in the repository. It predicts positive or negative sentiment from movie reviews.

**Data:** 50,000 IMDb reviews, split into 20,000 training, 5,000 validation and 25,000 independent test reviews. Each split is balanced. The vocabulary is limited to 10,000 entries, and reviews are truncated or padded to 160 tokens.

**Baseline:** Embedding (64) → LSTM (64) → Dropout (0.3) → Dense (1). It has 673,345 trainable parameters. All variants use the same splits, seed 42, Adam, batch size 128 and five-epoch training budget. The checkpoint with lowest validation loss is restored. Configuration comparisons use validation data only.

### Ablation of the sentiment classifier

| Variant | Trainable parameters | Best epoch | Final train acc. (%) | Val. BCE | Val. acc. (%) | Change (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Full LSTM | 673,345 | 5 | 85.16 | 0.4415 | 81.16 | 0.00 |
| No dropout | 673,345 | 5 | 77.70 | 0.5501 | 74.02 | -7.14 |
| No LSTM (mean pooling) | 640,065 | 5 | 81.91 | 0.4491 | 80.72 | -0.44 |
| Frozen embedding | 33,345 | 4 | 74.89 | 0.5922 | 69.46 | -11.70 |

The training accuracy is from the final epoch; validation metrics are from the restored checkpoint.

- **Embedding:** freezing the randomly initialized embeddings caused the largest drop (11.70 pp). Allowing word representations to adapt during training was valuable.
- **Dropout:** removing dropout lowered validation accuracy by 7.14 pp and also lowered training accuracy. This run does not establish overfitting as the cause; the optimization trajectory changed as well.
- **LSTM:** replacing the recurrent layer with mean pooling over non-padding embeddings reduced validation accuracy by only 0.44 pp. The simpler model was competitive within this training budget, but the experiment does not prove word order is unimportant.

### Sensitivity to LSTM width

| LSTM units | Trainable parameters | Val. BCE | Val. acc. (%) | Change (pp) |
|---|---:|---:|---:|---:|
| 8 | 642,377 | 0.5941 | 68.28 | -12.88 |
| 16 | 645,265 | 0.5470 | 73.18 | -7.98 |
| 32 | 652,577 | 0.4811 | 78.04 | -3.12 |
| 64 | 673,345 | 0.4415 | 81.16 | 0.00 |
| 128 | 739,457 | 0.5173 | 74.68 | -6.48 |

The score improved from 8 to 64 units; the smaller LSTMs may have lacked enough capacity. The 128-unit LSTM performed worse with more variable training and validation behavior. It may require a different optimization schedule or more epochs, so this result applies to the fixed training budget.

### Sensitivity to learning rate

| Learning rate | Val. BCE | Val. acc. (%) | Change (pp) |
|---|---:|---:|---:|
| 0.0003 | 0.5396 | 73.68 | -7.48 |
| 0.001 | 0.4415 | 81.16 | 0.00 |
| 0.003 | 0.4747 | 79.20 | -1.96 |

The baseline learning rate of 0.001 performed best. The smaller rate learned more slowly over five epochs, while a larger rate did not improve validation accuracy. The full baseline was reused in both sweeps.

### Test results

| Selected model | Validation accuracy (%) | Test BCE | Test accuracy (%) |
|---|---:|---:|---:|
| Full LSTM (64 units, learning rate 0.001) | 81.16 | 0.4309 | **81.248** |

The full model had the highest observed validation accuracy across the tested variants, so only this selected configuration was evaluated on the 25,000 test reviews. The test accuracy was close to its validation accuracy. These IMDb experiments use one fixed split and seed, and the conclusions are limited to the tested configurations and five-epoch training budget.

## How to Run
1. Upload `Tutorial_16_Colab.ipynb` to Google Colab.
2. Select Runtime → Change runtime type → T4 GPU.
3. Select Runtime → Run all to execute the 12 blocks in order.

The breast cancer data comes with scikit-learn and IMDb downloads automatically. No manual dataset upload is required. The same code can be run locally with `python Tutorial_16.py`. Leave `TUTORIAL16_FAST` unset for the full experiment; setting it to 1 runs a reduced smoke test only.

## Requirements
Python 3, PyTorch, NumPy, pandas, Matplotlib, scikit-learn and IPython. These are available in Google Colab.

## Output

### Ablation study
![Ablation study results](ablation_results.png)

### Sensitivity to learning rate and L2 penalty
![Hyperparameter sensitivity](hyperparameter_sensitivity.png)

### Robustness to model seed and input noise
![Seed and noise robustness](seed_and_noise_robustness.png)

### Input sensitivity (permutation importance)
![Permutation importance](permutation_importance.png)

### Task 1 – Hidden layer ablation
![Hidden layer comparison](task1_hidden_layer_ablation.png)

### Task 2 – Neuron sensitivity
![Neuron sensitivity](task2_neuron_sensitivity.png)

### Task 3 – IMDb case study ablation and sensitivity
![IMDb case study sensitivity](task3_case_study_sensitivity.png)
