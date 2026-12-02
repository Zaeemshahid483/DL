# Tutorial 13 – Denoising Autoencoders

## Objective
Understand the architecture of denoising autoencoders, implement one, and visualize its results. Then implement a deep autoencoder and a variational autoencoder.

A **denoising autoencoder** is an autoencoder that gets a *corrupted* image as input but is trained to output the *clean* image. To do this it cannot just copy its input: it has to learn what digits really look like, so that it can separate the digit from the noise.

The tutorial was given in TensorFlow/Keras and has been implemented here in **PyTorch**.

## Files
| File | Description |
|---|---|
| `Tutorial_13.py` | Complete code, split into numbered blocks |
| `Tutorial_13_Colab.ipynb` | The same code as a Colab notebook, with outputs |
| `*.png` | Output plots |

## Tutorial Steps
**Data and noise:** the MNIST handwritten digits, normalized to [0, 1], with a channel dimension added. Random normal noise multiplied by a noise factor of 0.5 was added to every training and test image, and the result was clipped to [0, 1]. The noise is strong: the noisy test images have a **PSNR of only 9.38 dB** compared with the clean images. PSNR (peak signal-to-noise ratio) measures how close an image is to the clean one: higher is better, and every 10 dB means 10 times less error.

**Denoising autoencoder:** the same layers as the tutorial (**74,497 parameters**). The encoder has Conv 32 → MaxPool → Conv 64 → MaxPool (28×28 → 7×7), and the decoder has Conv 64 → UpSample → Conv 32 → UpSample → Conv 1 with a sigmoid.

**Training and results:** Adam and binary cross-entropy, 10 epochs, batch size 128, with the **noisy images as input and the clean images as the target** (31 s on a T4 GPU).

| | Loss | MSE | PSNR |
|---|---|---|---|
| Noisy test images | – | 0.1155 | 9.38 dB |
| **Denoised by the autoencoder** | 0.0955 | 0.0108 | **20.00 dB** |

The autoencoder reduced the error **10.7 times**. The denoised digits are clean and easy to read, although some fine details are lost, such as the thin top stroke of the 5 and the small dent in the 0.

## Task 1 – Implement the deep autoencoder
Two deep autoencoders were trained as denoisers with the same data and settings as the tutorial's model (10 epochs):
- **Deep dense autoencoder:** fully connected layers 784 → 512 → 256 → 128 → 256 → 512 → 784.
- **Deep convolutional autoencoder:** two convolutions per level, batch normalization, and transposed convolutions for upsampling.

| Model | Parameters | Loss | MSE | PSNR (dB) | Time (s) |
|---|---|---|---|---|---|
| Denoising AE (tutorial) | 74,497 | 0.0955 | 0.01084 | 20.00 | 31 |
| Deep dense AE | 1,132,944 | 0.1169 | 0.01788 | 17.98 | 12 |
| **Deep conv AE + BN** | 167,233 | **0.0905** | **0.00934** | **20.66** | 90 |

- **The deep convolutional autoencoder was the best denoiser** (20.66 dB). Its extra layers and batch normalization gave sharper digits than the tutorial's model, and it learned faster: after only 1 epoch, its validation loss (0.0959) was already as good as the tutorial model's after 9 epochs.
- **The deep dense autoencoder was the weakest**, even with 15 times more parameters than the tutorial's model. Its digits are blurry, and some changed shape (the 5 started to look like a 6). Dense layers treat the image as a flat list of pixels, while convolutional layers use the fact that neighbouring pixels belong together, which matters a lot when separating strokes from noise.

## Task 2 – Implement the variational autoencoder
In a normal autoencoder, the encoder turns each image into one point in the latent space. In a **variational autoencoder (VAE)**, the encoder outputs a *normal distribution* (a mean and a variance) for each image, and a point is sampled from it (the *reparameterization trick*). The loss has two parts: the reconstruction error, and the **KL divergence**, which pushes all these distributions towards a standard normal distribution. This makes the latent space smooth and continuous, so the decoder can **generate new digits** from random points.

The VAE was trained on the same noisy-to-clean task for 20 epochs, with two latent sizes:

| Model | Parameters | Loss | MSE | PSNR (dB) | KL divergence |
|---|---|---|---|---|---|
| VAE (latent 2) | 1,648,389 | 0.1853 | 0.04146 | 14.43 | 6.4 |
| VAE (latent 16) | 1,659,169 | 0.1108 | 0.01590 | 18.51 | 19.4 |

- **Latent space:** with 2 latent numbers, the test digits can be plotted. The VAE groups each digit in its own region: 0s at the top, 1s at the bottom and 7s on the left. Digits with similar shapes overlap, such as 4 and 9, and 3, 5 and 8 in the middle.
- **Generated grid:** decoding a grid of latent points gives digits that **change smoothly into one another** (7 into 1, 0 into 6, 9 into 7). This shows the latent space is continuous: every point between two digits decodes into a sensible image.
- **New digits:** decoding random latent vectors gives brand-new digits that are not in MNIST. With 2 latent numbers they are often blurry; with 16 numbers the strokes are sharper and more varied, although some samples are not clearly any digit.
- **Denoising:** the VAEs denoise less sharply than the normal autoencoders. With 2 latent numbers the VAE often confuses similar digits (2 → 8, 4 → 9, 5 → 8), because two numbers are not enough to store the exact shape. With 16 numbers it reaches 18.51 dB. The noise in the latent space and the KL loss make reconstructions smoother; this is the price a VAE pays for being able to generate new images.

## Comparison at different noise levels
All models were trained with a noise factor of 0.5 and then tested with other noise levels:

| PSNR (dB) | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|
| Noisy input | 14.86 | 9.38 | 7.10 | 5.99 |
| Denoising AE (tutorial) | 22.88 | 20.02 | 16.39 | 13.71 |
| Deep dense AE | 18.51 | 17.97 | 16.03 | **14.38** |
| Deep conv AE + BN | **23.65** | **20.68** | **16.53** | 13.61 |
| VAE (latent 2) | 14.60 | 14.42 | 13.37 | 12.19 |
| VAE (latent 16) | 19.46 | 18.52 | 15.97 | 13.41 |

- Every model improved the images at every noise level, even at noise levels it was never trained on.
- **With light and medium noise, the deep convolutional autoencoder was the best.**
- **With very heavy noise (1.0), the convolutional models started to invent strokes**, for example turning a 2 into something like an 8, and the deep dense autoencoder became the best. Its outputs are always smooth, digit-like shapes, so it is less fooled by noise but also less detailed.
- The VAE with 2 latent numbers changed the least with the noise level, but it was the least accurate at every level except the heaviest.

## How to Run
In Google Colab, select **Runtime → Change runtime type → T4 GPU**, upload `Tutorial_13_Colab.ipynb` (File → Upload notebook) and run all cells. MNIST is downloaded automatically.

## Requirements
Python 3, PyTorch, torchvision, NumPy, Matplotlib (all preinstalled in Google Colab)

## Output

### Clean and noisy images
![Noisy images](noisy_images.png)

### Tutorial: noisy images (top) and denoised images (bottom)
![Tutorial denoising](tutorial_denoising.png)

### Task 2 – VAE latent space and digits generated from a grid of latent points
![VAE latent space](task2_vae_latent_space.png)

### Task 2 – New digits generated by the VAEs
![VAE generated digits](task2_vae_generated_digits.png)

### Denoising the test images with each model
![Comparison](comparison_denoising.png)

### Denoising quality at different noise levels
![Noise levels](comparison_noise_levels.png)

### Best model on different noise levels
![Best model on different noise levels](comparison_best_model_noise_levels.png)
