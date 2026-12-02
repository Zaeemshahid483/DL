# ===== Block 1: Import libraries =====
import time
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(42)
print('Device:', device)


# ===== Block 2: Load data set =====
# Load the MNIST dataset
train_set = datasets.MNIST(root='./data', train=True, download=True)
test_set = datasets.MNIST(root='./data', train=False, download=True)

# Normalize the images to be between 0 and 1
x_train = train_set.data.float() / 255.
x_test = test_set.data.float() / 255.
y_test = test_set.targets  # digit labels, only used to colour the VAE latent space

# Reshape the data to include the channel dimension (for grayscale images, channel = 1).
# PyTorch puts the channel first: (N, 1, 28, 28)
x_train = x_train.reshape(x_train.shape[0], 1, 28, 28)
x_test = x_test.reshape(x_test.shape[0], 1, 28, 28)
print('x_train:', tuple(x_train.shape), '| x_test:', tuple(x_test.shape))


# ===== Block 3: Add noise to the images =====
# Function to add random noise
def add_noise(images, noise_factor=0.5, seed=0):
    generator = torch.Generator().manual_seed(seed)
    noisy_images = images + noise_factor * torch.randn(images.shape, generator=generator)  # normal noise, mean 0, std 1
    noisy_images = noisy_images.clamp(0., 1.)  # Keep values between 0 and 1
    return noisy_images


# Add noise to training and test images
x_train_noisy = add_noise(x_train, seed=1)
x_test_noisy = add_noise(x_test, seed=2)


def psnr(a, b):
    # Peak signal-to-noise ratio in dB, averaged over the images (higher = closer to the clean image)
    mse = ((a - b) ** 2).flatten(1).mean(1).clamp(min=1e-10)
    return (10 * torch.log10(1 / mse)).mean().item()


print(f'Noisy test images: MSE {((x_test_noisy - x_test) ** 2).mean().item():.4f} | '
      f'PSNR {psnr(x_test_noisy, x_test):.2f} dB compared with the clean images')

plt.figure(figsize=(12, 3))
for i in range(6):
    plt.subplot(2, 6, i + 1)
    plt.imshow(x_test[i, 0], cmap='gray')
    plt.title('Clean')
    plt.axis('off')
    plt.subplot(2, 6, i + 7)
    plt.imshow(x_test_noisy[i, 0], cmap='gray')
    plt.title('Noisy')
    plt.axis('off')
plt.tight_layout()
plt.show()


# ===== Block 4: Build the denoising autoencoder =====
class DenoisingAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        # Define the encoder: convolutional layers for encoding
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                            # 28x28 -> 14x14
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2)                             # 14x14 -> 7x7: encoded = 64 x 7 x 7
        )
        # Define the decoder
        self.decoder = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2),                # 7x7 -> 14x14 (Keras UpSampling2D)
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2),                # 14x14 -> 28x28
            nn.Conv2d(32, 1, 3, padding=1), nn.Sigmoid()
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def summary(model):
    # Output shape and parameters of every layer, like Keras' model.summary()
    rows, hooks = [], []

    def hook(module, inputs, output):
        out = output[0] if isinstance(output, tuple) else output
        rows.append((module.__class__.__name__, tuple(out.shape), sum(p.numel() for p in module.parameters())))

    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.MaxPool2d, nn.Upsample, nn.Linear)):
            hooks.append(m.register_forward_hook(hook))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 1, 28, 28, device=next(model.parameters()).device))
    model.train(was_training)
    for h in hooks:
        h.remove()
    print(f"{'Layer':16} {'Output shape':>18} {'Params':>10}")
    for name, shape, params in rows:
        print(f"{name:16} {str(shape):>18} {params:10,}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")


# Define the model (compiled with Adam and binary cross-entropy in the training function below)
autoencoder = DenoisingAutoencoder().to(device)
summary(autoencoder)


# ===== Block 5: Train the autoencoder =====
def output_image(out):
    return out[0] if isinstance(out, tuple) else out  # the VAE also returns its mean and log-variance


def evaluate(model, x_in, x_target, batch_size=1000):
    # Loss (binary cross-entropy per pixel), MSE and PSNR of the outputs compared with the clean images
    model.eval()
    bce, outs = 0.0, []
    with torch.no_grad():
        for k in range(0, len(x_in), batch_size):
            xb, yb = x_in[k:k + batch_size].to(device), x_target[k:k + batch_size].to(device)
            out = output_image(model(xb))
            bce += F.binary_cross_entropy(out, yb, reduction='sum').item()
            outs.append(out.cpu())
    outs = torch.cat(outs)
    return {'bce': bce / x_in.numel(), 'mse': ((outs - x_target) ** 2).mean().item(), 'psnr': psnr(outs, x_target)}


def vae_loss(recon, target, mu, logvar):
    # Reconstruction loss + KL divergence between the encoder's distribution and a standard normal distribution
    rec = F.binary_cross_entropy(recon, target, reduction='sum') / len(target)
    kl = -0.5 * torch.sum(1 + logvar - mu ** 2 - logvar.exp()) / len(target)
    return rec, kl


def train(model, x_in, x_target, val_in, val_target, epochs=10, batch_size=128, lr=1e-3, print_every=1):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # 'adam' in Keras
    x_in, x_target = x_in.to(device), x_target.to(device)
    history = {'loss': [], 'val_loss': [], 'kl': []}
    start = time.time()
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(x_in), device=device)  # shuffle=True
        total, total_kl = 0.0, 0.0
        for k in range(0, len(x_in), batch_size):
            idx = order[k:k + batch_size]
            out = model(x_in[idx])
            if isinstance(out, tuple):  # variational autoencoder
                rec, kl = vae_loss(*out[:1], x_target[idx], *out[1:])
                loss = rec + kl
                total += rec.item() * len(idx) / 784
                total_kl += kl.item() * len(idx)
            else:
                loss = F.binary_cross_entropy(out, x_target[idx])
                total += loss.item() * len(idx)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        val = evaluate(model, val_in, val_target)
        history['loss'].append(total / len(x_in))
        history['val_loss'].append(val['bce'])
        history['kl'].append(total_kl / len(x_in))
        if epoch == 0 or (epoch + 1) % print_every == 0:
            extra = f" - KL: {history['kl'][-1]:.2f}" if history['kl'][-1] else ''
            print(f"Epoch {epoch + 1}/{epochs} - loss: {history['loss'][-1]:.4f} - val_loss: {val['bce']:.4f}{extra}")
    history['time'] = time.time() - start
    return history


# Train the autoencoder: noisy images as input, clean images as the target
history = train(autoencoder, x_train_noisy, x_train, x_test_noisy, x_test, epochs=10, batch_size=128)
print(f"Training time: {history['time']:.1f} s")


# ===== Block 6: Visualize the results =====
def predict(model, x, batch_size=1000):
    model.eval()
    with torch.no_grad():
        return torch.cat([output_image(model(x[k:k + batch_size].to(device))).cpu() for k in range(0, len(x), batch_size)])


scores = evaluate(autoencoder, x_test_noisy, x_test)
print(f"Test loss: {scores['bce']:.4f} | MSE: {scores['mse']:.5f} | PSNR: {psnr(x_test_noisy, x_test):.2f} dB (noisy)"
      f" -> {scores['psnr']:.2f} dB (denoised)")

# Reconstruct noisy images
decoded_imgs = predict(autoencoder, x_test_noisy[:10])

# Plot some of the noisy and reconstructed images
n = 10  # Number of images to display
plt.figure(figsize=(20, 4))
for i in range(n):
    # Display noisy images
    ax = plt.subplot(2, n, i + 1)
    plt.imshow(x_test_noisy[i].reshape(28, 28), cmap='gray')
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    # Display reconstructed images
    ax = plt.subplot(2, n, i + 1 + n)
    plt.imshow(decoded_imgs[i].reshape(28, 28), cmap='gray')
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

plt.show()


# ===== Block 7: Task 1 - Implement the deep autoencoder =====
class DeepDenseAE(nn.Module):
    # Deep fully connected autoencoder: 784 -> 512 -> 256 -> 128 -> 256 -> 512 -> 784
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(128, 256), nn.ReLU(),
            nn.Linear(256, 512), nn.ReLU(),
            nn.Linear(512, 784), nn.Sigmoid(),
            nn.Unflatten(1, (1, 28, 28))
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def conv_bn(in_ch, out_ch):
    return [nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU()]


def up_bn(in_ch, out_ch):
    # Transposed convolution that doubles the size of the feature map
    return [nn.ConvTranspose2d(in_ch, out_ch, 3, stride=2, padding=1, output_padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU()]


class DeepConvAE(nn.Module):
    # Deep convolutional autoencoder: two convolutions per level, batch normalization, transposed convolutions
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            *conv_bn(1, 32), *conv_bn(32, 32), nn.MaxPool2d(2),     # 28 -> 14
            *conv_bn(32, 64), *conv_bn(64, 64), nn.MaxPool2d(2)     # 14 -> 7
        )
        self.decoder = nn.Sequential(
            *up_bn(64, 64), *conv_bn(64, 64),                       # 7 -> 14
            *up_bn(64, 32), *conv_bn(32, 32),                       # 14 -> 28
            nn.Conv2d(32, 1, 3, padding=1), nn.Sigmoid()
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


results, models_trained, histories = {}, {}, {}
results['Denoising AE (tutorial)'] = {'params': sum(p.numel() for p in autoencoder.parameters()),
                                      'time': history['time'], 'epochs': 10, **scores}
models_trained['Denoising AE (tutorial)'] = autoencoder
histories['Denoising AE (tutorial)'] = history


def run(name, build, epochs=10):
    set_seed(42)
    model = build().to(device)
    print(f"\nTraining: {name} ({sum(p.numel() for p in model.parameters()):,} parameters)")
    h = train(model, x_train_noisy, x_train, x_test_noisy, x_test, epochs=epochs, print_every=2 if epochs <= 10 else 5)
    s = evaluate(model, x_test_noisy, x_test)
    results[name] = {'params': sum(p.numel() for p in model.parameters()), 'time': h['time'], 'epochs': epochs, **s}
    models_trained[name] = model
    histories[name] = h
    print(f"Test loss: {s['bce']:.4f} | MSE: {s['mse']:.5f} | PSNR: {s['psnr']:.2f} dB | time: {h['time']:.1f} s")
    return model


deep_dense = run('Deep dense AE', DeepDenseAE)
summary(deep_dense)
deep_conv = run('Deep conv AE + BN', DeepConvAE)
summary(deep_conv)


# ===== Block 8: Task 2 - Implement the variational autoencoder =====
class VAE(nn.Module):
    # The encoder outputs the mean and log-variance of a normal distribution for every image.
    # A latent vector z is sampled from it (reparameterization trick) and decoded into an image.
    def __init__(self, latent_dim=2):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.ReLU(),    # 28 -> 14
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),   # 14 -> 7
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256), nn.ReLU()
        )
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.ReLU(),
            nn.Linear(256, 64 * 7 * 7), nn.ReLU(),
            nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),  # 7 -> 14
            nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1),              # 14 -> 28
            nn.Sigmoid()
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std  # z = mean + std x random noise

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar) if self.training else mu  # the mean is used when testing
        return self.decoder(z), mu, logvar


# VAE with a 2-number latent space (so it can be plotted) and with 16 numbers (sharper images)
vae2 = run('VAE (latent 2)', lambda: VAE(2), epochs=20)
summary(vae2)
vae16 = run('VAE (latent 16)', lambda: VAE(16), epochs=20)


# ===== Block 9: Task 2 - Visualize the VAE: latent space and generated digits =====
# a) Where the VAE puts the test digits in its 2-number latent space
vae2.eval()
with torch.no_grad():
    mu, _ = vae2.encode(x_test_noisy[:5000].to(device))
mu = mu.cpu().numpy()
plt.figure(figsize=(16, 7))
plt.subplot(1, 2, 1)
sc = plt.scatter(mu[:, 0], mu[:, 1], c=y_test[:5000].numpy(), cmap='tab10', s=4)
plt.colorbar(sc, ticks=range(10), label='Digit')
plt.title('VAE latent space: 5,000 test digits (latent 2)')
plt.xlabel('z[0]')
plt.ylabel('z[1]')
plt.grid(alpha=0.3)

# b) Digits generated from a grid of points in the latent space
n, span = 15, 2.5
grid = np.linspace(-span, span, n)
canvas = np.zeros((28 * n, 28 * n))
with torch.no_grad():
    for r, yv in enumerate(grid[::-1]):
        z = torch.tensor([[xv, yv] for xv in grid], dtype=torch.float32, device=device)
        imgs = vae2.decoder(z).cpu().numpy()[:, 0]
        for c in range(n):
            canvas[r * 28:(r + 1) * 28, c * 28:(c + 1) * 28] = imgs[c]
plt.subplot(1, 2, 2)
plt.imshow(canvas, cmap='gray', extent=[-span, span, -span, span])
plt.title('Digits generated from a grid of latent points')
plt.xlabel('z[0]')
plt.ylabel('z[1]')
plt.tight_layout()
plt.show()

# c) Brand-new digits: random latent vectors from a standard normal distribution, decoded by the VAE
set_seed(7)
plt.figure(figsize=(16, 3.6))
for r, (name, model) in enumerate([('VAE latent 2', vae2), ('VAE latent 16', vae16)]):
    with torch.no_grad():
        samples = model.decoder(torch.randn(10, model.latent_dim, device=device)).cpu()
    for c in range(10):
        ax = plt.subplot(2, 10, r * 10 + c + 1)
        plt.imshow(samples[c, 0], cmap='gray')
        ax.set_xticks([])
        ax.set_yticks([])
        if c == 0:
            ax.set_ylabel(name, rotation=0, ha='right', va='center')
plt.suptitle('New digits generated by the VAEs from random latent vectors')
plt.tight_layout()
plt.show()


# ===== Block 10: Compare all models =====
print(f"Noisy test images: PSNR {psnr(x_test_noisy, x_test):.2f} dB\n")
print(f"{'Model':26} {'Parameters':>11} {'Epochs':>7} {'Loss':>7} {'MSE':>8} {'PSNR (dB)':>10} {'Time (s)':>9}")
for name, r in results.items():
    print(f"{name:26} {r['params']:11,} {r['epochs']:7} {r['bce']:7.4f} {r['mse']:8.5f} {r['psnr']:10.2f} {r['time']:9.1f}")

names = list(models_trained)
idx = list(range(10))
outs = {n: predict(models_trained[n], x_test_noisy[idx]) for n in names}
rows = [('Noisy input', x_test_noisy[idx])] + [(f"{n} ({results[n]['psnr']:.1f} dB)", outs[n]) for n in names] + \
       [('Original', x_test[idx])]
fig, axes = plt.subplots(len(rows), 10, figsize=(16, 1.75 * len(rows)))
for r, (label, imgs) in enumerate(rows):
    for c in range(10):
        axes[r, c].imshow(imgs[c, 0], cmap='gray', vmin=0, vmax=1)
        axes[r, c].set_xticks([])
        axes[r, c].set_yticks([])
    axes[r, 0].set_ylabel(label, rotation=0, ha='right', va='center', fontsize=9)
plt.suptitle('Denoising the test images with each model')
plt.tight_layout()
plt.show()

# How well do the models remove noise levels they were not trained on? (all were trained with 0.5)
noise_levels = [0.25, 0.5, 0.75, 1.0]
level_psnr = {n: [] for n in ['Noisy input'] + names}
for f in noise_levels:
    noisy = add_noise(x_test, noise_factor=f, seed=3)
    level_psnr['Noisy input'].append(psnr(noisy, x_test))
    for n in names:
        level_psnr[n].append(evaluate(models_trained[n], noisy, x_test)['psnr'])

print(f"\nPSNR (dB) for different noise levels (models trained with noise factor 0.5):")
print(f"{'Model':26}" + ''.join(f"{f:>9}" for f in noise_levels))
for n, vals in level_psnr.items():
    print(f"{n:26}" + ''.join(f"{v:9.2f}" for v in vals))

plt.figure(figsize=(9, 5))
for n, vals in level_psnr.items():
    plt.plot(noise_levels, vals, marker='o', linestyle='--' if n == 'Noisy input' else '-', label=n)
plt.axvline(0.5, color='gray', linestyle=':', label='Training noise level')
plt.title('Denoising quality at different noise levels')
plt.xlabel('Noise factor')
plt.ylabel('PSNR (dB)')
plt.legend(fontsize=8)
plt.grid()
plt.show()

fig, axes = plt.subplots(3, len(noise_levels) * 2, figsize=(16, 6))
best = max(names, key=lambda n: results[n]['psnr'])
for k, f in enumerate(noise_levels):
    noisy = add_noise(x_test[:3], noise_factor=f, seed=3)
    out = predict(models_trained[best], noisy)
    for r in range(3):
        axes[r, 2 * k].imshow(noisy[r, 0], cmap='gray', vmin=0, vmax=1)
        axes[r, 2 * k + 1].imshow(out[r, 0], cmap='gray', vmin=0, vmax=1)
    axes[0, 2 * k].set_title(f'Noise {f}', fontsize=10)
    axes[0, 2 * k + 1].set_title('Denoised', fontsize=10)
for ax in axes.flat:
    ax.axis('off')
plt.suptitle(f'{best} on different noise levels')
plt.tight_layout()
plt.show()
