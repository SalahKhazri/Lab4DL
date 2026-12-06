"""
TP Generative AI - Partie 1 : Auto-encoder (AE) et Variational Auto-encoder (VAE) sur MNIST
Colab / Kaggle : copier chaque bloc "# %%" dans une cellule de notebook, ou lancer le fichier tel quel.
"""
# %% Imports & configuration
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
import os

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Hyper-parametres (voir README pour la justification)
LATENT_DIM = 2        # 2 => on peut tracer directement l'espace latent
HIDDEN_DIM = 512
BATCH_SIZE = 128
LR = 1e-3
EPOCHS = 20
BETA = 1.0            # poids du terme KL dans le VAE (beta-VAE si != 1)
OUT_DIR = "outputs_part1"
os.makedirs(OUT_DIR, exist_ok=True)

# %% Donnees MNIST (telechargees automatiquement par torchvision,
# c'est le meme jeu de donnees que sur Kaggle)
tfm = transforms.ToTensor()  # pixels dans [0,1]
train_ds = datasets.MNIST("./data", train=True, download=True, transform=tfm)
test_ds = datasets.MNIST("./data", train=False, download=True, transform=tfm)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)


# %% Modeles
class AutoEncoder(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM, hidden=HIDDEN_DIM):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, hidden), nn.ReLU(),
            nn.Linear(hidden, 256), nn.ReLU(),
            nn.Linear(256, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.ReLU(),
            nn.Linear(256, hidden), nn.ReLU(),
            nn.Linear(hidden, 784), nn.Sigmoid(),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z).view(-1, 1, 28, 28), z


class VAE(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM, hidden=HIDDEN_DIM):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, hidden), nn.ReLU(),
            nn.Linear(hidden, 256), nn.ReLU(),
        )
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)
        self.dec = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.ReLU(),
            nn.Linear(256, hidden), nn.ReLU(),
            nn.Linear(hidden, 784), nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.enc(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)   # z = mu + sigma * eps

    def decode(self, z):
        return self.dec(z).view(-1, 1, 28, 28)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def vae_loss(recon, x, mu, logvar, beta=BETA):
    rec = F.binary_cross_entropy(recon, x, reduction="sum")
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return rec + beta * kl, rec, kl


# %% Entrainement
def train_ae(epochs=EPOCHS):
    model = AutoEncoder().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    hist = {"train": [], "test": []}
    for ep in range(1, epochs + 1):
        model.train(); tot = 0
        for x, _ in train_loader:
            x = x.to(device)
            recon, _ = model(x)
            loss = F.binary_cross_entropy(recon, x, reduction="sum")
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        model.eval(); tt = 0
        with torch.no_grad():
            for x, _ in test_loader:
                x = x.to(device)
                tt += F.binary_cross_entropy(model(x)[0], x, reduction="sum").item()
        hist["train"].append(tot / len(train_ds)); hist["test"].append(tt / len(test_ds))
        print(f"[AE] epoch {ep:02d} train={hist['train'][-1]:.2f} test={hist['test'][-1]:.2f}")
    return model, hist


def train_vae(epochs=EPOCHS):
    model = VAE().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    hist = {"train": [], "test": [], "rec": [], "kl": []}
    for ep in range(1, epochs + 1):
        model.train(); tot = rec_t = kl_t = 0
        for x, _ in train_loader:
            x = x.to(device)
            recon, mu, logvar = model(x)
            loss, rec, kl = vae_loss(recon, x, mu, logvar)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); rec_t += rec.item(); kl_t += kl.item()
        model.eval(); tt = 0
        with torch.no_grad():
            for x, _ in test_loader:
                x = x.to(device)
                r, mu, lv = model(x)
                tt += vae_loss(r, x, mu, lv)[0].item()
        n = len(train_ds)
        hist["train"].append(tot / n); hist["rec"].append(rec_t / n)
        hist["kl"].append(kl_t / n); hist["test"].append(tt / len(test_ds))
        print(f"[VAE] epoch {ep:02d} loss={tot/n:.2f} rec={rec_t/n:.2f} kl={kl_t/n:.2f} test={hist['test'][-1]:.2f}")
    return model, hist


ae, ae_hist = train_ae()
vae, vae_hist = train_vae()
torch.save(ae.state_dict(), f"{OUT_DIR}/ae.pt")
torch.save(vae.state_dict(), f"{OUT_DIR}/vae.pt")

# %% Evaluation : courbes de loss / KL
fig, axs = plt.subplots(1, 3, figsize=(16, 4))
axs[0].plot(ae_hist["train"], label="train"); axs[0].plot(ae_hist["test"], label="test")
axs[0].set_title("AE - reconstruction loss (BCE / image)"); axs[0].legend()
axs[1].plot(vae_hist["train"], label="train"); axs[1].plot(vae_hist["test"], label="test")
axs[1].set_title("VAE - loss totale (ELBO negatif)"); axs[1].legend()
axs[2].plot(vae_hist["rec"], label="reconstruction"); axs[2].plot(vae_hist["kl"], label="KL divergence")
axs[2].set_title("VAE - composantes de la loss"); axs[2].legend()
for a in axs: a.set_xlabel("epoch")
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/loss_curves.png", dpi=150); plt.show()

# %% Reconstructions : original / AE / VAE
x, y = next(iter(test_loader)); x = x.to(device)
with torch.no_grad():
    r_ae, _ = ae(x); r_vae, _, _ = vae(x)
n = 10
fig, axs = plt.subplots(3, n, figsize=(15, 5))
for i in range(n):
    for row, (img, name) in enumerate([(x, "Original"), (r_ae, "AE"), (r_vae, "VAE")]):
        axs[row, i].imshow(img[i, 0].cpu(), cmap="gray"); axs[row, i].axis("off")
        if i == 0: axs[row, i].set_title(name, loc="left")
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/reconstructions.png", dpi=150); plt.show()

# %% Espace latent (2D) des deux modeles
def collect_latent(model, is_vae):
    zs, ys = [], []
    model.eval()
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            z = model.encode(x)[0] if is_vae else model.encoder(x)
            zs.append(z.cpu()); ys.append(y)
    return torch.cat(zs).numpy(), torch.cat(ys).numpy()

z_ae, y_ae = collect_latent(ae, False)
z_vae, y_vae = collect_latent(vae, True)
fig, axs = plt.subplots(1, 2, figsize=(14, 6))
for a, z, yy, t in [(axs[0], z_ae, y_ae, "Espace latent - AE"), (axs[1], z_vae, y_vae, "Espace latent - VAE")]:
    sc = a.scatter(z[:, 0], z[:, 1], c=yy, cmap="tab10", s=3, alpha=0.7)
    a.set_title(t); a.set_xlabel("z1"); a.set_ylabel("z2")
fig.colorbar(sc, ax=axs, label="chiffre")
plt.savefig(f"{OUT_DIR}/latent_space.png", dpi=150, bbox_inches="tight"); plt.show()

# %% Generation / manifold : decoder une grille de points de l'espace latent
def plot_manifold(model, title, lim=3, n=20, fname="manifold.png"):
    grid = np.zeros((28 * n, 28 * n))
    xs = np.linspace(-lim, lim, n); ys = np.linspace(lim, -lim, n)
    model.eval()
    with torch.no_grad():
        for i, yv in enumerate(ys):
            for j, xv in enumerate(xs):
                z = torch.tensor([[xv, yv]], dtype=torch.float32, device=device)
                grid[i*28:(i+1)*28, j*28:(j+1)*28] = model.decode(z)[0, 0].cpu().numpy()
    plt.figure(figsize=(8, 8)); plt.imshow(grid, cmap="gray"); plt.axis("off"); plt.title(title)
    plt.savefig(f"{OUT_DIR}/{fname}", dpi=150, bbox_inches="tight"); plt.show()

plot_manifold(vae, "VAE - manifold latent (decodage d'une grille)", lim=3, fname="vae_manifold.png")
class AEDecodeWrapper:
    """Petit adaptateur pour reutiliser plot_manifold avec l'AE."""
    def eval(self): ae.eval()
    def decode(self, z): return ae.decoder(z).view(-1, 1, 28, 28)

plot_manifold(AEDecodeWrapper(), "AE - decodage d'une grille (zones vides = pas de structure)",
              lim=float(np.abs(z_ae).max()), fname="ae_manifold.png")

# %% Generation d'echantillons VAE : z ~ N(0, I)
with torch.no_grad():
    samples = vae.decode(torch.randn(64, LATENT_DIM, device=device)).cpu()
fig, axs = plt.subplots(4, 16, figsize=(16, 4))
for k, a in enumerate(axs.flat):
    a.imshow(samples[k, 0], cmap="gray"); a.axis("off")
plt.suptitle("Chiffres generes par le VAE (z ~ N(0,I))")
plt.savefig(f"{OUT_DIR}/vae_samples.png", dpi=150, bbox_inches="tight"); plt.show()