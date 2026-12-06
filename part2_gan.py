"""
TP Generative AI - Partie 2 : DCGAN sur Abstract Art Gallery (Kaggle: bryanb/abstract-art-gallery)
Sur Kaggle : ajouter le dataset via "Add Data" -> il apparait dans /kaggle/input/abstract-art-gallery
Sur Colab  : telecharger avec kagglehub ou l'API Kaggle (voir README), puis ajuster DATA_DIR.
"""
# %% Imports & configuration
import os, glob, random
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.utils as vutils
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

SEED = 42
random.seed(SEED); torch.manual_seed(SEED); np.random.seed(SEED)

# --- GPU setting ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)


''' dans l'execution de ce script sur kaggle, fait une cell et execute ces 4 lignes pour upload data à partir kagglehub 
  et l'utilisé dans ce script

  
!pip install -q kagglehub
import kagglehub
path = kagglehub.dataset_download("bryanb/abstract-art-gallery")
print(path)
'''
DATA_DIR = "/kaggle/input/abstract-art-gallery"   # remplacer ce chemin par le variable path après l'execution de cell
OUT_DIR = "outputs_part2"; os.makedirs(OUT_DIR, exist_ok=True)

IMG_SIZE = 64
NZ = 100            # dimension du bruit latent
NGF = 64            # largeur du generateur
NDF = 64            # largeur du discriminateur
NC = 3              # canaux RGB
BATCH_SIZE = 64
EPOCHS = 100
LR = 2e-4
BETA1 = 0.5

# %% Dataset & DataLoader (recherche recursive des images)
class ImageFolderFlat(Dataset):
    def __init__(self, root, transform):
        exts = ("jpg", "jpeg", "png", "webp")
        self.files = sorted(f for e in exts for f in glob.glob(f"{root}/**/*.{e}", recursive=True))
        self.transform = transform
        print(f"{len(self.files)} images trouvees")

    def __len__(self): return len(self.files)

    def __getitem__(self, i):
        return self.transform(Image.open(self.files[i]).convert("RGB"))

tfm = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.CenterCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.5,) * 3, (0.5,) * 3),   # -> [-1, 1] (tanh en sortie du generateur)
])
dataset = ImageFolderFlat(DATA_DIR, tfm)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, drop_last=True)

real_batch = next(iter(loader))
plt.figure(figsize=(8, 8)); plt.axis("off"); plt.title("Images reelles")
plt.imshow(np.transpose(vutils.make_grid(real_batch[:64], padding=2, normalize=True), (1, 2, 0)))
plt.savefig(f"{OUT_DIR}/real_samples.png", dpi=150, bbox_inches="tight"); plt.show()


# %% Generateur
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(NZ, NGF * 8, 4, 1, 0, bias=False),       # 4x4
            nn.BatchNorm2d(NGF * 8), nn.ReLU(True),
            nn.ConvTranspose2d(NGF * 8, NGF * 4, 4, 2, 1, bias=False),  # 8x8
            nn.BatchNorm2d(NGF * 4), nn.ReLU(True),
            nn.ConvTranspose2d(NGF * 4, NGF * 2, 4, 2, 1, bias=False),  # 16x16
            nn.BatchNorm2d(NGF * 2), nn.ReLU(True),
            nn.ConvTranspose2d(NGF * 2, NGF, 4, 2, 1, bias=False),      # 32x32
            nn.BatchNorm2d(NGF), nn.ReLU(True),
            nn.ConvTranspose2d(NGF, NC, 4, 2, 1, bias=False),           # 64x64
            nn.Tanh(),
        )

    def forward(self, z): return self.net(z)


# %% Discriminateur
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(NC, NDF, 4, 2, 1, bias=False), nn.LeakyReLU(0.2, True),        # 32
            nn.Conv2d(NDF, NDF * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(NDF * 2), nn.LeakyReLU(0.2, True),                         # 16
            nn.Conv2d(NDF * 2, NDF * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(NDF * 4), nn.LeakyReLU(0.2, True),                         # 8
            nn.Conv2d(NDF * 4, NDF * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(NDF * 8), nn.LeakyReLU(0.2, True),                         # 4
            nn.Conv2d(NDF * 8, 1, 4, 1, 0, bias=False),                               # 1
            nn.Sigmoid(),
        )

    def forward(self, x): return self.net(x).view(-1)


def weights_init(m):
    name = m.__class__.__name__
    if "Conv" in name:
        nn.init.normal_(m.weight, 0.0, 0.02)
    elif "BatchNorm" in name:
        nn.init.normal_(m.weight, 1.0, 0.02); nn.init.zeros_(m.bias)


# %% Initialisation, loss, optimiseurs
G = Generator().to(device); D = Discriminator().to(device)
G.apply(weights_init); D.apply(weights_init)

criterion = nn.BCELoss()
optG = torch.optim.Adam(G.parameters(), lr=LR, betas=(BETA1, 0.999))
optD = torch.optim.Adam(D.parameters(), lr=LR, betas=(BETA1, 0.999))
fixed_noise = torch.randn(64, NZ, 1, 1, device=device)
REAL, FAKE = 0.9, 0.0   # one-sided label smoothing (0.9 au lieu de 1.0) pour stabiliser D

# %% Entrainement
G_losses, D_losses, D_x, D_Gz = [], [], [], []
snapshots = {}
for epoch in range(1, EPOCHS + 1):
    for real in loader:
        real = real.to(device); b = real.size(0)

        # (1) Mise a jour de D : maximiser log D(x) + log(1 - D(G(z)))
        D.zero_grad()
        out_real = D(real)
        loss_real = criterion(out_real, torch.full((b,), REAL, device=device))
        noise = torch.randn(b, NZ, 1, 1, device=device)
        fake = G(noise)
        out_fake = D(fake.detach())
        loss_fake = criterion(out_fake, torch.full((b,), FAKE, device=device))
        lossD = loss_real + loss_fake
        lossD.backward(); optD.step()

        # (2) Mise a jour de G : maximiser log D(G(z))
        G.zero_grad()
        out = D(fake)
        lossG = criterion(out, torch.ones(b, device=device))
        lossG.backward(); optG.step()

        G_losses.append(lossG.item()); D_losses.append(lossD.item())
        D_x.append(out_real.mean().item()); D_Gz.append(out.mean().item())

    print(f"[{epoch:03d}/{EPOCHS}] lossD={np.mean(D_losses[-len(loader):]):.3f} "
          f"lossG={np.mean(G_losses[-len(loader):]):.3f} "
          f"D(x)={np.mean(D_x[-len(loader):]):.3f} D(G(z))={np.mean(D_Gz[-len(loader):]):.3f}")

    if epoch in (1, 10, 25, 50, 75, 100) or epoch == EPOCHS:
        with torch.no_grad():
            img = G(fixed_noise).cpu()
        vutils.save_image(img, f"{OUT_DIR}/fake_epoch_{epoch:03d}.png", nrow=8, normalize=True, padding=2)
        snapshots[epoch] = img

torch.save(G.state_dict(), f"{OUT_DIR}/generator.pt")
torch.save(D.state_dict(), f"{OUT_DIR}/discriminator.pt")

# %% Evaluation : courbes
def smooth(x, k=50): return np.convolve(x, np.ones(k) / k, mode="valid")

fig, axs = plt.subplots(1, 2, figsize=(15, 4))
axs[0].plot(smooth(G_losses), label="Generator"); axs[0].plot(smooth(D_losses), label="Discriminator")
axs[0].set_title("Loss G et D (moyenne glissante)"); axs[0].set_xlabel("iteration"); axs[0].legend()
axs[1].plot(smooth(D_x), label="D(x) - images reelles"); axs[1].plot(smooth(D_Gz), label="D(G(z)) - images generees")
axs[1].axhline(0.5, color="gray", ls="--"); axs[1].set_title("Sorties du discriminateur")
axs[1].set_xlabel("iteration"); axs[1].legend()
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/gan_curves.png", dpi=150); plt.show()

# %% Evolution de la qualite au fil des epochs
fig, axs = plt.subplots(1, len(snapshots), figsize=(4 * len(snapshots), 4.5))
for a, (ep, img) in zip(np.atleast_1d(axs), snapshots.items()):
    a.imshow(np.transpose(vutils.make_grid(img[:16], nrow=4, padding=1, normalize=True), (1, 2, 0)))
    a.set_title(f"epoch {ep}"); a.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/evolution.png", dpi=150); plt.show()

# %% Generation de nouvelles images et comparaison avec les originales
G.eval()
with torch.no_grad():
    new = G(torch.randn(64, NZ, 1, 1, device=device)).cpu()
fig, axs = plt.subplots(1, 2, figsize=(16, 8))
axs[0].imshow(np.transpose(vutils.make_grid(real_batch[:64], padding=2, normalize=True), (1, 2, 0)))
axs[0].set_title("Originales"); axs[0].axis("off")
axs[1].imshow(np.transpose(vutils.make_grid(new, padding=2, normalize=True), (1, 2, 0)))
axs[1].set_title("Generees par le GAN"); axs[1].axis("off")
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/real_vs_fake.png", dpi=150); plt.show()

# %% Interpolation dans l'espace latent (bonus)
z0, z1 = torch.randn(1, NZ, 1, 1, device=device), torch.randn(1, NZ, 1, 1, device=device)
alphas = torch.linspace(0, 1, 10, device=device).view(-1, 1, 1, 1)
with torch.no_grad():
    interp = G(z0 * (1 - alphas) + z1 * alphas).cpu()
vutils.save_image(interp, f"{OUT_DIR}/interpolation.png", nrow=10, normalize=True, padding=2)

# %% (Optionnel) Metrique quantitative FID : pip install torch-fidelity
# Remarque : la "KL divergence" n'existe pas dans un GAN classique (pas d'encodeur / pas de prior explicite).
# On suit a la place : loss G, loss D, D(x), D(G(z)) et, si possible, le FID.