# TP – Generative AI avec PyTorch : AE, VAE et GAN

**Objectif** : se familiariser avec PyTorch en construisant un Auto-encoder (AE), un Variational Auto-encoder (VAE) et un GAN.

**Outils** : PyTorch, Google Colab / Kaggle (GPU), GitHub.

## Structure du dépôt

```
├── part1_ae_vae.py        # AE + VAE sur MNIST
├── part2_gan.py           # DCGAN sur Abstract Art Gallery
├── outputs_part1/         # courbes, reconstructions, espace latent
├── outputs_part2/         # courbes GAN, images générées
└── README.md
```

## Partie 1 – AE et VAE (MNIST)

### Architectures
- **AE** : MLP 784 → 512 → 256 → 2 (encodeur) puis 2 → 256 → 512 → 784 (décodeur, sigmoïde). Loss : BCE.
- **VAE** : même squelette, l'encodeur produit `mu` et `logvar` (dim. 2), astuce de reparamétrisation `z = mu + σ·ε`.
  Loss = BCE (reconstruction) + β·KL(q(z|x) ‖ N(0,I)).

### Hyper-paramètres retenus
| Paramètre | Valeur | Justification |
|---|---|---|
| Dimension latente | 2 | permet de visualiser directement l'espace latent |
| Optimiseur | Adam, lr = 1e-3 | convergence rapide et stable |
| Batch size | 128 | bon compromis vitesse / stabilité du gradient |
| Epochs | 20 | les courbes test se stabilisent |
| β (KL) | 1 | VAE standard |

> À compléter : tableau des essais (ex. latent 2/8/16, lr 1e-2/1e-3/1e-4) avec la loss test obtenue.

### Résultats
<!-- Insérer : outputs_part1/loss_curves.png, reconstructions.png, latent_space.png, vae_manifold.png, vae_samples.png -->

![loss](outputs_part1/loss_curves.png)
![latent](outputs_part1/latent_space.png)

### Conclusions (à adapter à vos résultats)
- L'AE atteint une meilleure reconstruction (pas de contrainte de régularisation), mais son espace latent est irrégulier : classes séparées mais avec des « trous » ; décoder un point au hasard donne souvent un résultat incohérent.
- Le VAE a une loss de reconstruction légèrement plus élevée, car le terme KL force l'espace latent à ressembler à N(0,I). En contrepartie l'espace est continu et compact, ce qui permet de **générer** de nouveaux chiffres et d'interpoler entre classes.
- La KL augmente au début (l'encodeur apprend à encoder de l'information) puis se stabilise : compromis reconstruction / régularisation.

## Partie 2 – GAN (Abstract Art Gallery)

### Architecture (DCGAN)
- **Générateur** : bruit z ∈ R¹⁰⁰ → 5 × ConvTranspose2d (BatchNorm + ReLU, Tanh en sortie) → image 64×64×3.
- **Discriminateur** : 5 × Conv2d (BatchNorm + LeakyReLU 0.2, Sigmoïde en sortie).
- **Loss** : Binary Cross-Entropy. Initialisation N(0, 0.02).
- **Optimiseurs** : Adam (lr = 2e-4, β1 = 0.5) pour G et D.
- **Stabilisation** : label smoothing (vrai = 0.9), augmentation par flip horizontal.
- **GPU** : `torch.device("cuda")`. Images redimensionnées en 64×64 et normalisées dans [-1, 1].

### Résultats
![curves](outputs_part2/gan_curves.png)
![real vs fake](outputs_part2/real_vs_fake.png)

### Évaluation
- Suivi de loss G, loss D, D(x) et D(G(z)). Un entraînement sain garde D(x) et D(G(z)) autour de 0.5–0.7 / 0.3–0.5 sans divergence.
- La divergence KL n'existe pas dans un GAN classique (pas d'encodeur ni de prior explicite) ; on la remplace par les courbes ci-dessus et, en option, le FID.
- Comparaison qualitative : les images générées reproduisent les palettes de couleurs et les textures globales, mais manquent de détails fins ; limites : petit dataset, résolution 64×64, risque de mode collapse.

## Synthèse personnelle
*(à rédiger avec vos mots, 5-10 lignes — exemples de points : fonctionnement de l'encodeur/décodeur, astuce de reparamétrisation, rôle du terme KL, jeu minimax G/D, difficulté de stabiliser un GAN, importance du GPU et des hyper-paramètres.)*

## Exécution
```bash
pip install torch torchvision matplotlib pillow
python part1_ae_vae.py
python part2_gan.py   # nécessite le dataset Kaggle (voir DATA_DIR)
```
Téléchargement du dataset sur Colab :
```python
import kagglehub
DATA_DIR = kagglehub.dataset_download("bryanb/abstract-art-gallery")
```