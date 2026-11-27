# SurfaceGuard AI: Complete Viva Guide (retake edition)

**Examiner feedback to fix:** (1) basic concepts: learning rate, optimizers, gradient descent, schedulers, models; (2) the problem statement: *what exactly are we classifying?*; (3) `zero_grad()` versus gradient accumulation; (4) deep code questions: "count defects per class", "write the scratch model class".

**How to read this file**
- **Part 1:** the problem, answered in the examiner's exact words.
- **Part 2:** deep learning basics, built from zero (gradient descent → optimizers → learning rate → schedulers → `zero_grad` and accumulation).
- **Part 3:** the models and every training trick.
- **Part 4:** the v3 notebook, line by line, with the purpose of every step.
- **Part 5:** coding questions you were asked, with full answers.
- **Part 6:** probable coding questions with answers.
- **Part 7:** probable theory questions with answers.
- **Part 8:** how to behave in the viva, and a last-night checklist.

Read Parts 1, 2 and 4 twice. Those are where you lost marks.

---

# PART 1: The problem statement (say this confidently)

## 1.1 One-sentence answer
> "Given a 128 × 800 grayscale photo of an industrial surface, for **each of the 4 defect types** I predict, **for every pixel**, whether that pixel belongs to that defect. The result is a mask per defect type, submitted in run-length-encoded form."

## 1.2 "What exactly are you classifying?" (the question you could not answer)
We are **not** classifying whole images into one label. We are classifying **every pixel** (this is called **semantic segmentation**).

- An image has 128 × 800 = **102,400 pixels**.
- There are **4 defect types**. For each type we make an independent yes/no decision at every pixel: "is this pixel defect_a? is it defect_b? ..."
- So the output is **4 × 128 × 800 = 409,600 yes/no decisions per image**.
- Because the four decisions are independent, one pixel could in principle be several types, and one image can contain several types. That is **multi-label** (this is why we use sigmoid, not softmax).

So the correct wording is: **"multi-label, pixel-wise binary classification (semantic segmentation)"**.

On top of that, our model has a small **image-level classification head** that answers "does this image contain defect k anywhere?" (4 yes/no answers per image). It is a helper used to remove false alarms. That head is the only place where we classify a whole image.

## 1.3 Input, output, data
| Item | Value |
|---|---|
| Input | one grayscale image, 128 × 800 pixels |
| Labels in `train.csv` | `image_id`, `defect_type`, `mask_rle`, `width`, `height` |
| Rows | 45,572 = 11,393 images × 4 defect types |
| Test | hidden images; we upload `submission.csv` with the same row structure |
| Output we must produce | for every (image, defect type) row, an RLE string (empty if no defect) |

## 1.4 The mask and RLE
A **mask** is a 128 × 800 grid of 0/1 (1 = defect pixel).
**RLE** (run-length encoding) stores only runs of 1s as `start length` pairs: `"5 3 20 2"` = pixels 5,6,7 and 20,21. Rules: **1-indexed**, **column-major** (read down each column, then the next column).

## 1.5 The scoring formula
```
score = 0.70 × Foreground Dice + 0.20 × False-Positive score + 0.10 × Empty accuracy
```
- **Dice** (only on pairs that truly have a defect): `2·|pred ∩ true| / (|pred| + |true|)`. 1 = perfect, 0 = no overlap.
- **False-positive score** (only on empty pairs): `1 − mean(predicted_pixels / 102,400)`.
- **Empty accuracy** (only on empty pairs): share of empty pairs where we predicted **zero** pixels.
- **Predicting nothing everywhere = 0.30.** So any score above 0.30 means the model really finds defects.

## 1.6 Key facts about the data (memorise)
- **11,393** training images; **48.4% (5,516) clean**; **7,201** of 45,572 image-class pairs are positive (15.8%).
- Images containing each class: **defect_c 4,100, defect_d 1,707, defect_a 1,081, defect_b 313**.
- **1,198** images (10.5%) have 2+ defect types.
- Defects cover very little of the image: ~0.07% (a), 0.02% (b), 1.95% (c), 1.05% (d) of all pixels.
- Class imbalance → rare class defect_b is the hardest.

## 1.7 Our results
| Item | Score |
|---|---|
| v1 (first single model) | 0.57295 |
| v2 ensemble | **0.66572** |
| v3 ensemble | **0.66510** |
| Course cutoff | 0.65 |

Scratch vs pretrained (5 epochs, validation official score): scratch ResNet-34 U-Net **0.475**, pretrained ResNet-34 U-Net **0.580**, pretrained EfficientNet-B0 U-Net **0.631**.

---

# PART 2: Deep learning basics from zero

## 2.1 What is a neural network doing?
A neural network is a big function `ŷ = f(x; w)`. `x` = the image, `w` = millions of adjustable numbers called **weights**, `ŷ` = the prediction (our mask probabilities). Training means finding weights so that `ŷ` is close to the true mask `y`.

## 2.2 The training loop in four words: forward, loss, backward, update
1. **Forward pass:** feed images, compute predictions `ŷ`.
2. **Loss:** compute one number `L(ŷ, y)` measuring how wrong we are (lower = better).
3. **Backward pass (backpropagation):** compute the **gradient** `∂L/∂w` for every weight. The gradient says: "if I increase this weight a little, does the loss go up or down, and how fast?"
4. **Update:** the **optimizer** changes each weight using its gradient.

## 2.3 Gradient descent
Imagine standing on a hilly landscape where height = loss and your position = the weights. You want to walk downhill. The gradient points **uphill**, so you step the **opposite** way:

```
w_new = w_old − learning_rate × gradient
```

- **Gradient** = direction and steepness of the slope.
- **Learning rate (lr)** = how big a step you take.

### Batch, mini-batch, stochastic
- **Batch gradient descent:** use the whole dataset for each step: accurate but slow and memory-hungry.
- **Stochastic (SGD, one sample):** noisy.
- **Mini-batch gradient descent:** use a small batch (we use **16 images**) per step. This is what everyone (including us) actually uses. It is a good compromise: fast, and the noise helps escape bad spots.

### Epoch, batch, iteration
- **Epoch** = one pass over all training images.
- **Batch** = images used for one update.
- **Iteration (step)** = one update. Steps per epoch = `ceil(train images / batch size)`.
  Example: 9,684 training images / 16 ≈ 606 steps per epoch.

## 2.4 Learning rate (what it does, why it matters)
- **Too large:** steps overshoot the valley; loss jumps around or becomes NaN.
- **Too small:** training crawls and may get stuck.
- **Just right:** loss falls steadily.
- **Our values:** milestone experiments used **3e-4**. Submissions used a **peak of 1e-3** for the decoder/head and **0.3 × that (3e-4)** for the pretrained encoder.
- **Why a smaller lr for the encoder?** Its weights already hold useful knowledge (edges, textures). Big steps would destroy it ("catastrophic forgetting"); the new decoder starts random, so it needs bigger steps.

## 2.5 Optimizers: SGD → Momentum → Adam → AdamW
An optimizer is the **rule that turns gradients into weight changes**. Plain gradient descent is the simplest optimizer. Better ones:

1. **SGD with momentum:** keeps a running "velocity", so the walk is smoother and faster along consistent slopes, like a rolling ball.
2. **Adam:** keeps two running averages per weight:
   - `m` = average of gradients (momentum),
   - `v` = average of squared gradients (how big/noisy gradients usually are).
   - The update is about `lr × m / (√v + ε)`. Weights with consistently large gradients take smaller steps; weights with tiny gradients take bigger steps. It **adapts the step size per weight**, so it works well with little tuning. Defaults: β1 = 0.9, β2 = 0.999.
3. **AdamW (what we use):** Adam with **decoupled weight decay**. Weight decay shrinks weights a little every step (`w ← w − lr × wd × w`), a regulariser that discourages huge weights and reduces overfitting. In AdamW it is applied directly to the weights rather than mixed into the gradient, which works better.

**Why AdamW for us?** Fast, robust defaults, works well for fine-tuning pretrained networks, and handles the very different gradient sizes of encoder and decoder.

**Memory note:** Adam stores 2 extra numbers per weight (`m` and `v`), so optimizer state is 2× the weights.

## 2.6 `zero_grad()` and gradient accumulation (the question you could not answer)

### The fact behind it
In PyTorch, `loss.backward()` does **not overwrite** `param.grad`. It **adds** (accumulates) the new gradient into whatever is already stored there.

### Normal training: why we zero
If we never cleared, the gradient used in step 2 would be `grad(batch 1) + grad(batch 2)`, step 3 would add batch 3 too, and so on. Each update would be polluted by old batches. So we call `optimizer.zero_grad()` **after every optimizer update (that is, every batch), not once per epoch**. This resets the gradients so each update uses only the current batch.

> Note: if you were told "zero the gradients after each epoch", that is not what normal training does. The standard rule is: **zero after each optimizer step**. (With accumulation, "each optimizer step" covers several micro-batches; see below.)

### Gradient accumulation: why we *purposefully* let gradients add up
Sometimes we want a big batch (say 32) for stable training, but the GPU only fits 8 images at once. Solution:
1. Run a **micro-batch** of 8 → `backward()` (gradients are stored).
2. Run another micro-batch of 8 → `backward()` (gradients **add** to the stored ones).
3. Repeat until 4 micro-batches are done (4 × 8 = 32 images).
4. Now do **one** `optimizer.step()` using the summed gradient, then `zero_grad()`.

This gives (almost exactly) the same update as one real batch of 32, using the memory of a batch of 8.

### Why this is not a contradiction
- `zero_grad()` marks the **start of a new update cycle**: "forget everything from the last update".
- **Inside** one update cycle, we deliberately let gradients add up.
- In **normal training** one cycle = 1 batch. In **accumulation** one cycle = `accum_steps` micro-batches.
- So both are the same rule: *accumulate within an update, clear between updates.*

### The detail you must remember: divide the loss
Each micro-batch loss is a **mean** over its images. If you add the gradients of 4 means, you get 4× too large. So we divide:
```python
loss = loss_fn(model(x), y) / accum_steps     # then backward adds them up to the average
```

### Code pattern
```python
opt.zero_grad()
for j, (x, y) in enumerate(loader):                 # micro-batches
    loss = loss_fn(model(x), y) / accum_steps       # scale down
    loss.backward()                                  # add to .grad
    if (j + 1) % accum_steps == 0:                  # every accum_steps micro-batches
        opt.step()                                   # one real update
        opt.zero_grad()                              # start the next cycle
```
In our v3: `accum_steps = 1` by default, so each micro-batch is its own update. The code supports 2 or 4 if memory is short.

### A caveat examiners love
BatchNorm layers compute statistics per micro-batch, so accumulation is *almost*, not perfectly, identical to a real large batch.

### One-line answer for the viva
> "PyTorch accumulates gradients on every `backward()`. I zero them after each optimizer step so batches don't contaminate each other. In gradient accumulation I deliberately skip zeroing for several micro-batches, dividing each loss by the number of accumulation steps, so the summed gradient equals one large batch; then I step and zero. The goal is a large effective batch without the memory of one."

## 2.7 Loss functions
- **BCE (binary cross-entropy)**, per pixel: `−[y·log(p) + (1−y)·log(1−p)]`. `p` = sigmoid output. Penalises confident wrong predictions heavily. In code: `BCEWithLogitsLoss` (applies sigmoid inside, numerically stable; targets must be float32).
- **Dice loss:** `1 − (2·Σ(p·y) + smooth) / (Σp + Σy + smooth)`. Directly rewards overlap. Insensitive to the huge number of background pixels.
- **Why both?** About 98% of pixels are background, so BCE alone can be "low" by predicting nothing. Dice forces the model to actually overlap defects. BCE gives smooth, stable gradients. We use `bce_weight × BCE + dice_weight × Dice` (the **compound loss**).
- **Classification-head loss:** BCE between the head's 4 outputs and "class has any pixel" (weight 0.5).

## 2.8 Schedulers (learning-rate schedules)
**Purpose:** the best learning rate changes during training. Large steps early (explore), small steps late (fine-tune). A **scheduler** changes the learning rate over time automatically. The optimizer applies the gradient rule; the scheduler decides the step size `lr(t)` at each step `t`.

**Our two schedulers**
1. **Linear warm-up:** lr rises from ~0 to the peak over the first steps. Why? At the start, weights (especially the new decoder) are random and Adam's statistics are not yet reliable; a big first step could wreck things. Warm-up avoids early chaos.
2. **Cosine decay:** after warm-up, lr falls smoothly following a half-cosine curve to 0. Big steps first, tiny steps at the end, so the weights settle into a good valley.

Formula (v3 uses it as a multiplier on the base lr):
```
m(t) = t / warmup_steps                                         for t < warmup_steps
m(t) = 0.5 × (1 + cos(π × (t − warmup) / (total − warmup)))     afterwards
lr(t) = base_lr × m(t)
```
Example (M4): base 3e-4, warm-up 60 steps, total 480 → lr(15) = 7.5e-5, lr(270) = 1.5e-4, lr(400) = 2.61e-5.

**OneCycleLR (v2):** one rise to a peak (we used 15% of training), then a long decay. Same idea, a built-in version.

**Common bug (M4 Q4):** call `scheduler.step()` **once per optimizer step**, not once per epoch. If you call it per epoch, after 8 epochs the schedule is only at step 8, still in warm-up, lr stays ≈ 4e-5, and the model underfits.

**Order in the loop:** `opt.step()` first, then `sched.step()`.

## 2.9 Overfitting, underfitting, validation
- **Overfitting:** training loss keeps falling but validation gets worse (memorising). Fixes: more data/augmentation, weight decay, early stopping, smaller model.
- **Underfitting:** both are bad (too little training or too-small lr).
- **Validation set:** images the model never trains on. We use **15%**, stratified by label combination.
- **Gap = val loss − train loss.** Small gap + falling val loss = healthy.

---

# PART 3: Models and techniques

## 3.1 Convolutional network basics
- **Convolution layer:** a small filter (3×3) slides over the image and detects patterns (edges, textures). Many filters → many feature maps.
- **Batch normalisation (BN):** rescales activations to stabilise training.
- **ReLU:** `max(0, x)`, adds non-linearity.
- **Max-pooling 2×2:** halves height and width, keeping the strongest response, so deeper layers see bigger areas (a larger *receptive field*).
- **Transposed convolution:** learnable upsampling (doubles height and width).
- **Sigmoid:** squashes a number to 0–1 (probability).

## 3.2 Encoder-decoder and U-Net
- **Encoder:** repeatedly convolve + downsample → understand *what* is in the image (context), but spatial detail is lost.
- **Decoder:** repeatedly upsample → rebuild a full-size mask (*where* things are).
- **Skip connections:** copy the encoder feature map of the same size straight into the decoder (concatenate), restoring fine detail. This is what makes **U-Net** (shaped like a U) good at sharp boundaries.

## 3.3 Our architectures
| Name | One-line idea |
|---|---|
| **UNet3 (custom)** | 3-level U-Net we wrote ourselves, trained from scratch (1.93 M parameters) |
| **ResNet-34 encoder** | 34-layer network with **residual (skip) connections** `out = F(x) + x`, which make deep nets trainable |
| **EfficientNet-B0/B3 encoder** | Uses efficient "MBConv" blocks (depthwise-separable convolutions) and balanced scaling → fewer parameters, high accuracy |
| **U-Net** (smp) | U-shaped decoder with skips on top of the chosen encoder |
| **FPN** | Feature Pyramid Network: top-down path merges features from several scales |
| **DeepLabV3+** | ASPP (atrous/dilated convolutions at several rates) gives multi-scale context + a light decoder |

All three decoders (U-Net, FPN, DeepLabV3+) sit on a **pretrained encoder**.

## 3.4 Pretrained vs scratch (transfer learning)
- **Scratch:** random starting weights; must learn everything from our data.
- **Pretrained:** the encoder was trained on **ImageNet** (1M+ photos), so it already detects edges/textures. We *fine-tune* it on our data. Result: faster, better (0.475 → 0.580 with the same architecture).
- **Grayscale trick:** pretrained nets expect 3-channel RGB. With `in_channels=1`, `segmentation_models_pytorch` **sums the 3 filters** of the first layer into one. Feeding the grey image once gives the same output as feeding it 3 times, with 3× less data moved.

## 3.5 Why sigmoid, not softmax
Softmax forces probabilities across classes to sum to 1 (one class per pixel). Here an image (and in principle a pixel) can carry several defect types and background is not a class. Sigmoid gives an **independent probability per class**.

## 3.6 Techniques used and why
| Technique | What | Why |
|---|---|---|
| **AMP** | 16-bit math where safe; weights/gradients/optimizer state stay 32-bit; `GradScaler` avoids tiny-gradient underflow | speed + less activation memory |
| **EMA** | keep a smoothed copy: `shadow = d·shadow + (1−d)·live`, d = 0.999 | steadier, better final weights |
| **Augmentation** | random flips + brightness/contrast jitter | more variety; defects have no preferred orientation |
| **Bounded sqrt sampler** | draw rare label combinations more often: `weight = min(sqrt(n_clean/n_group), cap)`, cap = 5 | help rare defect_b, without memorising tiny groups |
| **Classification head + gate** | image-level "is class k present" head; low probability → blank that mask | fewer false alarms on clean images (48% of data) |
| **TTA** | predict on flipped copies, flip back, average | reduce random error, no retraining |
| **Ensemble** | average 3 different models (× 3 flips = 9 predictions) | different models make different errors |
| **Post-processing tuning** | per class search of threshold, min blob area, min total pixels, gate threshold on the official metric | directly trades recall vs false alarms |
| **Early stopping** | stop when validation score stops improving (patience 8, min_delta 0.002) | avoid overfitting/wasted time |
| **Gradient accumulation** | see 2.6 | large effective batch, small memory |
| **W&B** | logs every run | tracking and comparing runs |

---

# PART 4: The v3 notebook, line by line

The notebook has 12 code cells. For each cell: **Purpose**, then the code with a comment on every meaningful line. (Comments marked `WHY:` give the reason.) This is the final v3 notebook (Milestone 3 + 4 techniques). Models: U-Net/ResNet-34, FPN/EfficientNet-B3, DeepLabV3+/ResNet-34.

## Cell 1: Install
```python
!pip install -q segmentation-models-pytorch wandb
```
- `!pip install` runs a shell command from the notebook; `-q` = quiet.
- `segmentation-models-pytorch` (smp) gives ready-made segmentation architectures with pretrained encoders. `wandb` = Weights & Biases logging.

## Cell 2: Imports, constants, seed
**Purpose:** load libraries, define constants used everywhere, make runs repeatable.
```python
import copy, gc, json, math, os, random, signal, time
from dataclasses import dataclass          # to build the Config class
from types import SimpleNamespace          # a simple "bag of attributes" to hold the data

import cv2                                  # read images, connected components
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp   # architectures
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

H, W = 128, 800                             # image height, width
CANVAS = H * W                              # 102,400 pixels per image
CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
IMG_MEAN, IMG_STD = 0.449, 0.226            # WHY: ImageNet mean/std (averaged over RGB) because our encoders were pretrained with that normalisation
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"   # use the GPU if present

def set_seed(seed):                         # WHY: make random choices repeatable
    random.seed(seed)                       # Python's RNG
    np.random.seed(seed)                    # NumPy RNG (used for sampling)
    torch.manual_seed(seed)                 # PyTorch CPU RNG (weight init, dropout)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)    # GPU RNG

torch.backends.cudnn.benchmark = True       # WHY: let cuDNN pick the fastest convolution algorithm (speed; tiny non-determinism)
print("device:", DEVICE, "| torch", torch.__version__, "| smp", smp.__version__)
```

## Cell 3: Config
**Purpose:** all settings in one place so the run is reproducible from one cell.
```python
@dataclass
class Config:
    root: str = ".../industrial-surface-defect-detection/public"   # dataset folder on Kaggle
    models: tuple = (("unet","resnet34"), ("fpn","efficientnet-b3"), ("deeplabv3plus","resnet34"))  # the 3 ensemble members
    epochs: int = 35               # maximum epochs (early stopping may stop earlier)
    batch_size: int = 16           # images per update
    accum_steps: int = 1           # gradient accumulation; micro-batch = batch_size / accum_steps
    lr: float = 1e-3               # peak learning rate for decoder and heads
    encoder_lr_scale: float = 0.3  # encoder lr = 0.3 * lr = 3e-4 (WHY: pretrained weights should move gently)
    weight_decay: float = 1e-2     # AdamW regularisation strength
    warmup_epochs: int = 2         # linear warm-up length
    patience: int = 8              # early stopping: epochs without improvement allowed
    min_delta: float = 0.002       # what counts as an improvement
    val_frac: float = 0.15         # 15% validation
    seed: int = 42
    in_channels: int = 1           # grayscale
    pretrained: bool = True        # use ImageNet weights
    download_timeout_s: int = 300  # give up on weight download after 5 minutes
    use_aux_head: bool = True      # add the image-level classification head
    cls_loss_weight: float = 0.5   # weight of the head's loss
    bce_weight: float = 1.0
    dice_weight: float = 1.0
    smooth: float = 1.0            # avoids 0/0 in Dice
    sampler_cap: float = 5.0       # bounded sqrt sampler cap (0 disables sampler)
    ema_decay: float = 0.999
    tta: tuple = ((False, False), (True, False), (False, True))   # (hflip, vflip) views: none, h-flip, v-flip
    wandb_project: str = "dl-genai-project1"
    wandb_prefix: str = "v3"       # names W&B runs and checkpoints

CFG = Config()
THR_GRID   = [0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]       # pixel-probability thresholds to try
AREA_GRID  = [0,50,100,200,400,800]                   # minimum blob sizes to try
TOTAL_GRID = [0,100,300,600,1000,2000,10**9]          # min total pixels (10**9 = always blank)
CLS_GRID   = [0.0,0.3,0.5,0.7,0.85] if CFG.use_aux_head else [0.0]   # classification-gate thresholds
set_seed(CFG.seed)
```

## Cell 4: RLE functions
**Purpose:** convert between the competition's text masks and numpy arrays.
```python
def rle_decode(rle, h=H, w=W):
    flat = np.zeros(h*w, dtype=np.uint8)                 # 102,400 zeros
    if isinstance(rle, str) and rle.strip():             # skip empty/missing masks
        runs = np.array(rle.split(), dtype=np.int64).reshape(-1, 2)   # list of (start, length)
        for start, length in runs:
            lo = max(start - 1, 0)                       # -1: RLE is 1-indexed
            hi = min(start - 1 + length, h*w)            # clip to the canvas
            if hi > lo:
                flat[lo:hi] = 1                          # set the run to 1
    return flat.reshape((h, w), order="F")               # column-major reshape (RLE counts down columns)

def rle_encode(mask):
    flat = mask.flatten(order="F")                       # same column-major order
    padded = np.concatenate([[0], flat, [0]])            # pad so runs touching the edges are detected
    changes = np.where(padded[1:] != padded[:-1])[0] + 1 # positions where 0->1 or 1->0 (1-indexed)
    changes[1::2] -= changes[0::2]                       # convert (start, end) into (start, length)
    return " ".join(str(x) for x in changes)

def read_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)         # uint8 grayscale
    if img.shape != (H, W):
        img = cv2.resize(img, (W, H))                    # safety: force 128x800
    return img

_m = np.zeros((H, W), dtype=np.uint8); _m[10:20, 5:9] = 1
assert (rle_decode(rle_encode(_m)) == _m).all()          # WHY: round-trip proves decode and encode are inverses
```

## Cell 5: Data loading and split helpers
**Purpose:** put every image and mask in RAM; build a stratified split.
```python
def load_train_arrays(cfg):
    df = pd.read_csv(os.path.join(cfg.root, "train.csv"))
    df["mask_rle"] = df["mask_rle"].fillna("").astype(str).str.strip()   # empty masks come as NaN -> ""
    ids = df["image_id"].unique()                                         # 11,393 unique ids
    lookup = dict(zip(zip(df["image_id"], df["defect_type"]), df["mask_rle"]))   # (id, class) -> RLE for fast access
    imgs = np.zeros((len(ids), H, W), dtype=np.uint8)                     # all images, ~1.2 GB
    gts  = np.zeros((len(ids), 4, H, W), dtype=np.uint8)                  # all 4 masks per image
    for i, image_id in enumerate(ids):
        imgs[i] = read_gray(os.path.join(cfg.root, "train", image_id + ".jpg"))
        for k, cls in enumerate(CLASSES):
            gts[i, k] = rle_decode(lookup[(image_id, cls)])
    return ids, imgs, gts       # WHY in RAM: no disk/JPEG decoding during training -> faster epochs

def make_split(gts, cfg):
    present = gts.reshape(len(gts), 4, -1).max(axis=2) > 0     # (N,4) bool: does image i contain class k?
    combo = pd.Series(["+".join(c for k, c in enumerate(CLASSES) if present[i, k]) or "clean"
                       for i in range(len(gts))])               # e.g. "defect_a+defect_c" or "clean"
    strat = combo.copy()
    strat[strat.map(strat.value_counts()) < 2] = "rare"         # groups with <2 images can't be stratified
    if (strat == "rare").sum() == 1:                            # a single leftover image
        strat[strat == "rare"] = strat.value_counts().index[0]  # merge into the largest group
    tr_idx, va_idx = train_test_split(np.arange(len(gts)), test_size=cfg.val_frac,
                                      random_state=cfg.seed, stratify=strat.values)
    return tr_idx, va_idx, present
    # WHY stratify: rare combinations appear in train AND validation in the same proportion
```

## Cell 6: W&B setup
```python
try:
    import wandb
    try:
        from kaggle_secrets import UserSecretsClient
        wandb.login(key=UserSecretsClient().get_secret("WANDB_API_KEY"))   # key stored as a Kaggle secret
    except Exception:
        os.environ["WANDB_MODE"] = "offline"        # no key -> log locally instead of crashing
    USE_WANDB = True
except Exception:
    USE_WANDB = False                               # wandb not installed -> skip logging
```

## Cell 7: Data loading, sampler probabilities
**Purpose:** load everything; compute the probability with which each training image is drawn.
```python
def combo_groups(present_rows):                       # label-combination string per image
    return np.array(["+".join(c for k, c in enumerate(CLASSES) if row[k]) or "clean" for row in present_rows])

def bounded_sqrt_weights(groups, cap=5.0):
    labels, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
        # labels = distinct groups, counts = size of each, inverse = group index of every image
    n_clean = counts[list(labels).index("clean")]     # number of clean images
    return np.minimum(np.sqrt(n_clean / counts), cap)[inverse.reshape(-1)]
        # weight = min( sqrt(n_clean / n_group), cap ), then give each image its group's weight

def make_sampling_probs(present, tr_idx, cfg):
    w = bounded_sqrt_weights(combo_groups(present[tr_idx]), cfg.sampler_cap)   # weights for training images only
    return w / w.sum()                                # normalise so probabilities sum to 1

ids, imgs, gts = load_train_arrays(CFG)               # load everything into RAM
tr_idx, va_idx, present = make_split(gts, CFG)        # train/val index arrays
D = SimpleNamespace(imgs=imgs, gts=gts, present=present, tr_idx=tr_idx, va_idx=va_idx,
                    probs=make_sampling_probs(present, tr_idx, CFG))   # D = one object holding all data
sample = pd.read_csv(os.path.join(CFG.root, "sample_submission.csv"))  # defines the exact submission rows/order
```
- **Why sqrt:** full inverse-frequency would over-boost tiny groups; sqrt softens it. **Why cap:** a 1-image group would otherwise be shown ~24× more than a clean image and be memorised.
- The prints at the end show the clean share of draws dropping (about 48% → 29%).

## Cell 8: Model factory
**Purpose:** build the networks safely.
```python
class DownloadTimeout(Exception): ...                 # custom error type
def _on_alarm(signum, frame): raise DownloadTimeout() # called when the timer fires

def count_params(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)

def build_model(arch, encoder, cfg, pretrained, use_aux=False):
    builders = {"unet": smp.Unet, "fpn": smp.FPN, "unetpp": smp.UnetPlusPlus, "deeplabv3plus": smp.DeepLabV3Plus}
    aux = dict(classes=4, dropout=0.2) if use_aux else None      # classification head (4 outputs, dropout 0.2)
    return builders[arch](encoder_name=encoder,
                          encoder_weights="imagenet" if pretrained else None,   # ImageNet weights or random
                          in_channels=cfg.in_channels,       # 1 -> smp sums the RGB filters of conv1
                          classes=4,                         # 4 output mask channels (logits)
                          aux_params=aux)

def make_pretrained(arch, encoder, cfg, use_aux=False, strict=False):
    signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(cfg.download_timeout_s)                  # start a 300 s timer
    try:
        model = build_model(arch, encoder, cfg, True, use_aux)    # may download weights
        print(f"pretrained encoder loaded for {arch}-{encoder}")
        return model, True
    except Exception as exc:                              # download failed or timed out
        if strict: raise RuntimeError(...)
        print("WARNING: pretrained load FAILED ... using random init")
        return build_model(arch, encoder, cfg, False, use_aux), False
    finally:
        signal.alarm(0)                                   # cancel the timer
        # WHY: an earlier run hung forever at the weight download; the timeout makes it fail loudly

def forward_model(model, x, use_aux):
    out = model(x)                                         # with aux head returns (mask_logits, class_logits)
    return (out[0], out[1]) if use_aux else (out, None)
```

## Cell 9: Preprocessing, augmentation, loss, metric
```python
def prep(batch_uint8, cfg):
    x = torch.from_numpy(batch_uint8).to(DEVICE).float().div_(255.0)   # uint8 -> GPU float in [0,1]
    x = ((x - IMG_MEAN) / IMG_STD).unsqueeze(1)                        # normalise, add channel dim -> (B,1,H,W)
    return x if cfg.in_channels == 1 else x.repeat(1, cfg.in_channels, 1, 1)
    # WHY GPU-side: uint8 is small to transfer; conversion on the GPU is fast

def augment(x, y):                                     # training only
    b = x.size(0)
    for dim in (-1, -2):                               # -1 = width (horizontal flip), -2 = height (vertical flip)
        flip = torch.rand(b, device=DEVICE) < 0.5      # each image flips with probability 0.5
        x = torch.where(flip[:, None, None, None], x.flip(dim), x)
        y = torch.where(flip[:, None, None, None], y.flip(dim), y)   # SAME flip for the mask (mask must follow image)
    contrast   = 1.0 + (torch.rand(b,1,1,1, device=DEVICE) - 0.5) * 0.3   # x0.85 to x1.15
    brightness = (torch.rand(b,1,1,1, device=DEVICE) - 0.5) * 0.3         # +-0.15
    return x * contrast + brightness, y                # photometric change on the image only

class CompoundLoss(nn.Module):
    def __init__(self, alpha=0.5, beta=0.5, smooth=1.0):
        super().__init__(); self.alpha, self.beta, self.smooth = alpha, beta, smooth
        self.bce = nn.BCEWithLogitsLoss()              # sigmoid + BCE in one stable op
    def forward(self, logits, target):
        p = torch.sigmoid(logits)                      # probabilities
        inter = (p * target).sum((0, 2, 3))            # overlap per class (sum over batch, H, W)
        denom = p.sum((0, 2, 3)) + target.sum((0, 2, 3))
        dice_loss = 1.0 - (2.0 * inter + self.smooth) / (denom + self.smooth)   # per class
        return self.alpha * self.bce(logits, target) + self.beta * dice_loss.mean()   # mix BCE and Dice
```
`evaluate` (validation metrics, run under `@torch.no_grad()` so no gradients are stored):
```python
@torch.no_grad()
def evaluate(model, cfg, d, loss_fn=None, thr=0.5, min_total=0, cls_thr=None, use_aux=False):
    model.eval()                                       # switch BatchNorm/dropout to inference mode
    ...                                                # accumulators: loss_sum, dice_sum, fp_sum, counts, tp/fp/fn/tn
    for s in range(0, len(d.va_idx), bs):              # loop in batches (WHY: avoids out-of-memory)
        idx = d.va_idx[s:s+bs]
        y = torch.from_numpy(d.gts[idx]).to(DEVICE).float()
        with torch.autocast("cuda", enabled=(DEVICE == "cuda")):           # 16-bit inference
            out, cl = forward_model(model, prep(d.imgs[idx], cfg), use_aux)
        out = out.float()
        gt = y > 0.5                                   # boolean truth
        pred = torch.sigmoid(out) > thr                # threshold probabilities -> boolean mask
        keep = pred.sum((2, 3)) >= min_total           # drop masks smaller than min_total pixels
        if cl is not None and cls_thr is not None:
            keep = keep & (torch.sigmoid(cl.float()) >= cls_thr)   # classification gate
        pred = pred & keep[:, :, None, None]           # blank the removed masks
        ps = pred.sum((2,3)).float(); gs = gt.sum((2,3)).float()   # predicted / true pixel counts per (image, class)
        inter = (pred & gt).sum((2,3)).float()
        dice = 2 * inter / (ps + gs).clamp(min=1)      # clamp avoids divide by 0
        pos = gs > 0                                   # pairs that truly have a defect
        dice_sum += dice[pos].sum().item(); n_pos += int(pos.sum().item())          # foreground Dice parts
        fp_sum += (ps[~pos] / CANVAS).sum().item();  n_empty += int((~pos).sum().item())  # false-positive area on empty pairs
        pred_pos = ps > 0
        tp += int((pred_pos & pos).sum()); fp += int((pred_pos & ~pos).sum())
        fn += int((~pred_pos & pos).sum()); tn += int((~pred_pos & ~pos).sum())
    fg = dice_sum / max(n_pos, 1)
    official = 0.7*fg + 0.2*(1 - fp_sum/max(n_empty,1)) + 0.1*tn/max(n_empty,1)   # THE competition metric
    return dict(val_loss=..., official=official, fg_dice=fg, fa_rate=fp/max(fp+tn,1),
                pair_f1=2*tp/max(2*tp+fp+fn,1), pair_acc=(tp+tn)/max(tp+tn+fp+fn,1))
```
- `fa_rate` = share of empty pairs where we predicted at least one pixel (false-alarm rate).
- `pair_f1`, `pair_acc` = image-level detection quality (each image-class pair is "defect present / absent").

## Cell 10: Training code (the heart of the notebook)
```python
def warmup_cosine(step, warmup_steps, total_steps):     # lr multiplier in [0,1]
    if step < warmup_steps:
        return step / warmup_steps                      # linear rise 0 -> 1
    return 0.5 * (1.0 + math.cos(math.pi * (step - warmup_steps) / (total_steps - warmup_steps)))   # cosine fall 1 -> 0

class EarlyStopping:
    def __init__(self, patience, min_delta):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.best_epoch, self.bad_epochs = -float("inf"), 0, 0
    def step(self, epoch, score):                       # returns True when we should stop
        if score > self.best + self.min_delta:          # real improvement?
            self.best, self.best_epoch, self.bad_epochs = score, epoch, 0
            return False
        self.bad_epochs += 1                            # no improvement
        return self.bad_epochs >= self.patience         # stop after `patience` bad epochs in a row

class EMA:
    def __init__(self, model, decay):
        self.decay = decay; self.steps = 0
        self.shadow = copy.deepcopy(model).eval()       # a second copy of the model = smoothed weights
        for p in self.shadow.parameters(): p.requires_grad_(False)     # the copy is never trained directly
        self.src = list(model.state_dict().values())    # live tensors (share storage with the model)
        self.dst = list(self.shadow.state_dict().values())
    @torch.no_grad()
    def update(self):
        self.steps += 1
        d = min(self.decay, (1 + self.steps) / (10 + self.steps))     # short warm-up for the decay
        for e, m in zip(self.dst, self.src):
            if e.dtype.is_floating_point: e.mul_(d).add_(m.detach(), alpha=1 - d)   # shadow = d*shadow + (1-d)*live
            else: e.copy_(m)                                          # integer buffers (BN counters): copy
```
`train_model`: the full loop.
```python
def train_model(arch, encoder, cfg, d):
    name = f"{arch}-{encoder}"; ckpt = f"{cfg.wandb_prefix}_best_{name}.pt"
    if os.path.exists(ckpt): return ckpt                # RESUME: model already trained -> skip
    set_seed(cfg.seed)
    model, loaded = make_pretrained(arch, encoder, cfg, use_aux=cfg.use_aux_head)   # model with ImageNet weights
    model = model.to(DEVICE)                            # move to GPU
    ema = EMA(model, cfg.ema_decay)
    loss_fn = CompoundLoss(cfg.bce_weight, cfg.dice_weight, cfg.smooth)

    enc_params = list(model.encoder.parameters())       # pretrained part
    enc_ids = {id(p) for p in enc_params}
    other = [p for p in model.parameters() if id(p) not in enc_ids]   # decoder + heads (new, random)
    enc_lr = cfg.lr * cfg.encoder_lr_scale              # 1e-3 * 0.3 = 3e-4
    opt = torch.optim.AdamW([dict(params=enc_params, lr=enc_lr), dict(params=other, lr=cfg.lr)],
                            weight_decay=cfg.weight_decay)         # two parameter groups, two learning rates

    steps_per_epoch = int(np.ceil(len(d.tr_idx) / cfg.batch_size))
    total_steps = cfg.epochs * steps_per_epoch
    warmup_steps = cfg.warmup_epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda t: warmup_cosine(t, warmup_steps, total_steps))
        # LambdaLR multiplies EACH group's base lr by warmup_cosine(t)
    micro = cfg.batch_size // cfg.accum_steps           # micro-batch size
    stopper = EarlyStopping(cfg.patience, cfg.min_delta)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))     # AMP gradient scaler
    if USE_WANDB: wandb.init(project=cfg.wandb_project, name=f"{cfg.wandb_prefix}-{name}", reinit=True, config=dict(...))
    best, best_ep = -1.0, -1

    for ep in range(1, cfg.epochs + 1):
        model.train()                                   # training mode (BN uses batch stats, dropout on)
        if cfg.sampler_cap > 0:
            order = np.random.choice(d.tr_idx, size=len(d.tr_idx), replace=True, p=d.probs)  # weighted draw WITH replacement
        else:
            order = np.random.permutation(d.tr_idx)     # plain shuffle
        total, t0 = 0.0, time.time()
        n_micro = int(np.ceil(len(order) / micro))
        opt.zero_grad(set_to_none=True)                 # clear gradients before the first update cycle
        for j in range(n_micro):
            idx = np.sort(order[j*micro:(j+1)*micro])   # indices of this micro-batch
            x, y = augment(prep(d.imgs[idx], cfg), torch.from_numpy(d.gts[idx]).to(DEVICE).float())
            with torch.autocast("cuda", enabled=(DEVICE == "cuda")):          # 16-bit forward pass
                out, cl = forward_model(model, x, cfg.use_aux_head)           # mask logits + class logits
                loss = loss_fn(out.float(), y)                                # BCE + Dice
                if cl is not None:
                    loss = loss + cfg.cls_loss_weight * F.binary_cross_entropy_with_logits(cl.float(), y.amax((2, 3)))
                    # y.amax((2,3)) = 1 if the class has ANY pixel in that image -> image-level target
            scaler.scale(loss / cfg.accum_steps).backward()   # divide by accum_steps, scale for AMP, backprop (gradients ADD into .grad)
            if (j + 1) % cfg.accum_steps == 0 or j == n_micro - 1:      # end of an update cycle
                scaler.step(opt)                        # unscale gradients, AdamW update of weights
                scaler.update()                         # adjust the AMP scale factor
                opt.zero_grad(set_to_none=True)         # clear gradients for the next cycle
                sched.step()                            # advance the learning-rate schedule (once per optimizer step)
                ema.update()                            # update the smoothed shadow weights
            total += loss.item() * len(idx)             # running loss for logging
        m = evaluate(ema.shadow, cfg, d, loss_fn, thr=0.5, min_total=100, cls_thr=0.5 if cfg.use_aux_head else None, use_aux=cfg.use_aux_head)
            # validate the EMA model (the one we will use) with simple fixed cut-offs
        if m["official"] > best:
            best, best_ep = m["official"], ep
            torch.save(ema.shadow.state_dict(), ckpt)   # keep only the BEST checkpoint (by official score)
        if USE_WANDB: wandb.log(dict(epoch=ep, train_loss=total/len(order), val_loss=m["val_loss"], val_official=m["official"], ...))
        if stopper.step(ep, m["official"]): break       # early stopping
    ... # finish W&B, delete model/optimizer, free GPU memory
    return ckpt
```
**Why each line matters (viva favourites)**
- `model.train()` / `model.eval()` switch BatchNorm and dropout behaviour.
- `torch.autocast` = AMP forward; `GradScaler` = AMP backward safety.
- `loss / accum_steps` = gradient accumulation scaling (Part 2.6).
- `zero_grad` after every update cycle; `sched.step()` after `opt.step()`.
- We select the checkpoint by **official score**, not loss.
- Sampling is **with replacement** so rare images can appear several times in an epoch.

## Cell 11: Inference, post-processing tuning, submission
```python
def load_models(specs, ckpts, cfg):
    models = []
    for (arch, encoder), path in zip(specs, ckpts):
        m = build_model(arch, encoder, cfg, False, cfg.use_aux_head)       # same architecture, NO download
        m.load_state_dict(torch.load(path, map_location=DEVICE))           # load the best EMA weights
        models.append(m.to(DEVICE).eval())                                  # inference mode
    return models

@torch.no_grad()
def ensemble_predict(models, batch_uint8, cfg):
    x = prep(batch_uint8, cfg)
    p_sum, c_sum, n = 0, 0, 0
    for m in models:
        for hflip, vflip in cfg.tta:                    # 3 views
            xt = x.flip(-1) if hflip else x             # flip input
            xt = xt.flip(-2) if vflip else xt
            with torch.autocast("cuda", enabled=(DEVICE == "cuda")):
                out, cl = forward_model(m, xt, cfg.use_aux_head)
            p = torch.sigmoid(out.float())              # logits -> probabilities
            p = p.flip(-1) if hflip else p              # flip the PREDICTION back
            p = p.flip(-2) if vflip else p
            p_sum = p_sum + p
            c_sum = c_sum + (torch.sigmoid(cl.float()) if cl is not None else torch.ones(x.size(0), 4, device=DEVICE))
            n += 1
    return (p_sum / n).cpu().numpy(), (c_sum / n).cpu().numpy()   # average over 3 models x 3 views = 9

def postprocess(prob, thr, min_area, min_total):
    mask = (prob > thr).astype(np.uint8)                # threshold
    if mask.sum() == 0: return mask
    if min_area > 0:
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)   # find blobs
        keep = stats[:, cv2.CC_STAT_AREA] >= min_area   # which blobs are big enough
        keep[0] = False                                 # label 0 = background
        mask = keep[labels].astype(np.uint8)            # keep only big blobs
    if mask.sum() < min_total: mask[:] = 0              # total too small -> blank
    return mask
```
`tune_postprocessing` (searches the best cut-offs per class):
```python
def tune_postprocessing(val_probs, val_cls, val_gt):
    gs_all = val_gt.reshape(len(val_gt), 4, -1).sum(axis=2)       # true pixel count per (image, class)
    n_pos, n_empty = max(int((gs_all>0).sum()),1), max(int((gs_all==0).sum()),1)   # denominators of the metric
    params, total = {}, 0.2                              # 0.2 = FP score of an all-empty prediction
    for k, cls in enumerate(CLASSES):                    # each class tuned independently
        gt, gs, cp = val_gt[:, k], gs_all[:, k], val_cls[:, k]; pos = gs > 0
        best = (-1e9, None)
        for thr in THR_GRID:
            pred = val_probs[:, k] > thr
            ps = np.zeros((len(AREA_GRID), len(gt))); inter = np.zeros_like(ps)
            for i in range(len(gt)):                     # connected components ONCE per image per threshold
                if not pred[i].any(): continue
                _, labels, stats, _ = cv2.connectedComponentsWithStats(pred[i].astype(np.uint8), connectivity=8)
                area = stats[:, cv2.CC_STAT_AREA]
                for a, min_area in enumerate(AREA_GRID):
                    lut = area >= min_area; lut[0] = False
                    kept = lut[labels]
                    ps[a, i] = kept.sum(); inter[a, i] = (kept & gt[i]).sum()   # predicted pixels and overlap
            for a, min_area in enumerate(AREA_GRID):
                for min_total in TOTAL_GRID:
                    for cls_thr in CLS_GRID:
                        keep = (ps[a] >= min_total) & (cp >= cls_thr)           # apply min_total + classification gate
                        p_, i_ = np.where(keep, ps[a], 0), np.where(keep, inter[a], 0)
                        dice = np.where(pos, 2*i_/np.maximum(p_+gs, 1), 0)      # Dice for positive pairs
                        score = (0.7*dice[pos].sum()/n_pos - 0.2*(p_[~pos]/CANVAS).sum()/n_empty
                                 + 0.1*(p_[~pos]==0).sum()/n_empty)             # this class's contribution to the official score
                        if score > best[0]: best = (score, (thr, min_area, min_total, cls_thr))
        params[cls], total = best[1], total + best[0]
    return params, total
```
- **Why independent per class?** The official score is a *sum* of per-class terms with fixed denominators, so maximising each class's term maximises the total.
- **Why validation?** We need data the model hasn't trained on; but the tuned score is slightly optimistic because we picked the best cut-offs on it.

`build_submission`:
```python
def build_submission(specs, ckpts, cfg, d, sample_df, tag):
    models = load_models(specs, ckpts, cfg)
    val_probs = np.zeros((len(d.va_idx), 4, H, W), dtype=np.float16)   # float16 to save memory
    val_cls = np.zeros((len(d.va_idx), 4), dtype=np.float32)
    for s in range(0, len(d.va_idx), 16):                              # predict validation with the ensemble
        p, c = ensemble_predict(models, d.imgs[d.va_idx[s:s+16]], cfg)
        val_probs[s:s+16], val_cls[s:s+16] = p.astype(np.float16), c
    params, score = tune_postprocessing(val_probs, val_cls, d.gts[d.va_idx] > 0)
    ...                                                                # size_bin_report: recall by defect size
    rle_out = {}; test_ids = sample_df["image_id"].unique()
    for s in range(0, len(test_ids), 16):                              # predict the TEST set
        chunk = test_ids[s:s+16]
        x = np.stack([read_gray(os.path.join(cfg.root, "test", i + ".jpg")) for i in chunk])
        probs, cls_p = ensemble_predict(models, x, cfg)
        for j, image_id in enumerate(chunk):
            for k, cls in enumerate(CLASSES):
                thr, min_area, min_total, cls_thr = params[cls]        # the tuned cut-offs for this class
                mask = postprocess(probs[j, k], thr, min_area, min_total) if cls_p[j, k] >= cls_thr else None   # classification gate
                rle_out[(image_id, cls)] = rle_encode(mask) if (mask is not None and mask.any()) else " "   # " " = empty mask
    sub = sample_df.copy()
    sub["mask_rle"] = [rle_out[(a, b)] for a, b in zip(sub["image_id"], sub["defect_type"])]   # same row order as sample
    sub.to_csv("submission.csv", index=False)
    json.dump(...)  # tuned_postprocessing.json
    return score
```

## Cell 12: Run
```python
ckpts = []
for n, (arch, encoder) in enumerate(CFG.models, start=1):
    ckpts.append(train_model(arch, encoder, CFG, D))              # train model n (or reuse its checkpoint)
    if n < len(CFG.models):
        build_submission(CFG.models[:n], ckpts, CFG, D, sample, tag=f"interim {n} model(s)")   # interim submission (safety net)
final_score = build_submission(CFG.models, ckpts, CFG, D, sample, tag="final")   # final ensemble of all 3
# log val_official_tuned to a W&B "ensemble-final" run
```
**Purpose:** train three models one after another; after each, write a usable `submission.csv`; finally write the 3-model ensemble submission.

---

# PART 5: The coding questions you were asked

## Q: "Calculate the number of defects per class"
The phrase is ambiguous, so **state your interpretation, then give both**. Interpretation 1 (most common): **how many images contain each defect type**. Interpretation 2: **how many separate defect regions (blobs)**.

```python
import pandas as pd, numpy as np, cv2

df = pd.read_csv("train.csv")
df["mask_rle"] = df["mask_rle"].fillna("").astype(str).str.strip()
df["has_defect"] = df["mask_rle"].str.len() > 0

# (1) number of images containing each defect type
print(df.groupby("defect_type")["has_defect"].sum())
# defect_a 1081, defect_b 313, defect_c 4100, defect_d 1707

# (2) number of separate defect regions per class
def rle_decode(rle, h=128, w=800):
    flat = np.zeros(h * w, dtype=np.uint8)
    v = np.array(rle.split(), dtype=np.int64).reshape(-1, 2)
    for s, l in v:
        flat[s - 1:s - 1 + l] = 1
    return flat.reshape((h, w), order="F")

blobs = {}
for cls, g in df[df.has_defect].groupby("defect_type"):
    n = 0
    for rle in g["mask_rle"]:
        k, _, _, _ = cv2.connectedComponentsWithStats(rle_decode(rle), connectivity=8)
        n += k - 1                      # label 0 is background
    blobs[cls] = n
print(blobs)
# defect_a 2239, defect_b 341, defect_c 9129, defect_d 2796
```
**Verified answers on the full training set**
| Class | Images containing it | Separate regions (8-connected) |
|---|---|---|
| defect_a | 1,081 | 2,239 |
| defect_b | 313 | 341 |
| defect_c | 4,100 | 9,129 |
| defect_d | 1,707 | 2,796 |

(If they only want "number of masks that are non-empty", it is the first column. Say: "I count a defect as a non-empty mask for that class; I can also count connected regions.")

Short version (one line a class): `df[df.mask_rle != ""].defect_type.value_counts()`.

## Q: "Write the class of the scratch model"
This is the **UNet3** from Milestone 2 (written entirely by us, random weights).

```python
import torch
import torch.nn as nn

def block(cin, cout):                      # "double convolution": the repeated building block
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),   # 3x3 conv; padding=1 keeps height/width
        nn.BatchNorm2d(cout),                             # normalise activations (bias is redundant, so bias=False)
        nn.ReLU(inplace=True),                            # non-linearity
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True))

class UNet3(nn.Module):
    def __init__(self, cin=3, nclass=4, base=32):
        super().__init__()
        self.e1 = block(cin, base)             # encoder level 1: 3 -> 32 channels
        self.e2 = block(base, base * 2)        # level 2: 32 -> 64
        self.e3 = block(base * 2, base * 4)    # level 3: 64 -> 128
        self.bott = block(base * 4, base * 8)  # bottleneck: 128 -> 256
        self.pool = nn.MaxPool2d(2)            # halve height and width
        self.u3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)   # upsample x2, 256 -> 128
        self.d3 = block(base * 8, base * 4)    # decoder 3: (128 up + 128 skip) = 256 -> 128
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.d2 = block(base * 4, base * 2)    # (64 + 64) -> 64
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.d1 = block(base * 2, base)        # (32 + 32) -> 32
        self.head = nn.Conv2d(base, nclass, 1) # 1x1 conv -> 4 output channels (one per defect class)

    def forward(self, x):                      # x: (B, 3, 128, 800)
        e1 = self.e1(x)                        # (B, 32, 128, 800)
        e2 = self.e2(self.pool(e1))            # (B, 64, 64, 400)
        e3 = self.e3(self.pool(e2))            # (B, 128, 32, 200)
        b = self.bott(self.pool(e3))           # (B, 256, 16, 100)
        d3 = self.d3(torch.cat([self.u3(b), e3], 1))    # upsample, concat skip e3 -> (B, 128, 32, 200)
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))   # (B, 64, 64, 400)
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))   # (B, 32, 128, 800)
        return self.head(d1)                   # (B, 4, 128, 800) LOGITS (no sigmoid here)
```
**How to explain it**
- **Encoder (e1, e2, e3):** each level doubles channels (32 → 64 → 128) and each `pool` halves the size.
- **Bottleneck:** 256 channels at the smallest size (16 × 100), where the network sees the most context.
- **Decoder (u, d):** each `ConvTranspose2d` doubles the size; `torch.cat([..., e_k], 1)` concatenates the **skip connection** along the channel dimension (`dim=1`); the block then fuses them.
- **Head:** 1×1 convolution turns 32 channels into 4 logits, one mask per defect class. Apply `sigmoid` outside (inside the loss `BCEWithLogitsLoss`).
- **Why it works from scratch:** small (1.93 M parameters), BatchNorm helps train from random weights.
- **Parameter count:** 1,927,108.
- **Input size note:** height 128 and width 800 are divisible by 8 (three poolings), so shapes match when concatenating.

---

# PART 6: Probable coding questions with answers

### 6.1 Count images with no defect (clean images)
```python
has = df.assign(has=df.mask_rle.fillna("").str.strip() != "").pivot_table(index="image_id", values="has", aggfunc="max")
print((~has["has"]).sum())          # 5516
```
### 6.2 Image-level presence matrix and class counts
```python
per_image = df.pivot_table(index="image_id", columns="defect_type", values="has_defect", aggfunc="max").astype(bool)
print(per_image.sum())              # images per class
```
### 6.3 Co-occurrence matrix
```python
B = per_image.values.astype(int)
C = B.T @ B                         # C[i,j] = number of images containing both i and j; diagonal = class counts
print(pd.DataFrame(C, index=per_image.columns, columns=per_image.columns))
```
### 6.4 RLE decode and encode
Already in Cell 4. Memorise the decode (`order="F"`, `start-1`).

### 6.5 Dice and IoU
```python
def dice(p, t):                     # p, t: boolean arrays
    s = p.sum() + t.sum()
    return 1.0 if s == 0 else 2 * (p & t).sum() / s
def iou(p, t):
    u = (p | t).sum()
    return 1.0 if u == 0 else (p & t).sum() / u
```
### 6.6 Sigmoid and BCE by hand
```python
def sigmoid(z): return 1 / (1 + np.exp(-z))
def bce(p, y, eps=1e-7):
    p = np.clip(p, eps, 1 - eps)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
```
### 6.7 A custom `Dataset` class
```python
from torch.utils.data import Dataset, DataLoader
class SurfaceDataset(Dataset):
    def __init__(self, imgs, gts): self.imgs, self.gts = imgs, gts
    def __len__(self): return len(self.imgs)
    def __getitem__(self, i):
        x = torch.from_numpy(self.imgs[i]).float().div(255).unsqueeze(0)   # (1,128,800)
        y = torch.from_numpy(self.gts[i]).float()                           # (4,128,800)
        return x, y
loader = DataLoader(SurfaceDataset(imgs, gts), batch_size=16, shuffle=True)
```
### 6.8 The basic training loop (they will ask where `zero_grad` goes)
```python
model.train()
for epoch in range(epochs):
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()                       # 1. clear old gradients
        loss = loss_fn(model(x), y)           # 2. forward + loss
        loss.backward()                       # 3. compute gradients
        opt.step()                            # 4. update weights
        # sched.step()  (per-step schedulers go here)
```
### 6.9 Training loop with gradient accumulation
See Part 2.6. The key lines: `loss / accum_steps`, step and zero only when `(j+1) % accum_steps == 0`.

### 6.10 Validation loop
```python
model.eval()
with torch.no_grad():                         # no gradients -> less memory
    for x, y in val_loader:
        out = model(x.to(device))
        ...
```
### 6.11 Warm-up + cosine function
See 2.8 (`warmup_cosine`). Use: `LambdaLR(opt, lr_lambda=lambda t: warmup_cosine(t, warmup, total))`.

### 6.12 Early stopping class
See Cell 10 (`EarlyStopping`).

### 6.13 Count parameters
```python
sum(p.numel() for p in model.parameters())                         # all
sum(p.numel() for p in model.parameters() if p.requires_grad)      # trainable
```
### 6.14 Stratified split
```python
from sklearn.model_selection import train_test_split
tr, va = train_test_split(np.arange(len(ids)), test_size=0.15, random_state=42, stratify=combo_labels)
```
### 6.15 Compute F1 from a confusion matrix
```python
f1 = 2*tp / (2*tp + fp + fn); acc = (tp + tn) / (tp + tn + fp + fn)
```
### 6.16 Remove small blobs (post-processing)
Use `cv2.connectedComponentsWithStats` as in `postprocess`.

### 6.17 Horizontal-flip TTA for one model
```python
with torch.no_grad():
    p = torch.sigmoid(model(x))
    pf = torch.sigmoid(model(x.flip(-1))).flip(-1)     # flip input, predict, flip back
    p = (p + pf) / 2
```
### 6.18 Weighted sampling
```python
idx = np.random.choice(tr_idx, size=len(tr_idx), replace=True, p=probs)
# or torch.utils.data.WeightedRandomSampler(weights, num_samples, replacement=True)
```
### 6.19 EMA update
```python
for e, m in zip(ema_tensors, live_tensors):
    e.mul_(d).add_(m.detach(), alpha=1 - d)
```
### 6.20 `pos_weight` for BCE
```python
pos_weight = (neg_pixels / pos_pixels)         # e.g. ~6251 for defect_b on the 1,200 subset
loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))
```
### 6.21 Official score on tiny arrays
```python
def official(preds, truths):                   # lists of boolean masks, one per image-class pair
    dices, fps, empties = [], [], 0; n_empty = 0
    for p, t in zip(preds, truths):
        if t.sum() > 0:
            dices.append(2*(p & t).sum() / (p.sum() + t.sum()))
        else:
            n_empty += 1; fps.append(p.sum() / p.size); empties += (p.sum() == 0)
    return 0.7*np.mean(dices) + 0.2*(1 - np.mean(fps)) + 0.1*empties/n_empty
```
### 6.22 Overlay mask on an image (visual)
```python
import matplotlib.pyplot as plt
plt.imshow(img, cmap="gray"); plt.imshow(np.ma.masked_where(mask == 0, mask), cmap="autumn", alpha=0.6)
```

---

# PART 7: Probable theory questions with answers

**Problem and data**
1. *What are you classifying?* Every pixel, for each of 4 defect types (multi-label pixel-wise binary classification = semantic segmentation). Plus an image-level "defect present?" head.
2. *Why segmentation and not classification?* The metric rewards pixel overlap (Dice), so we need exact regions.
3. *Why is accuracy a bad metric?* ~84% of pairs/98% of pixels are empty; predicting nothing looks great but scores 0.30.
4. *What is RLE?* Run-length encoding: `(start, length)` pairs, 1-indexed, column-major.
5. *What is multi-label?* An image can have several defect types at once (10.5% do).

**Training basics**
6. *What is gradient descent?* Update weights opposite to the loss gradient: `w ← w − lr × grad`.
7. *What is the learning rate?* Step size. Too big diverges, too small is slow.
8. *What is an optimizer?* The rule converting gradients into weight updates (SGD, Adam, AdamW).
9. *Difference between gradient descent and Adam?* Plain gradient descent uses one global step size; Adam keeps running averages of gradient and squared gradient to adapt each weight's step size.
10. *What is AdamW's difference from Adam?* Weight decay is applied directly to the weights (decoupled) instead of through the gradient.
11. *What is weight decay?* Shrinks weights each step; regularisation.
12. *What is a scheduler?* A rule that changes the learning rate over training (warm-up then cosine decay).
13. *Why warm-up?* Random new layers and unstable early statistics: small steps first avoid early divergence.
14. *Why cosine decay?* Big steps early to explore, tiny steps late to settle.
15. *Why `scheduler.step()` per step, not per epoch?* Our schedule is defined in steps; per-epoch stepping leaves it in warm-up (lr 4e-5 after 8 epochs).
16. *What does `zero_grad` do and why?* Clears accumulated gradients because `backward()` adds into `.grad`. Called after every optimizer step.
17. *Then why accumulate gradients on purpose?* To emulate a larger batch within limited memory: skip zeroing for `accum_steps` micro-batches, divide each loss by `accum_steps`, then step and zero.
18. *What is batch size / epoch / iteration?* See 2.3.
19. *What is overfitting and how did you detect it?* Train loss falls, validation does not; compared gap and validation curve; also used early stopping.
20. *What is `model.train()` vs `model.eval()`?* BatchNorm and dropout behave differently.
21. *What is `torch.no_grad()`?* Disables gradient tracking for inference: saves memory and time.
22. *What is backpropagation?* Computing gradients of the loss w.r.t. every weight with the chain rule.

**Models**
23. *Explain U-Net.* Encoder shrinks and extracts context, decoder upsamples to a mask, skip connections bring back fine detail.
24. *What is ResNet's key idea?* Residual connections `out = F(x) + x` let gradients flow in deep networks.
25. *What is EfficientNet?* Efficient MBConv blocks with depthwise-separable convolutions and compound scaling: fewer parameters, similar or better accuracy.
26. *FPN and DeepLabV3+?* FPN merges multi-scale features top-down. DeepLabV3+ uses ASPP (dilated convolutions at several rates) for multi-scale context plus a decoder.
27. *Scratch vs pretrained?* Pretrained starts with ImageNet knowledge: 0.475 → 0.580 with the same architecture.
28. *Why 1-channel input still works with pretrained RGB weights?* smp sums the three first-layer filters; identical to feeding the grey image three times.
29. *Why sigmoid not softmax?* Independent multi-label probabilities.
30. *What does the classification head do?* Predicts per image whether each class is present; used as a gate to remove false alarms on clean images.

**Tricks**
31. *Why AMP?* Faster and less activation memory with 16-bit; weights, gradients, optimizer states stay 32-bit; GradScaler prevents underflow.
32. *Why EMA?* Averaged weights are smoother and more robust than the last raw weights.
33. *What is TTA?* Average predictions on flipped copies (flip predictions back).
34. *Why an ensemble?* Different models make different errors; averaging reduces variance.
35. *What is the bounded sqrt sampler?* Weight `min(sqrt(n_clean/n_g), cap)`; boosts rare combinations without memorising tiny groups.
36. *What is prior shift?* Oversampling defects makes the model expect defects more → more false alarms; fixed by thresholds/min-area/gate.
37. *Why tune post-processing on validation per class?* The metric is a sum of per-class terms; each class has different size/difficulty.
38. *Why is v3 not better than v2?* 0.0006 difference ≪ the seed noise 0.018 (R0 vs R0b); ensembles also share two of three models.
39. *Why choose the checkpoint by official score?* Loss is dominated by background pixels.
40. *What is the noise band?* Score difference between same-setup runs with different seeds; improvements must exceed about twice that.

**Implementation**
41. *Why is data kept in RAM as uint8?* Speed (no disk/JPEG decoding) and memory (1 byte per pixel).
42. *Why `order="F"`?* RLE counts pixels column by column.
43. *Why stratified split?* Keeps rare combinations in both parts.
44. *Why a timeout on weight download?* An earlier run hung forever; now it fails or falls back with a warning.
45. *What does `min_total` / `min_area` do?* Delete tiny blobs / drop too-small masks to reduce false positives.
46. *Where did you use W&B?* Project `dl-genai-project1`: logs losses, official score, Dice, F1, accuracy, false-alarm rate, learning rate.

---

# PART 8: How to survive the viva

**Strategy**
1. **Start every answer with the one-line definition**, then give the reason, then (if asked) the number from your project.
2. If you forget a detail, say what the idea is: *"I don't remember the exact constant, but the idea is..."*. Do not guess numbers.
3. When they ask a "why" (why zero_grad, why scheduler), answer with **problem → fix**: "Without X, Y goes wrong; X fixes it by Z."
4. Keep a sheet of your own numbers: 11,393 images; 48.4% clean; counts 1,081 / 313 / 4,100 / 1,707; 0.475 / 0.580 / 0.631; v2 0.66572; v3 0.66510; noise 0.018; UNet3 1.93 M params; AdamW lr 3e-4 (milestones) and 1e-3 with encoder 3e-4 (v3).
5. For coding questions: **write function name and docstring first**, then loop, then return. Talk while you type.

**Be ready to type from memory:** `rle_decode`, `dice`, `UNet3` (at least `block`, the `__init__` layers and the `forward` skeleton), the training loop with `zero_grad`, the accumulation loop, `warmup_cosine`, counting defects per class, co-occurrence matrix.

**Last-night checklist**
- [ ] Say the problem statement and "what are we classifying" without looking.
- [ ] Explain gradient descent → Adam → AdamW → weight decay in one minute.
- [ ] Explain `zero_grad` vs accumulation in 30 seconds.
- [ ] Explain warm-up + cosine and the per-epoch bug.
- [ ] Draw the UNet3 on paper and write its class.
- [ ] Write the count-defects code (both interpretations).
- [ ] Trace the v3 notebook out loud: load → split → sampler → build → train (loss, AMP, EMA, scheduler) → validate → TTA ensemble → tune → submit.
- [ ] Explain why v3 ≈ v2 using the noise band.
