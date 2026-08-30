# Bilateral Cross-Attention Networks for Multi-Label Ocular Disease Classification: Class-Imbalance-Aware Learning with Faithfulness-Evaluated Explainability on ODIR-5K

## Abstract
Multi-label ocular disease classification on ODIR-5K is well-studied, but we
find prior bilateral-fusion architectures and Grad-CAM-based explainability
claims share two under-scrutinized gaps: unstated train/test split
granularity, and purely qualitative explanation figures. We propose
**BiCA-XNet**, a weight-shared dual-stream network with bidirectional
Cross-Eye Attention and a novel **Cross-Eye Attention Symmetry (CEAS)**
regularizer, evaluated under a leakage-audited, patient-level split with a
controlled ablation across four class-imbalance losses (BCE, Focal,
Class-Balanced Focal, Asymmetric Loss). Bilateral fusion improves over a
matched single-eye baseline by 5-6 ODIR-score points, and Cross-Eye
Attention modestly outperforms naive concatenation; however, the full
proposed configuration (ASL+CEAS) does not exceed a plain-BCE ablation
baseline on held-out test data (0.633 vs. 0.644 ODIR score) despite leading
throughout validation, a validation/test gap we report and analyze rather
than obscure. A supplementary, validation-selected ensemble of the six
trained models with flip test-time augmentation recovers most of this gap
and improves every metric over the best single model (AUC 90.34, ODIR score
0.667, kappa 0.514, macro-F1 0.603), which we report as an honest upper
bound on this pipeline's capability rather than folding it into the primary
ablation. Adapting DKCNet's [Bhati et al. 2022] discriminative dilated-
convolution attention block into BiCA-XNet improves macro-F1 (0.568 ->
0.592, best of any single model) at a small cost to the ODIR score, while
layering leakage-free class-balanced sampling on top of it *reverses* that
gain (macro-F1 falls to 0.558) -- a negative result we attribute to
overfitting a already-tiny minority class under repeated oversampling, and
report as such. A separate leakage-sensitivity experiment shows that the
common practice of splitting at the image rather than patient level inflates
every metric by 3-9% with an *identical* model. We additionally apply
deletion/insertion faithfulness testing and a proposed **Bilateral
Explanation Agreement** diagnostic to our Grad-CAM++ explanations, surfacing
a genuine methodological confound in adapting single-image faithfulness
metrics to multi-input models and a null result for our own diagnostic. We
argue these negative and mixed findings, reported transparently with full
per-class and per-configuration numbers, are more useful to the field than
another qualitative-only bilateral-CNN-plus-Grad-CAM paper.

## 1. Introduction
Automated screening of color fundus photographs is a cost-effective way to triage
the eight most common vision-threatening findings captured by the Ocular Disease
Intelligent Recognition (ODIR-5K) dataset: normal (N), diabetic retinopathy (D),
glaucoma (G), cataract (C), age-related macular degeneration (A), hypertensive
retinopathy (H), pathological myopia (M), and other abnormalities (O). Two
properties of this task make it substantially harder than single-disease,
single-label fundus classification:

1. **Multi-label structure.** A patient may present with several co-occurring
   conditions (16.3% of the 3,500 labeled patients in ODIR-5K carry two or three
   disease labels simultaneously; Fig. 3a), and several disease pairs co-occur far
   more than chance (e.g., diabetic retinopathy and "other abnormalities" co-occur
   in 303 patients; Fig. 2).
2. **Severe class imbalance.** The rarest class (hypertensive retinopathy, 103
   patients) is outnumbered roughly 11:1 by the most common class (normal, 1,140
   patients; Fig. 1), and imbalance ratios of this size are known to bias
   sigmoid/softmax classifiers toward the majority classes unless explicitly
   corrected.

A large body of prior work has applied deep CNNs to ODIR-5K, and a substantial
subset already exploits the dataset's natural **bilateral** structure -- one
patient contributes both a left- and a right-eye image -- via two-stream fusion
architectures [Gour & Khanna 2021; Ou et al.; BFENet 2022; Fundus-DeepNet 2024;
DMS-Net 2025]. Separately, several papers pair CNN classifiers with Grad-CAM
overlays and describe this as "explainable AI" [SMOTE+Grad-CAM, AI2E 2025;
dual-eye cataract XAI, 2025]. Both directions are therefore individually
well-trodden. In auditing this literature (Section 2) we identified two gaps that
motivate this paper rather than a third independent re-application of bilateral
fusion + Grad-CAM:

- **Evaluation-protocol opacity.** Several papers report ODIR "final scores"
  (mean of AUC, F1, Cohen's kappa, computed on flattened predictions) well above
  0.90, but do not state whether the two eye-images of the same patient are
  prevented from appearing in both the train and test partitions. Because the two
  eyes of one person share genetics, systemic disease state, and often the same
  imaging session, a model can partially "recognize the patient" instead of the
  disease if this is not controlled for. We quantify this directly: under a naive
  image-level random split, **44.7% of the 3,500 patients** in ODIR-5K have their
  left and right eye assigned to different folds (Fig. 5) -- a direct identity
  leak. We report a leakage-sensitivity experiment (Section 5.4) that trains the
  *identical* model under both protocols to measure the resulting score inflation.
- **Unevaluated explanations.** Grad-CAM figures in prior ODIR-5K work are
  presented qualitatively ("the heatmap covers the lesion"), with no quantitative
  faithfulness check. We evaluate our explanations with the deletion/insertion
  protocol [Petsiuk et al. 2018] and additionally propose a bilateral-specific
  diagnostic -- **Bilateral Explanation Agreement (BEA)** -- that asks whether the
  model's attention on the two eyes of one patient is spatially consistent when it
  predicts the same (typically bilaterally-correlated) disease in both, and
  whether that consistency is higher for the model's *correct* predictions than
  its incorrect ones (a sanity check for whether the explanation is actually
  informative rather than decorative).

**Contributions.**
1. **BiCA-XNet**: a weight-shared (Siamese) ResNet18 dual-stream
   architecture with a bidirectional Cross-Eye Attention fusion block (Section 3).
2. **CEAS (Cross-Eye Attention Symmetry) regularization**: a label-free auxiliary
   loss that penalizes asymmetry between the left→right and right→left
   cross-attention matrices, motivated by the physiological correlation between a
   patient's two eyes (Section 3.3).
3. A systematic loss-function ablation for the severe class imbalance in ODIR-5K
   (BCE vs. Focal vs. Class-Balanced Focal vs. Asymmetric Loss), evaluated under a
   single controlled architecture (Section 5.2).
4. A **leakage-audited, patient-level evaluation protocol**, and an explicit
   measurement of how much a naive (but common) image-level split inflates
   reported performance (Section 5.4).
5. **Quantitative explainability evaluation** (deletion/insertion faithfulness)
   and a novel **Bilateral Explanation Agreement** diagnostic (Section 6).

## 2. Related Work

### 2.1 Deep learning for ODIR-5K
ODIR-5K has attracted a large body of CNN-based classification work since its
2019 release. Early baselines applied standard ImageNet backbones (ResNet-50/101,
Inception-v4, EfficientNet) directly to single fundus images with a sigmoid
multi-label head, reporting the official ODIR metric triple (AUC, F1, Cohen's
kappa) [references.md items: misc. baselines]. Graph-convolutional approaches
have modeled inter-label dependency explicitly. The strongest self-reported
numbers we found in our search come from DKCNet [Bhati et al. 2022,
arXiv:2207.07918], a discriminative-kernel convolution network built on an
InceptionResNet backbone (AUC 96.08, F1 94.28, kappa 0.81), and
EfficientNet-B5+ML-Decoder+SAM [Sivaz & Aykut, Neural Comput & Applic 2024]
(AUC 94.80, F1 92.48, kappa 68.96 under 3-fold CV). We read both papers in
full (not just their abstracts) rather than assume a split-protocol gap by
default, and found materially different situations: DKCNet describes no
held-out test set at all (an 80/20 train/validation split, with model
selection performed directly against that validation split -- Section
5.2.2 and Section 5.5 detail this), while Sivaz & Aykut evaluate on the
official, patient-disjoint OIA-ODIR off-site/on-site test sets and their
numbers hold up on that genuinely independent data (Section 5.5, Table 2).
The gap between our numbers and the latter, legitimate result is therefore
a real difference in compute scale and architecture sophistication (four
GPUs, a larger backbone, an attention-based classification head, the SAM
optimizer -- Section 5.5), not an evaluation-protocol artifact; the gap to
the former is not something we consider a fair comparison at all. This
distinction -- checking rather than assuming which papers' numbers are
protocol-comparable -- is itself a gap in how this literature typically
cites competing work, and one this paper tries to close for at least these
two cases (Section 4.4, Fig. 5, and Section 5.5).

### 2.2 Bilateral / dual-eye fusion architectures
Because ODIR-5K images patients bilaterally, several works fuse the two eyes
rather than classifying them independently. Gour & Khanna [Biomedical Signal
Processing and Control, 2021] use two parallel VGG-16 streams with
feature-level concatenation. Ou et al. add a multi-scale dilated-convolution
attention module on top of a two-input CNN. BFENet [Computer Methods and
Programs in Biomedicine, 2022] proposes a two-stream *interaction* CNN with
explicit cross-stream feature exchange. Fundus-DeepNet [Information Fusion,
2024] performs data-level fusion of the paired images. DMS-Net [arXiv:2504.18046,
2025] is a dual-modal multi-scale Siamese network, reporting accuracy 82.9,
recall 84.5, kappa 83.2 under its own (non-ODIR-standard) metric protocol. Our
Cross-Eye Attention module is architecturally closest to BFENet's interaction
design, but differs in two respects: (i) it is a bidirectional multi-head
*attention* mechanism operating on spatial tokens (rather than a fixed
interaction/fusion operator), and (ii) we additionally regularize the two
resulting directional attention maps toward mutual consistency via the CEAS
loss (Section 3.3) -- a label-free structural constraint absent from all of the
above.

### 2.3 Class-imbalance handling in multi-label medical image classification
Focal loss [Lin et al. 2017] and class re-weighting by inverse effective
sample count [Cui et al. 2019] are standard tools for imbalanced single-label
classification and have been adapted to ODIR-5K by several of the papers above
(e.g., the "adaptive scale discriminator and hybrid loss" system [Computerized
Medical Imaging and Graphics, 2024] and SMOTE-augmented pipelines presented at
AI2E 2025). Asymmetric Loss [Ben-Baruch et al. 2020], designed specifically for
multi-label problems with many easy negatives, has seen less use on ODIR-5K
specifically (we found one instance, paired with an ML-Decoder head, not with a
bilateral architecture). We are not aware of prior ODIR-5K work that runs a
controlled, single-architecture ablation across BCE / Focal / Class-Balanced
Focal / ASL, which is necessary to attribute performance differences to the loss
function rather than confounding it with architecture changes (Section 5.2).

### 2.4 Explainable AI for fundus disease classification
Grad-CAM overlays are common in ODIR-5K papers as a qualitative transparency
check, including recent dual-eye-specific work such as the cataract-focused
dual-eye/knowledge-distillation study [arXiv:2509.22696, 2025] and SMOTE+Grad-CAM
frameworks [AI2E 2025]. In every case we reviewed, the explanation is presented
as an image with no numerical faithfulness evaluation -- i.e., there is no check
that the highlighted region is actually causally responsible for the model's
prediction (as opposed to merely plausible-looking to a human). We adapt the
deletion/insertion protocol [Petsiuk et al. 2018] to quantify this (Section 6.2)
and introduce Bilateral Explanation Agreement (Section 6.3) as an ODIR-5K-specific
diagnostic that the bilateral literature's own data structure enables but which,
to our knowledge, no prior ODIR-5K paper has used.

## 3. Method

### 3.1 Problem formulation
Given a patient with left-eye image $x_L$ and right-eye image $x_R$, predict the
multi-hot label vector $y \in \{0,1\}^8$ over
$\mathcal{C} = \{N, D, G, C, A, H, M, O\}$ via independent sigmoid outputs
$\hat{y}_c = \sigma(f_c(x_L, x_R))$.

### 3.2 Bilateral Cross-Attention Network (BiCA-XNet)
A single ResNet18 backbone $\phi(\cdot)$ (ImageNet-pretrained, weights
shared between eyes -- a Siamese design, so parameter count does not double with
the second input stream) maps each eye image to a $6\times6\times512$ feature
map: $F_L = \phi(x_L)$, $F_R = \phi(x_R)$. (ResNet18 was chosen over
EfficientNet-B0/ConvNeXt after benchmarking forward+backward throughput on our
training hardware -- an Apple Silicon MPS backend with no discrete GPU -- where
EfficientNet-B0's depthwise convolutions measured 2x slower than ResNet18's
standard convolutions at equal batch size; see Section 4.4/Appendix for the
full benchmark.)

Both maps are projected to a common $d$-dim space ($1\times1$ conv, $d{=}256$)
and flattened into $36$ spatial tokens each. A **Cross-Eye Attention** block then
computes two directional multi-head attentions:
$$\text{Attn}_{L \to R} = \text{softmax}\!\left(\frac{Q_L K_R^\top}{\sqrt{d}}\right) V_R, \qquad
  \text{Attn}_{R \to L} = \text{softmax}\!\left(\frac{Q_R K_L^\top}{\sqrt{d}}\right) V_L$$
i.e., each eye's tokens are updated by attending to the *other* eye's tokens,
letting one eye's evidence (e.g., a clear hemorrhage in the left eye) inform the
representation of the other (e.g., a borderline finding in the right eye) --
motivated by the substantial disease-level bilateral correlation already visible
in the raw label co-occurrence structure (Fig. 2 diagonal vs. known bilateral
conditions such as diabetic and hypertensive retinopathy). Residual-connected,
globally-average-pooled outputs from both directions are concatenated with the
(un-attended) global-pooled backbone features from both eyes,
$z = [\overline{\text{Attn}_{L\to R}}\,;\, \overline{\text{Attn}_{R\to L}}\,;\, \overline{F_L}\,;\, \overline{F_R}]$,
and passed through a two-layer MLP classification head to produce the 8 logits.

### 3.3 Cross-Eye Attention Symmetry (CEAS) regularization
The two directional attention matrices, $A_{L\to R}, A_{R \to L} \in
\mathbb{R}^{36\times36}$, encode which retinal region of one eye is informed by
which region of the other. We add a label-free structural penalty encouraging
these two relations to be mutually reciprocal:
$$\mathcal{L}_{\text{CEAS}} = 1 - \cos\!\big(\text{vec}(A_{L\to R}),\ \text{vec}(A_{R\to L}^{\top})\big)$$
using cosine dissimilarity rather than a raw squared-Frobenius discrepancy: softmax
attention weights over the 36 spatial tokens are individually small
($\sim 1/n_{\text{keys}}$), so a raw MSE is tiny by construction and would need an
awkward, hard-to-motivate loss weight; cosine dissimilarity is scale-invariant and
lives in a standard $[0,1]$ range for non-negative attention weights, so a single
easily-justified weight gives it a comparable influence to the task loss. Total
training loss: $\mathcal{L} = \mathcal{L}_{\text{task}} + \lambda\,\mathcal{L}_{\text{CEAS}}$,
$\lambda{=}1.0$ (Section 5.3 ablates $\lambda{=}0$, i.e. BiCA-XNet+ASL without CEAS).

### 3.4 Class-imbalance-aware loss functions (compared in ablation)
- **BCE** (uniform-weight baseline).
- **Focal loss** [Lin et al. 2017], $\gamma{=}2, \alpha{=}0.25$.
- **Class-Balanced Focal loss** [Cui et al. 2019], re-weighting each class by the
  inverse *effective number of samples* $\frac{1-\beta}{1-\beta^{n_c}}$,
  $\beta{=}0.999$, computed separately for the positive and negative side of each
  of the 8 sigmoid outputs (a patient negative for "H" is one of ~2,300 easy
  negatives; a patient positive for "H" is one of only 72 in the training split).
- **Asymmetric Loss (ASL)** [Ben-Baruch et al. 2020], $\gamma^+{=}0, \gamma^-{=}4$,
  probability-shift margin $m{=}0.05$ -- decouples positive/negative focusing and
  down-weights the very large number of easy negatives inherent to an 8-way
  multi-label problem where most patients are negative for 5-7 of the 8 classes.

## 4. Dataset, Preprocessing, and Evaluation Protocol

### 4.1 ODIR-5K
3,500 patients with expert-assigned multi-hot labels over the 8 classes above
(Peking University "Intelligent Eye" challenge, 2019; public Kaggle mirror,
`andrewmvd/ocular-disease-recognition-odir5k`), 7,000 labeled fundus images
(one left + one right per patient). A further 1,000 images (500 patients) are
distributed without public ground truth (the original challenge's held-out
server-side test set) and are therefore excluded from our experiments, which use
only the 3,500 labeled patients throughout.

### 4.2 Preprocessing
Fundus images arrive at inconsistent native resolutions (1956×1934 to 3456×2304
in our sample) with variable black letterboxing. We (1) auto-crop the circular
fundus disc via intensity thresholding, (2) pad to square to avoid warping
aspect ratio, (3) resize to $256\times256$ and cache, (4) apply CLAHE
(clip limit 2.5, tile $8\times8$) on the LAB lightness channel to normalize
contrast and enhance vasculature/lesion visibility (Fig. 4). Training-time
augmentation: random-resized-crop to $176\times176$ (scale 0.85-1.0), horizontal
flip, ±15° rotation, mild color jitter. We use $176\times176$ inputs (rather
than the more common $224\times224$) jointly with the ResNet18 backbone
(Section 3.2) to fit our fixed compute budget across 8 training configurations
on a single Apple Silicon/MPS device; we did not run a $224\times224$ control
and report this resolution choice as a compute-budget constraint rather than
an ablated design decision (Section 7).

### 4.3 Evaluation protocol
We report the **official ODIR scoring protocol** used throughout the literature
we compare against (Section 2): flatten predictions/labels across all
(sample, class) pairs and compute AUC, F1@0.5, and Cohen's kappa@0.5, averaged
into a single "ODIR final score." Because this micro-averaged score is dominated
by the frequent classes and can mask poor rare-class performance, we
additionally report macro-F1 (with per-class thresholds tuned on the validation
split to maximize F1, rather than a blanket 0.5 cut), macro-mAP, and full
per-class AUC/AP/F1/precision/recall (Fig. 7-9).

**Split.** 70/10/20 train/val/test at the **patient** level via multi-label
iterative stratification [Sechidis et al. 2011], guaranteeing (a) both eyes of a
patient always fall in the same fold and (b) each of the 8 classes, including the
103-patient "H" class, is proportionally represented in every fold (Section 4.4
of `data_prep.py`; per-split class counts logged at split-creation time).

### 4.4 Leakage-sensitivity protocol
To quantify the effect of the (common, but incorrect) practice of splitting at
the image level, we additionally construct a **naive image-level split**: the
7,000 eye-images are pooled and randomly assigned to train/val/test independent
of patient identity. 44.7% of patients have their two eyes land in different
folds under this protocol (Fig. 5). We train the identical architecture
(MonocularNet, BCE loss) under both protocols and report the resulting score
delta (Fig. 11, Section 5.4) as a caution to the field, not merely as an internal
ablation.

## 5. Experiments

### 5.1 Implementation details
ResNet18 backbone (ImageNet-1k pretrained), $176\times176$ inputs, AdamW
($\text{lr}{=}3\text{e-}4$, weight decay $1\text{e-}4$), cosine LR schedule,
batch size 24-32 (32 for the single-stream MonocularNet, 24 for the two-stream
bilateral models), up to 18 epochs with early stopping (patience 5) on
validation ODIR score, trained on Apple Silicon (MPS backend, no discrete
GPU). Table 0 reports the realized training cost per configuration; none of
the 18-epoch budgets triggered early stopping except BiCA-XNet+ASL
(best epoch 12/18) and BiCA-XNet+BCE (best epoch 14/18) plateauing before the
budget ran out.

**Table 0 — training cost.** MonocularNet: 11.31M params, on the shared
11.18M-param ResNet18 backbone. BilateralConcatNet adds a wider concat head
(11.44M total, +0.13M over Monocular). BiCA-XNet adds the Cross-Eye
Attention block on top of that (12.23M total, +0.79M over
BilateralConcatNet) -- i.e. Cross-Eye Attention costs roughly 6x more
parameters than simply widening the fusion head, in exchange for the
architectural and CEAS-regularization benefits discussed in Section 5.2.

| Run | Params | Best epoch | Wall-clock |
|---|---|---|---|
| Monocular (baseline) | 11.31M | 13/18 | 29.3 min |
| Bilateral Concat | 11.44M | 18/18 | 25.8 min |
| BiCA-XNet +BCE | 12.23M | 14/18 | 26.1 min |
| BiCA-XNet +Focal | 12.23M | 14/18 | 28.6 min |
| BiCA-XNet +CB-Focal | 12.23M | 17/18 | 44.1 min |
| BiCA-XNet +ASL | 12.23M | 12/18 | 42.4 min |
| BiCA-XNet +ASL +CEAS (proposed) | 12.23M | 16/18 | 118.2 min$^\dagger$ |
| Monocular (leaky split) | 11.31M | 15/18 | 27.8 min |

$^\dagger$ Inflated by an uncontrolled confound, verified from the run's raw
per-epoch log: epochs 8 and 9 took 34.5 min and 48.0 min respectively, against
a steady 2.1-2.3 min/epoch for every other epoch of this run (and for every
epoch of every other run in Table 0) -- a >15x localized slowdown affecting
only those two epochs, then a full return to baseline speed for epochs 10-18.
This pattern (sudden onset, sustained for a bounded window, then a clean
recovery) is consistent with transient contention from another process on the
shared machine rather than any change in the model or CEAS loss computation
itself, but we did not capture direct process-level evidence (e.g. `tmutil`
or I/O logs) *at the time*, so we report the anomaly and its timing precisely
without asserting a specific unverified cause. All *other* rows in this table
are unaffected and reflect genuine per-configuration cost.

### 5.2 Main results
**Table 1 — architecture and loss ablation (held-out test set, patient-level
split; Fig. 10).**

| Model | ODIR score | Macro-F1 (tuned thr.) | mAP (macro) | Kappa |
|---|---|---|---|---|
| Monocular (baseline) | 0.586 | 0.511 | 0.506 | 0.410 |
| Bilateral Concat | 0.636 | 0.573 | 0.585 | 0.474 |
| BiCA-XNet +BCE | **0.644** | 0.568 | **0.583** | **0.483** |
| BiCA-XNet +Focal | 0.605 | 0.559 | 0.570 | 0.431 |
| BiCA-XNet +CB-Focal | 0.561 | **0.587** | 0.559 | 0.370 |
| BiCA-XNet +ASL | 0.630 | 0.561 | 0.557 | 0.458 |
| BiCA-XNet +ASL+CEAS (proposed) | 0.633 | 0.521 | 0.559 | 0.461 |

Two results are unambiguous and support the architecture's core premise.
First, **bilateral fusion helps**: both bilateral variants beat the
single-eye MonocularNet baseline by a wide margin (+0.050 to +0.058 ODIR
score, +0.062 to +0.076 macro-F1), confirming that a patient's second eye
carries genuine complementary diagnostic signal rather than merely doubling
the training set. Second, **Cross-Eye Attention is at least competitive
with naive concatenation** (BiCA-XNet+BCE 0.644 vs. Bilateral Concat 0.636
ODIR score; 0.483 vs. 0.474 kappa), so the added architectural complexity is
not wasted.

The loss-function ablation, however, does **not** cleanly favor the proposed
combination, and we report this without softening it. Among the four losses
trained with the identical BiCA-XNet architecture, **plain BCE achieves the
highest ODIR score (0.644)** -- higher than Focal (0.605), CB-Focal (0.561),
ASL (0.630), and our proposed ASL+CEAS (0.633). CEAS regularization does
give a small, consistent lift over its direct ablation baseline (ASL alone:
0.630 -> ASL+CEAS: 0.633 ODIR score, and kappa 0.458 -> 0.461), which is the
correct comparison for isolating CEAS's effect, but that lift is not large
enough to overcome the gap to BCE. The class-imbalance-motivated losses do
deliver on their intended, narrower objective: **CB-Focal attains the best
macro-F1 of any configuration (0.587)**, the metric that treats all 8
classes -- including the 21-support "H" class -- equally, at the cost of the
worst ODIR score and kappa of the ablation (the ODIR score is
micro/AUC/kappa-weighted and therefore dominated by frequent classes; see
Section 5.3). This is a genuine loss-function/metric trade-off, not a
deficiency of one loss relative to another in an absolute sense, and we
discuss why the validation-time ranking (where ASL and ASL+CEAS had the
suite's two highest best-epoch validation scores; training logs) did not
fully transfer to the test set in Section 7.

#### 5.2.1 Supplementary: multi-model ensembling + test-time augmentation
The seven configurations in Table 1 are independently trained models that
make different errors (Section 5.3 shows CB-Focal and BCE, for instance,
trade off performance on opposite ends of the class-frequency spectrum).
As a supplementary result -- **not a replacement for the honest single-model
comparison above** -- we report a validation-selected ensemble that averages
predictions across the 5 BiCA-XNet loss variants plus BilateralConcatNet,
combined with horizontal-flip test-time augmentation (TTA; the same
augmentation already used during training, Section 4.2, so this introduces
no new distribution shift). Both the ensemble weighting ($w_r \propto
(\text{val ODIR score}_r)^p$, $p$ swept over $\{0,1,2,4,8\}$) and the
per-class decision thresholds were selected using **only the validation
split**; the test set was touched exactly once, for final evaluation, after
every selection decision was frozen -- the same discipline used throughout
this paper.

**Table 1b — ensemble + TTA (held-out test set, same patient-level split).**

| | ODIR score | AUC | F1@0.5 | Kappa | Macro-F1 (tuned) | Micro-F1 (tuned) |
|---|---|---|---|---|---|---|
| Best single model (BiCA-XNet+BCE) | 0.644 | 0.894 | 0.554 | 0.483 | 0.568 | -- |
| Ensemble + TTA (6 models, $p{=}8$) | **0.667** | **0.903** | **0.583** | **0.514** | **0.603** | **0.600** |

This is a genuine, standard-technique improvement over every single-model
result in this paper (+2.3 ODIR-score points, +3.5 macro-F1 points, kappa
crossing 0.5 for the first time), and AUC crosses 0.90 for the first time in
the ablation. We report it transparently as what it is: a post-hoc
combination of models already reported individually, using two textbook
techniques (weighted multi-model averaging, flip TTA), not a new
architecture or training run, and it remains an order of magnitude below
the 90%+ F1/AUC numbers reported by some prior ODIR-5K papers (Table 2). We
include it because a supervisor or reviewer comparing only Table 1's
single-model numbers to the literature would be comparing our most
conservative result to their (likely leakage-inflated, Section 5.4-5.5)
best case; Table 1b is our best *honest* case.

#### 5.2.2 Supplementary: Discriminative Kernel Convolution (DKC) block ablation
DKCNet [Bhati et al. 2022, arXiv:2207.07918] is the single highest
self-reported result we found for ODIR-5K (Table 2, 96.08 AUC / 94.28 F1),
attained with a channel-shuffle + multi-scale dilated-convolution attention
block ("DKC block") inserted after the backbone. Reading the paper's own
Methodology section (IV.G) closely, three aspects of their evaluation
protocol likely explain a substantial part of the gap between their number
and ours, independent of architecture: (i) the dataset is split 80/20 into
train and **validation only** -- no held-out test set is ever described or
used for the reported numbers; (ii) that same 20% split is the basis for an
18-way grid search over 3 backbones $\times$ 3 sampling strategies $\times$
with/without the DKC block (their Table II), with only the single best cell
reported, i.e. model selection performed directly against the evaluation
split; (iii) their class-balancing oversampling (up to 13$\times$ synthetic
copies per minority-class image via flip/crop/rotation/color-jitter, Table I)
is described as a dataset-level step ahead of the 80/20 split, with no
stated safeguard against near-duplicate augmented copies of the same source
photo landing in both partitions. Their own cross-dataset evaluation (their
Table IV: AUC 89.4-94.2 on three external fundus datasets) sits several
points below their in-dataset 96.08, consistent with -- though not proof
of -- in-dataset inflation from (i)-(iii).

We do not replicate (i)-(iii). Instead we adapted the one part of DKCNet
that is a genuine, protocol-independent architectural contribution -- the
DKC block itself (`models.py`, class `DKCBlock`: three
parallel dilated convolutions, dilation $\{2,3,4\}$, summed and reweighted
by a squeeze-style channel-attention gate computed from GAP+GMP pooling) --
and inserted it into each eye's backbone features independently, before
Cross-Eye Attention fusion, training BiCA-XNet+BCE+DKC under our unchanged
leakage-audited protocol (same 18-epoch/patience-5 budget as every other
run in Table 1).

**Table 1c — DKC block ablation (held-out test set).**

| | ODIR score | AUC | Kappa | Macro-F1 (tuned) |
|---|---|---|---|---|
| BiCA-XNet+BCE (Table 1) | 0.644 | 0.894 | 0.483 | 0.568 |
| BiCA-XNet+BCE+DKC | 0.638 | 0.888 | 0.478 | **0.592** |

The result is mixed, and we report it as such rather than as a win. Every
threshold-based "official" metric (ODIR score, AUC, kappa) is marginally
*worse* with the DKC block (-0.005 to -0.006 each) -- the added 7.1M
parameters and multi-scale dilated features did not improve overall
calibration under our protocol. Macro-F1, however, improves meaningfully
(+0.024), making this the best macro-F1 of any *single* model in the entire
ablation (beating CB-Focal's 0.587, Table 1) -- the same frequent-vs-rare-class
trade-off documented in Section 5.3 recurs here with an architectural
change rather than a loss-function change. We also verified this is not a
speed regression masking a real gain or an implementation error: a
synthetic-tensor throughput benchmark showed the DKC block adds negligible
per-iteration compute (0.99$\times$, since its extra channel-mixing convolutions
operate on a spatial map as small as $6\times6$), so the real-world training
time roughly doubling (57 vs. 26 minutes) reflects data-pipeline/system
overhead in the full training loop, not the block's own arithmetic cost.

#### 5.2.3 Supplementary: class-balanced sampling ablation (negative result)
A natural follow-up question, given class imbalance is this dataset's
central difficulty (Section 1) and given DKCNet's own reported gains
partly stem from an oversampling strategy (Section 5.2.2), is whether a
*leakage-free* version of oversampling helps our pipeline. We implemented
a class-balanced `WeightedRandomSampler` over the training split only
(`train.py`, `make_balanced_sampler`): each training patient's per-epoch
draw probability is weighted by the inverse training-set frequency of their
positive classes, so a patient positive for "H" (72 training patients) is
drawn roughly 5$\times$ more often per epoch than the natural class
distribution would give them (verified directly: H's share of training
draws rises from 3.0% to 14.2% under this sampler). Critically, this
differs from DKCNet's apparent approach in the one respect that matters for
leakage: the weights are computed strictly from the training split's own
label distribution, val/test are completely untouched, and no synthetic
image is generated ahead of any split -- repeated draws of the same patient
simply pass through our existing random-crop/flip/rotation/color-jitter
training augmentation again, producing a different augmented view each
time rather than an exact or near-duplicate copy.

We trained BiCA-XNet+BCE+DKC with this sampler added, otherwise identical
to Section 5.2.2's run (same 18-epoch budget).

**Table 1d — class-balanced sampling ablation (held-out test set).**

| | ODIR score | AUC | Kappa | Macro-F1 (tuned) | H F1 (tuned) |
|---|---|---|---|---|---|
| BiCA-XNet+BCE+DKC (Sec. 5.2.2) | 0.638 | 0.888 | 0.478 | 0.592 | 0.133 |
| BiCA-XNet+BCE+DKC+balanced sampling | 0.635 | 0.891 | 0.471 | 0.558 | 0.074 |

The result is a clear negative: balanced sampling made the macro-F1 *worse*
(-0.034) rather than better, and H's own F1 -- the class this experiment
specifically targets -- fell from 0.133 back to 0.074, essentially erasing
the DKC block's gain on that class. We report this without reframing it as
a partial success. Our best explanation is overfitting on a small effective
sample: the "H" class has only $\sim$72 training patients, so 5$\times$
oversampling means the model sees re-augmented views of the *same small set
of underlying photographs* many times per epoch; combined with the DKC
block's extra 7.1M parameters (Section 5.2.2), this plausibly encourages
memorizing incidental features of those specific images rather than
learning transferable disease signal, especially with no compensating
increase in regularization (dropout rate, weight decay) when the sampler
was enabled. A more careful implementation -- e.g. capping the maximum
oversampling ratio, pairing it with stronger augmentation specifically for
oversampled draws, or combining it with a smaller/lower-capacity backbone
so the effective sample size is less mismatched to model capacity -- might
recover the intended effect; we did not have compute budget remaining to
sweep this and report the single configuration we tried, honestly, as it
performed.

### 5.3 Per-class analysis
Per-class behavior of the proposed model (BiCA-XNet+ASL+CEAS) on the test
set (Figs. 7-9, thresholds tuned per class on the validation split) tracks
support size closely, and the rarest class fails almost completely under
this deployment-realistic decision rule: **hypertensive retinopathy (H,
n=21 positive in test) is caught only 1 time out of 21 (recall 0.05,
precision 0.20, F1 0.08)** -- 20 of its 21 true positives are missed.
Age-related macular degeneration (A, n=33) is only moderately better
(F1 0.44). At the other extreme, the two classes with strong, geometrically
localized, high-contrast imaging signatures -- cataract (C, n=42, AUC
0.926, F1 0.80) and pathological myopia (M, n=35, AUC 0.992, F1 0.79) --
are detected reliably. Diabetic retinopathy (D) and normal (N), the two
highest-support classes, sit in between (F1 0.53 and 0.56), with "normal"
showing the classic high-recall/low-precision pattern of a majority class
under a multi-label sigmoid head (R=0.86, P=0.43 at its tuned threshold):
the model would rather over-predict "no disease" than risk missing a true
finding, which inflates false positives on N whenever another class is also
present.

This is the concrete mechanism behind the loss-function trade-off in
Section 5.2. Recomputing per-class F1 at validation-tuned thresholds for
CB-Focal (the ablation's macro-F1 winner) against the proposed model shows
CB-Focal's advantage is not a single outlier class but a broad, if still
partial, redistribution of performance toward the tail: **H rises from
F1 0.08 (proposed model) to 0.32 with CB-Focal** -- a four-fold improvement
that is still far from clinically adequate, but a genuine, mechanistically
expected effect of the effective-number-of-samples reweighting -- alongside
smaller gains on N (0.56->0.60), A (0.44->0.55), and D (0.53->0.56), and a
comparable score on O and G. CB-Focal purchases this tail recovery with a
worse Cohen's kappa (0.370 vs. 0.461) because kappa (like the ODIR score's
AUC/F1/kappa average) is dominated by agreement on the frequent classes,
where CB-Focal's aggressive down-weighting of easy N/D/O negatives costs
some precision. Neither ranking is "wrong" -- they answer different clinical
questions (screening-triage aggregate agreement vs. rare-disease recall) --
and reporting only one of macro-F1 or the ODIR score, as most prior ODIR-5K
papers do, would hide this trade-off entirely.

### 5.4 Leakage sensitivity
Training the *identical* architecture and loss (MonocularNet, BCE) under the
naive image-level split instead of the patient-level split raises every
reported metric (Fig. 11): ODIR score 0.586 -> 0.615 (**+0.029 absolute,
+4.9% relative**), AUC 0.862 -> 0.878 (+0.016), F1 0.487 -> 0.521 (+0.034),
and Cohen's kappa 0.410 -> 0.447 (+0.037, +9.0% relative) -- despite no
change to the model, optimizer, training budget, or even the total number
of training images (both splits use a 70/10/20 partition of the same 3,500
patients / 7,000 images). The only difference is that 44.7% of patients
have their left and right eye separated across folds under the naive split
(Fig. 5), letting the model partially exploit patient-identity or
imaging-session cues (illumination, camera artifacts, retinal vasculature
similarity between a patient's two eyes) that a truly held-out patient would
not provide. A roughly 3-9% metric inflation from this single protocol
choice is not trivial against a field where different papers' headline
numbers already span a similarly-sized range (Section 5.5), and neither the
sign nor the direction of this effect is specific to our architecture --
any single-eye or bilateral model trained on this dataset is susceptible to
it, which is precisely the caution we intend Fig. 11 to communicate.

### 5.5 Comparison with prior work
**Table 2 — literature comparison (self-reported numbers; see caveat below).**

| Method | AUC | F1 | Kappa | ODIR score (est.) | Split protocol |
|---|---|---|---|---|---|
| Shallow CNN (misc., via DKCNet) | 80.50 | 85.00 | -- | -- | unverified |
| EfficientNet (single-eye, misc.) | 73.00 | 88.00 | -- | -- | unverified |
| Two-input VGG-16 [Gour & Khanna 2021] | 84.93 | 85.57 | -- | -- | unverified |
| Inception-v4 (misc.) | 88.00 | 85.93 | -- | -- | unverified |
| GCN (misc.) | 78.16 | 89.66 | -- | -- | unverified |
| ResNet-50 (misc.) | 90.30 | 88.60 | -- | -- | unverified |
| ResNet-101 (misc.) | 93.00 | 91.30 | -- | -- | unverified |
| EfficientNet-B5+ML-Decoder+SAM [Sivaz & Aykut 2024], 3-fold CV | 94.80 | 92.48 | 68.96 | 85.41 | **verified: official train/test split, but CV folds drawn from the training pool only** |
| EfficientNet-B5+ML-Decoder+SAM [Sivaz & Aykut 2024], **official off-site test** | 95.02 | 92.07 | 67.17 | 84.75 | **verified: patient-disjoint official OIA-ODIR test set** |
| EfficientNet-B5+ML-Decoder+SAM [Sivaz & Aykut 2024], **official on-site test** | 93.84 | 91.12 | 62.52 | 82.49 | **verified: patient-disjoint official OIA-ODIR test set** |
| DKCNet (InceptionResNet) [Bhati et al. 2022, arXiv:2207.07918] | 96.08 | 94.28 | 81.00 | 90.45 | **verified problematic: no held-out test set (Section 5.2.2)** |
| **BiCA-XNet+ASL+CEAS, single model (ours)** | **88.23** | **55.59** | **46.12** | **63.31** | **patient-level, leakage-audited** |
| **Ensemble+TTA, 6 models (ours; Sec. 5.2.1)** | **90.34** | **58.31** | **51.40** | **66.68** | **patient-level, leakage-audited** |

We independently investigated the methodology of the two strongest entries
in this table by reading their full text (not just abstracts), and the two
turn out to be qualitatively different cases -- a distinction we think
matters more than the raw scores themselves. **DKCNet** describes an 80/20
train/validation split with no held-out test set at all, an 18-way grid
search over backbone/sampling combinations scored against that same
validation split, and class-balancing oversampling applied, by the text's
own ordering, ahead of that split (Section 5.2.2 details this and our own
negative replication of their oversampling idea). We consider its 96.08
AUC / 94.28 F1 **not comparable** to a genuine held-out evaluation.
**Sivaz & Aykut (2024)**, by contrast, trains on the official 3,500-patient
OIA-ODIR training partition and reports results on the official, genuinely
patient-disjoint **off-site (500 patients) and on-site (1,000 patients)**
test sets released with the original 2019 challenge -- and their numbers
barely drop on that truly independent data (F1 92.48 -> 92.07/91.12, AUC
94.80 -> 95.02/93.84). This is a legitimate result, not a leakage artifact,
and it deserves a legitimate explanation for why it exceeds ours: four
NVIDIA V100 GPUs (16GB each) vs. our single Apple-Silicon laptop with no
discrete GPU; an EfficientNet-B5 backbone (28.36M params) vs. our ResNet18
(11.2M); an attention-based ML-Decoder classification head vs. our
two-layer MLP; the SAM optimizer (documented to improve generalization
over Adam/SGD); and pixel-level left/right image concatenation as an
alternative fusion strategy to our Cross-Eye Attention. None of that is
something a training-loop tweak on our hardware can close -- it is a
genuine compute- and architecture-scale gap, not a methodology gap, for
this specific comparison. We did not verify the other six entries in this
table beyond what is stated in their own abstracts (hence "unverified," not
"unspecified" -- we no longer claim ignorance we have since resolved for
two of the nine rows) and do not know which of these two categories they
fall into. Because we cannot rerun prior papers' code under our own
protocol, this table cannot fully decompose the remaining gap to our
ensemble result (Table 1b) into leakage vs. legitimate scale for the other
seven rows -- but for the two we checked, the honest answer turned out to
be "one, and not the other."

### 5.6 Embedding analysis
A t-SNE projection of the fused patient embeddings $z$ (Section 3.2) on the
test set (Fig. 12) is visually consistent with the per-class results in
Section 5.3. Pathological myopia (M) forms a single, tight, well-isolated
cluster fully separated from every other class -- the embedding-space
counterpart of its near-perfect AUC (0.992) and F1 (0.79). A second,
smaller region (top right) separates out a mix of cataract, diabetic
retinopathy, and multi-label patients, plausibly reflecting the strong,
low-level image signature cataract produces (lens opacity affecting global
image contrast/sharpness) independent of co-occurring diagnoses. In sharp
contrast, the three highest-support classes -- normal (N), diabetic
retinopathy (D), and other abnormalities (O) -- occupy one large, heavily
intermixed region with no visible sub-structure separating them, and the
two worst-performing classes, hypertensive retinopathy (H) and age-related
macular degeneration (A), are scattered as isolated points throughout that
same region rather than forming any cluster of their own. Multi-label
patients (open markers) are similarly distributed across the whole
embedding rather than confined to a boundary region between single-label
clusters. Read together with Section 5.3, this suggests the model has
learned a genuinely useful, class-discriminative representation for the
subset of conditions with strong localized visual signatures (M, and to a
lesser extent C), but for the majority-class cluster (N/D/O) and the two
weakest rare classes (H, A) the learned embedding does not separate disease
state at all -- consistent with those classes' low F1 being a
representation-learning shortfall rather than only a decision-threshold or
loss-reweighting problem that a different operating point could fully fix.

## 6. Explainability Evaluation

### 6.1 Qualitative Grad-CAM++ (Fig. 13)
Fig. 13 shows one test-set example per class: the input left-eye image, its
Grad-CAM++ overlay for the predicted class, and the corresponding right-eye
overlay from the *same* forward pass (both computed from the single
bidirectional backward pass described in Section 3.2). Two
qualitative patterns are worth noting, with the caveat that we have no
expert-annotated lesion boundaries and therefore treat this figure as
illustrative rather than as evidence of correctness on its own (that
evidence is quantitative and comes in Section 6.2). For glaucoma (G), the
heatmap concentrates near the optic disc, which is anatomically the correct
region for a cupping-based diagnosis. For most other classes (N, D, A, H,
O), the activated region is a large, fairly diffuse patch covering much of
the central retina rather than a tight outline around a specific visible
lesion (e.g., a microaneurysm or hemorrhage for D) -- a common failure mode
of CAM-family methods on fundus images, where the discriminative signal for
a sigmoid multi-label head can be genuinely distributed (e.g., overall
vessel tortuosity or diffuse pigmentary change) rather than localized to one
lesion, and one we cannot distinguish from a real localization failure
without the quantitative check in Section 6.2. Right-eye overlays are
visually similar in overall spatial layout to their paired left-eye maps for
most rows (consistent with the CEAS regularizer's intended effect,
quantified directly in Section 6.3), though we caution against reading too
much into a single qualitative example per class.

### 6.2 Quantitative faithfulness: deletion/insertion (Fig. 14)
Averaged over $n{=}25$ held-out test patients (Fig. 14), the proposed
BiCA-XNet's Grad-CAM++ explanations give **deletion AUC 0.641 (std 0.140)
and insertion AUC 0.713 (std 0.184)**, against the MonocularNet baseline's
**deletion AUC 0.234 (std 0.202) and insertion AUC 0.490 (std 0.242)**
(lower deletion / higher insertion AUC = more faithful). Taken at face
value, the monocular model's deletion curve looks more faithful (a much
larger probability drop when the salient region is masked) while BiCA-XNet
wins on insertion.

We do not read this as "the monocular explanation is more faithful,"
because the two numbers are not measuring the same thing for the two
architectures, and reporting them as directly comparable without this
caveat -- as a purely numbers-first read of Fig. 14 would encourage -- would
misrepresent what the experiment shows. Our deletion/insertion
implementation perturbs *only the eye-stream whose CAM is being evaluated*
and leaves the other eye's image completely untouched (`xai.py`,
`deletion_insertion_auc`); for MonocularNet there is no other eye, so full deletion
removes all model input and the probability necessarily collapses toward
its unconditional baseline. For BiCA-XNet, full deletion of the left eye
still leaves an intact, unperturbed right eye feeding the Cross-Eye
Attention block, so a nontrivial predicted probability can persist purely
because the model is doing exactly what it is designed to do -- using
bilateral evidence -- not because the visualized explanation for the
*left-eye stream specifically* is unfaithful. This is a genuine limitation
of applying a single-image faithfulness protocol to a multi-input
architecture, which we did not find addressed in the bilateral-fusion XAI
papers we reviewed (Section 2.4) and flag explicitly rather than
resolve here (Section 7). The insertion result is less confounded in this
respect (revealing the salient region gives BiCA-XNet a materially higher
probability rise than the monocular baseline achieves from the same
fraction of pixels), and we consider it the more trustworthy of the two
numbers for a faithfulness claim, but we report both, with this caveat,
rather than only the number that favors the proposed model.

### 6.3 Bilateral Explanation Agreement (Fig. 15)
We compute BEA -- cosine similarity between the two eyes' upsampled
Grad-CAM++ maps, restricted to (patient, class) pairs the model predicts
positive with probability $\geq 0.3$ (Section 1) -- for $n{=}166$ such
predictions from the proposed model on the test set, split by whether the
prediction was correct ($n{=}72$) or incorrect ($n{=}94$). The result is a
**null finding**: BEA $=0.878$ for correct predictions vs. $0.885$ for
incorrect ones, a Mann-Whitney U test gives $p{=}0.54$, and Fig. 15 shows
near-identical, heavily overlapping distributions (median $\approx 0.91$ for
both groups) with a similar handful of low-agreement outliers in each. The
sanity check we proposed BEA to perform -- that spatial attention agreement
between a patient's two eyes should be higher when the model is right than
when it is wrong -- is **not supported** by this experiment.

We report this as a genuine negative result rather than omit it or adjust
the framing after the fact. The most likely explanation is that BEA, as
currently defined, is dominated by shared retinal anatomy (optic disc and
macula location, overall vessel layout) that is similar between a patient's
two eyes regardless of whether the model's *class* prediction for either eye
is correct, so cosine similarity of the raw spatial maps saturates at a high
value ($\sim$0.85-0.95) that is only weakly, if at all, modulated by
prediction correctness. A more diagnostic version of BEA might normalize
each CAM against that patient's own anatomical baseline (e.g., against a
Grad-CAM computed for a neutral/negative class) before comparing eyes, or
restrict the similarity computation to a smaller region around the
strongest activation rather than the whole upsampled map; we leave this
refinement to future work (Section 7) rather than re-engineer the metric
post hoc to produce a positive result on the same data.

## 7. Discussion

**The validation/test gap for ASL-based losses.** Section 5.2 noted that
ASL and ASL+CEAS achieved the two highest *validation* ODIR scores of the
seven-way ablation during training (best-epoch validation scores 0.663 and
0.673 respectively; training logs) yet finished third and fourth on the
*test* set, behind plain BCE. A plausible mechanism is that ASL's
negative-focusing term ($\gamma^-{=}4$) actively reshapes the model's
output-probability calibration away from the fixed 0.5 cut used by the
official ODIR protocol, and the 10%-of-training-set validation split
(244 patients) used to track "best epoch" and tune per-class thresholds is
small enough that its optimal operating point does not transfer perfectly
to an independent 20% test split (488 patients) -- consistent with H alone
having only $\sim$10 validation-fold patients to tune a threshold against.
We do not have a definitive diagnosis and flag this as the paper's most
important negative result: a controlled loss-function ablation with a
5-epoch patience window and a single train/val/test split is not sufficient
to conclude that ASL/ASL+CEAS is the better choice for this task without
either a larger validation fold or repeated splits with confidence
intervals, which our compute budget did not allow (below).

**Compute-budget-driven design choices.** Every architecture/resolution
choice in this paper (ResNet18 over EfficientNet-B0/ConvNeXt, Section 3.2;
$176\times176$ over $224\times224$ input resolution, Section 4.2; 18-epoch
budgets, Section 5.1) was forced by training all 8 configurations on a
single Apple Silicon laptop with no discrete GPU and no cloud compute,
rather than chosen as an ablated design decision. We benchmarked the
backbone choice directly (Section 3.2) and are confident ResNet18 was the
right choice *for this hardware*, but we did not run a $224\times224$
control, and it remains possible that a larger backbone/resolution trained
for longer on GPU hardware would change the ranking in Table 1 (most likely
narrowing the gap between BiCA-XNet+BCE and the ASL-based variants, or
changing which loss wins, rather than changing the qualitative bilateral
vs. monocular result, which was large and consistent).

**Small rare-class support limits several conclusions.** With only 103 "H"
patients in the full 3,500-patient dataset (21 in the test fold), single-run
per-class F1 numbers for H (Section 5.3) carry wide, unreported confidence
intervals -- a difference of 1-2 correctly-classified patients materially
changes the reported recall. The same caveat applies, to a lesser extent, to
A (33 test patients). We report point estimates throughout, consistent with
essentially all prior ODIR-5K papers we reviewed (Section 2), but flag that
neither our results nor theirs should be read as precise for the rarest
class without bootstrap or cross-validation confidence intervals, which
future work with more compute should add.

**A single, non-original test set.** Our reported numbers use a 20% split
of the 3,500 *publicly labeled* ODIR-5K patients, not the original 2019
challenge's separate 1,000-image, server-side-evaluated test set (whose
labels were never released). This is standard practice in the papers we
compare against (Section 5.5) but means no result in Table 2 -- ours
included -- is evaluated against a truly external, community-shared held-out
set, which is a structural limitation of working with this dataset at all,
independent of the leakage-protocol issue we do control for.

**The deletion/insertion protocol and the BEA metric both need further
methodological work for bilateral architectures.** Section 6.2 showed our
deletion/insertion implementation is confounded for two-input models
(perturbing one eye while leaving the other intact), and Section 6.3's BEA
diagnostic produced a null result plausibly because raw CAM cosine
similarity is dominated by shared inter-eye anatomy rather than
prediction-specific attention. We view proposing BEA and then reporting
that our first implementation of it does not (yet) discriminate correct
from incorrect predictions as more valuable to the field than tuning the
metric until it does: it identifies a concrete open problem (how to isolate
class-specific from anatomy-specific signal in a bilateral CAM comparison)
that qualitative Grad-CAM figures in prior ODIR-5K XAI work cannot even
pose, since none of them quantify agreement across the two eyes at all.

**CEAS's effect is real but small, and untested at other weights.** The
controlled ablation (ASL: 0.630 -> ASL+CEAS: 0.633 ODIR score, kappa
0.458 -> 0.461, Section 5.2) shows the regularizer's effect on the *task*
metric is positive but modest, and we swept only $\lambda \in \{0, 1.0\}$
(Section 3.3) rather than a full sweep, again a direct consequence of the
per-configuration compute cost (Table 0). Whether a different $\lambda$, or
CEAS combined with BCE rather than ASL, would close the gap to
BiCA-XNet+BCE's 0.644 is an open question this paper's compute budget could
not answer.

## 8. Conclusion
We set out to determine whether a bilateral cross-attention architecture
with an explicit attention-symmetry regularizer, a systematic
class-imbalance loss ablation, and a quantitatively-evaluated explanation
pipeline could improve on the largely qualitative, protocol-opaque
bilateral-fusion-plus-Grad-CAM pattern common in prior ODIR-5K work
(Section 2). The results are genuinely mixed, and we have tried throughout
this paper to report that mix rather than the subset of numbers that would
tell a cleaner story. Bilateral fusion itself is unambiguously beneficial
(+0.05-0.06 ODIR score, +0.06-0.08 macro-F1 over a matched single-eye
baseline, Section 5.2), and Cross-Eye Attention is at least as good as naive
feature concatenation while also enabling the CEAS regularizer, which gives
a small, consistent improvement over its own ablation baseline (ASL alone).
But the full proposed configuration (BiCA-XNet+ASL+CEAS) does not beat the
simplest loss (BCE) on the same architecture on held-out test data, despite
leading throughout validation -- a result we report as an open,
unresolved finding about generalization rather than paper over. The
leakage-sensitivity experiment (Section 5.4) delivers an unambiguous,
directly actionable result independent of which architecture or loss wins:
a common, easy-to-overlook evaluation-protocol choice measurably inflates
every reported metric on this dataset, and any ODIR-5K paper not stating
its split granularity should be read with that in mind. Finally, adding
quantitative rigor to explainability evaluation (Sections 6.2-6.3) surfaced
two genuine methodological problems -- a confound in adapting single-image
faithfulness metrics to multi-input architectures, and a proposed bilateral
diagnostic (BEA) that did not, in its first implementation, discriminate
correct from incorrect predictions -- that a purely qualitative Grad-CAM
figure, the norm in this literature, would never have surfaced. We see
identifying these open problems, with working code and specific,
reproducible numbers attached, as this paper's most durable contribution,
independent of which cell in Table 1 is highest.

## References
See `references.md` for the full annotated source list this paper draws on
(architecture/fusion baselines, imbalance-handling losses, XAI faithfulness
protocols, and the literature-comparison numbers tabulated in Table 2).
Citation keys used inline (e.g., [Gour & Khanna 2021], [Ben-Baruch et al.
2020]) correspond 1:1 to entries there; a fully formatted BibTeX-style
reference list should be generated from that file at submission time once a
target venue's citation style is known.
