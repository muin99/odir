# Key related work (for the paper's Related Work section and comparison table)

Collected via literature search (Aug 2026). Numbers below are AS REPORTED in the
respective papers, under each paper's own (often unspecified or non-patient-level)
train/test protocol -- NOT independently reproduced here. We flag this explicitly
in the paper (see Fig. 11 / the leakage-sensitivity study) because it materially
affects comparability.

1. Gour, N. & Khanna, P. "Multi-class multi-label ophthalmological disease
   detection using transfer learning based convolutional neural network."
   Biomedical Signal Processing and Control, 2021. -- Two-input VGG-16 (one per
   eye), features concatenated. Reported: AUC 84.93, F1 85.57.

2. Ou, X. et al. -- Two-input CNN + multi-scale dilated-conv attention module for
   bilateral fundus fusion.

3. BFENet -- "A two-stream interaction CNN method for multi-label ophthalmic
   diseases classification with bilateral fundus images." Computer Methods and
   Programs in Biomedicine, 2022. https://doi.org/10.1016/j.cmpb.2022.106887

4. Bhati, A., Gour, N., Khanna, P. & Ojha, A. / DKCNet -- "Discriminative Kernel
   Convolution Network for Multi-Label Ophthalmic Disease Detection on
   Imbalanced Fundus Image Dataset." Computers in Biology and Medicine, 2023
   (arXiv:2207.07918). Reported (InceptionResNet backbone + DKC block +
   oversampling): AUC 96.08, F1 94.28, Kappa 0.81 -- highest self-reported
   numbers found in our search. VERIFIED (full text read, not just abstract,
   2026-08-28): Section IV.G states an 80/20 train/VALIDATION split with no
   held-out test set ever described; Table II reports an 18-way grid search
   (3 backbones x 3 sampling strategies x with/without DKC block) scored
   against that same validation split, with only the best cell reported;
   class-balancing oversampling (Section IV.C, up to 13x synthetic copies per
   minority-class image) is described as a dataset-level step ahead of the
   80/20 split with no stated safeguard against near-duplicate leakage across
   partitions. Their own cross-dataset table (Table IV: AUC 89.4-94.2 on three
   external datasets) sits below their in-dataset 96.08, consistent with
   in-dataset inflation. We do NOT consider this number comparable to a
   genuine held-out evaluation (see paper_draft.md Section 5.2.2, 5.5). We did
   adapt their DKC block itself (a genuine architectural idea, independent of
   the protocol issues) into BiCA-XNet as an ablation -- see Section 5.2.2/5.2.3.

5. Fundus-DeepNet -- "Multi-label deep learning classification system for
   enhanced detection of multiple ocular diseases through data fusion of fundus
   images." Information Fusion, 2024.
   https://doi.org/10.1016/j.inffus.2023.102059

6. DMS-Net -- "Dual-Modal Multi-Scale Siamese Network for Binocular Fundus Image
   Classification." arXiv:2504.18046 (2025). Reported: accuracy 82.9, recall
   84.5, kappa 83.2 (different metric protocol than the ODIR official score).

7. Sivaz, O. & Aykut, M. "Combining EfficientNet with ML-Decoder classification
   head for multi-label retinal disease classification." Neural Computing and
   Applications, 2024 (doi:10.1007/s00521-024-09820-w). EfficientNet-B5
   backbone + ML-Decoder attention-based classification head + SAM optimizer +
   pixel-level L/R image concatenation, trained on 4x NVIDIA V100 GPUs.
   Reported (3-fold CV): kappa 68.96, F1 92.48, AUC 94.80. VERIFIED (full text
   read, 2026-08-28): unlike DKCNet, this paper uses the OFFICIAL OIA-ODIR
   split (3,500 train / 500 off-site test / 1,000 on-site test, patient-
   disjoint by construction -- Table 1 gives per-class counts for all three
   partitions) and reports results on BOTH the 3-fold-CV-on-training-pool
   scenario AND the genuinely held-out off-site/on-site test sets (their
   Table 4): kappa 67.17/62.52, F1 92.07/91.12, AUC 95.02/93.84 -- barely
   below the CV numbers. This is a legitimate, non-leakage-driven result; the
   gap to our own numbers reflects real differences in compute (4 GPUs vs.
   our single Apple Silicon laptop), backbone scale (EfficientNet-B5, 28.36M
   params, vs. our ResNet18, 11.2M), classification head sophistication
   (ML-Decoder vs. our 2-layer MLP), and the SAM optimizer -- not a protocol
   artifact (see paper_draft.md Section 2.1, 5.5).

8. "A multi-class fundus disease classification system based on an adaptive
   scale discriminator and hybrid loss." Computerized Medical Imaging and
   Graphics, 2024. https://doi.org/10.1016/j.compmedimag.2024.102299

9. "Explainable Deep Learning for Cataract Detection in Retinal Images: A
   Dual-Eye and Knowledge Distillation Approach." arXiv:2509.22696 (2025).

10. SMOTE + Grad-CAM frameworks for ODIR-5K imbalance/XAI, AI2E 2025 conference.

## Foundational methods used/adapted in our pipeline
- Lin, T-Y. et al. "Focal Loss for Dense Object Detection." ICCV 2017.
- Cui, Y. et al. "Class-Balanced Loss Based on Effective Number of Samples."
  CVPR 2019.
- Ben-Baruch, E. et al. "Asymmetric Loss For Multi-Label Classification." 2020
  (arXiv:2009.14119).
- Chattopadhay, A. et al. "Grad-CAM++: Generalized Gradient-Based Visual
  Explanations for Deep Convolutional Networks." WACV 2018.
- Petsiuk, V. et al. "RISE: Randomized Input Sampling for Explanation of
  Black-box Models." BMVC 2018. (deletion/insertion protocol)
- Sechidis, K. et al. "On the Stratification of Multi-Label Data." ECML PKDD
  2011. (iterative stratification, via the `iterative-stratification` package)
- Tan, M. & Le, Q. "EfficientNet: Rethinking Model Scaling for Convolutional
  Neural Networks." ICML 2019.

## Our identified gap (novelty framing)
Bilateral fusion (items 1-3, 5-6, 9) and basic Grad-CAM overlays (item 9, 10)
are both individually well-explored on ODIR-5K. What is largely absent across
all items above:
  (a) A **patient-level, leakage-audited** evaluation protocol -- most public
      notebooks and several papers do not state whether the two eyes of one
      patient are constrained to the same fold; our own measurement (Fig. 5)
      shows 44.7% of patients would have their eyes split across folds under
      naive image-level splitting, which plausibly explains some of the very
      high reported scores (e.g. item 4).
  (b) **Quantitative** faithfulness evaluation of the produced explanations
      (deletion/insertion AUC) -- items 9/10 show Grad-CAM qualitatively only.
  (c) A **bilateral-specific, label-free structural regularizer** (our CEAS
      loss) and a **bilateral explanation-agreement metric** (BEA) that uses
      the two-eye structure of the data itself as a training/diagnostic
      signal, rather than only as an input-fusion mechanism.
