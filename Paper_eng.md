# Mask-Guided Contrast Curriculum Learning: Extending Data Augmentation with Difficulty Scheduling for Breast Ultrasound Classification

---

## Abstract

**Background and Objective:** Deep convolutional neural networks have shown promise in automated breast ultrasound (BUS) classification, yet their clinical reliability is hindered by speckle noise, low tissue contrast, and substantial initialization sensitivity on limited datasets. While standard data augmentation introduces stochastic photometric invariance, it ignores anatomical lesion boundaries and training dynamics. In this study, we reconceptualize curriculum learning as a semantically structured, difficulty-scheduled extension of data augmentation to enhance diagnostic accuracy, calibration, and cross-seed stability.

**Methods:** Using binary lesion masks, we quantify sample difficulty via the lesion-to-background mean intensity ratio and introduce two directional contrast modulation operators: *Contrast Exaggeration (`Away`)* to amplify boundary saliency and *Contrast Attenuation (`Toward`)* to synthesize challenging low-contrast views. We organize these operators into a six-phase annealing schedule (`EASY_CL` and `HARD_CL`) that progressively transitions from synthetic difficulty-modulated views to unmodified clinical images over 60 training epochs. We conducted a large-scale empirical evaluation comprising 13,800 independent training runs across four architectures (ResNet-18, ResNet-34, ResNet-50, and DenseNet-121) and 92 stratified 5-fold cross-validation splits on the BUSI dataset.

**Results:** Both curriculum strategies significantly outperformed conventional baseline training in accuracy and F1-score across all four architectures ($p < 0.01$, paired $t$-test), with `HARD_CL` achieving a 100% split-level win rate (92/92 splits) and peak performance on ResNet-34 (AUC: $0.9176$, Accuracy: $86.97\%$) and DenseNet-121 (Accuracy: $86.99\%$, Brier score: $0.1056$). Crucially, our analysis revealed complementary clinical specialization: `EASY_CL` substantially boosted malignant recall ($+2.63$ to $+3.80$ percentage points), whereas `HARD_CL` maximized precision ($+2.12$ to $+2.89$ percentage points), probability calibration, and stability—reducing random initialization failure rates ($\text{Accuracy} < 80\%$) by up to $69.6\%$ and rescuing atypical, high-SNR malignant lesions that mimic benign nodules.

**Conclusions:** Framing curriculum learning as mask-guided, difficulty-scheduled data augmentation provides an effective, architecture-agnostic strategy for improving both diagnostic performance and predictive reliability in breast ultrasound classification.

**Keywords:** Breast ultrasound; Curriculum learning; Data augmentation; Contrast modulation; Deep learning; Probability calibration

---

## 1. Introduction

Breast cancer remains one of the leading causes of cancer-related mortality among women worldwide, and breast ultrasound (BUS) serves as an indispensable, radiation-free imaging modality for early screening and lesion characterization [1, 2]. However, automated classification of BUS images into benign and malignant lesions using deep convolutional neural networks (CNNs) remains challenging due to intrinsic ultrasound artifacts—such as speckle noise, acoustic shadowing, and low signal-to-noise ratio (SNR)—as well as substantial morphological overlap between atypical malignant tumors and benign fibroadenomas [3].

To improve generalization on limited medical datasets, standard training pipelines rely heavily on **data augmentation** [5]. Conventional photometric augmentations (e.g., random brightness or contrast jittering) apply uniform, stochastic perturbations across the entire image throughout training [6]. While beneficial for general invariance, such unstructured perturbations suffer from two critical limitations in ultrasound diagnostics: (i) global intensity shifts ignore the anatomical boundary between the lesion and surrounding parenchyma, potentially washing out subtle diagnostic contrast; and (ii) applying transformations with stationary randomness across all epochs treats easy and ambiguous samples identically, leaving models vulnerable to initialization sensitivity and shortcut learning on coarse intensity cues.

In this study, we bridge **curriculum learning (CL)** and **data augmentation** by reconceptualizing curriculum learning as a **difficulty-scheduled, semantically structured extension of data augmentation**. Instead of passively reordering existing samples or applying random photometric noise, we leverage lesion segmentation masks to explicitly modulate lesion-to-background contrast ratios along a controlled difficulty continuum. Specifically, we introduce two directional operators—*Contrast Exaggeration (`Away`)* and *Contrast Attenuation (`Toward`)*—and organize them into a six-phase annealing schedule that transitions smoothly from synthetic boundary-exaggerated (`EASY_CL`) or contrast-suppressed (`HARD_CL`) views to unmodified clinical images.

Through an extensive empirical evaluation comprising **13,800 independent training runs** across four widely used CNN architectures (**ResNet-18, ResNet-34, ResNet-50, and DenseNet-121**) and 92 stratified cross-validation splits on the BUSI dataset, we demonstrate that structured contrast scheduling consistently outperforms conventional training ($p < 0.01$ across all architectures). Furthermore, our analysis uncovers a clinically meaningful functional divergence between curriculum directions: `EASY_CL` substantially boosts malignant sensitivity (recall), whereas `HARD_CL` maximizes precision, probability calibration (lowest Brier score), and cross-seed stability—specifically rescuing atypical, high-SNR malignant lesions that resemble benign nodules.

The main contributions of this work are summarized as follows:
1. **Mask-Guided Contrast Curriculum Framework:** We formulate curriculum learning as a structured photometric augmentation scheme that dynamically modulates lesion-to-background echogenicity ratios (`Away` and `Toward`) across six progressive training phases.
2. **Large-Scale Multi-Architecture Statistical Validation:** Across 13,800 runs spanning ResNet-18, ResNet-34, ResNet-50, and DenseNet-121, we establish statistically significant gains ($p < 0.01$, 100% split-level win rate for `HARD_CL`) and show that curriculum scheduling reduces random initialization variance by up to $69.6\%$ in tail failure cases.
3. **Diagnostic and Calibration Insights:** We reveal complementary clinical roles between `EASY_CL` (high recall) and `HARD_CL` (high precision and superior Brier calibration) and pinpoint why `HARD_CL` prevents overconfidence-induced log-loss inflation.

---

## 2. Related Work

### 2.1 Deep Learning for Breast Ultrasound Classification
Convolutional neural networks (CNNs), including residual networks (ResNet) and densely connected networks (DenseNet), have been widely adopted for differentiating benign and malignant breast lesions in B-mode ultrasound [1, 2]. Despite strong representational capacity, CNN classifiers trained on modest clinical cohorts frequently exhibit high variance across random initializations and struggle with atypical malignancies—such as well-circumscribed, high-SNR carcinomas—that share echogenic characteristics with benign fibroadenomas [3]. Furthermore, standard training objectives often lead to poorly calibrated probability estimates, limiting clinical trustworthiness [4].

### 2.2 Data Augmentation in Medical Imaging
Data augmentation is the primary mechanism for mitigating overfitting in medical image analysis [5]. Conventional approaches rely on geometric transformations (e.g., random flipping, rotation, scaling) and global photometric jittering (brightness and contrast perturbations) applied with stationary randomness across all training epochs [6]. More advanced task-specific methods, such as Mixup and CutMix, synthesize intermediate training examples [7, 8]. However, uniform photometric perturbations treat foreground lesions and background parenchyma identically, often obscuring subtle diagnostic contrast gradients, and fail to adapt transformation severity to the model's evolving learning state.

### 2.3 Curriculum Learning and Anti-Curriculum Strategies
Introduced by Bengio et al. [9], curriculum learning (CL) mimics human learning by presenting training samples in a meaningful order, typically progressing from easy to hard examples. In medical imaging, prior CL studies have primarily focused on *sample reordering* or *loss reweighting* based on manual difficulty annotations, inter-observer disagreement, or model uncertainty [10, 11]. Conversely, *anti-curriculum* (`HARD_CL`) strategies—which prioritize difficult samples early in training—have demonstrated advantages in suppressing shortcut learning on superficial cues [12]. Unlike existing CL approaches that merely reorder static datasets, our framework synthesizes continuous difficulty levels directly in the image domain via mask-guided contrast modulation, unifying data augmentation and curriculum scheduling into a single cohesive paradigm.

---

## 3. Methodology

### 3.1 Problem Formulation and Mask-Guided Contrast Definition
Let $\mathcal{D} = \{(I_i, M_i, y_i)\}_{i=1}^{N}$ denote a breast ultrasound dataset consisting of $N$ grayscale images $I_i \in [0, 255]^{H \times W}$, their corresponding binary lesion segmentation masks $M_i \in \{0, 1\}^{H \times W}$, and diagnostic labels $y_i \in \{0, 1\}$ (0: benign, 1: malignant). Unlike natural images, ultrasound B-mode images suffer from speckle noise, acoustic shadowing, and low tissue contrast, making the intensity discrepancy between the lesion interior and surrounding parenchyma a primary visual cue for malignancy assessment.

To quantify sample difficulty objectively, we partition each image $I$ into the foreground lesion region $\Omega_{\text{in}} = \{p \mid M(p) = 1\}$ and the background parenchyma region $\Omega_{\text{out}} = \{p \mid M(p) = 0\}$. The mean pixel intensities of the two regions are computed as:

$$\mu_{\text{in}} = \frac{1}{|\Omega_{\text{in}}|} \sum_{p \in \Omega_{\text{in}}} I(p), \qquad \mu_{\text{out}} = \frac{1}{|\Omega_{\text{out}}|} \sum_{p \in \Omega_{\text{out}}} I(p)$$

We define the mask-guided lesion-to-background contrast ratio $C(I, M)$ as:

$$C(I, M) = \frac{\mu_{\text{in}}}{\mu_{\text{out}} + \epsilon}$$

where $\epsilon = 10^{-6}$ is a small constant for numerical stability. When $C(I, M)$ deviates substantially from unity ($C \gg 1$ or $C \ll 1$), the lesion boundary is clearly delineated, representing an *easy* sample. Conversely, when $C(I, M) \approx 1$, the lesion blends into the surrounding tissue, forming a *hard* diagnostic case.

### 3.2 Directional Contrast Modulation as Structured Data Augmentation
Conventional data augmentation applies stochastic photometric transformations uniformly across the entire image, ignoring semantic lesion boundaries and training dynamics. In contrast, we formulate curriculum learning as a **difficulty-scheduled, mask-guided data augmentation** framework that dynamically synthesizes training samples along a continuous difficulty spectrum via two complementary operators:

**1) Contrast Exaggeration (`Away` Operator for Easy Sample Synthesis):**
To generate easier training views with heightened boundary saliency, the `away` operator amplifies the existing intensity polarity between the lesion and background using scaling factors $\alpha > 1$ and $\beta < 1$:

$$I_{\text{away}}(p; \alpha, \beta) = \begin{cases} 
\text{clip}\big(I(p) \cdot \alpha,\; 0,\; 255\big), & \text{if } (p \in \Omega_{\text{in}} \land \mu_{\text{in}} > \mu_{\text{out}}) \lor (p \in \Omega_{\text{out}} \land \mu_{\text{in}} \le \mu_{\text{out}}) \\
\text{clip}\big(I(p) \cdot \beta,\; 0,\; 255\big), & \text{otherwise}
\end{cases}$$

By selectively brightening the brighter region and darkening the darker region, this operator pushes $C(I_{\text{away}}, M)$ further away from 1 without inverting natural tissue echogenicity.

**2) Contrast Attenuation (`Toward` Operator for Hard Sample Synthesis):**
To synthesize challenging low-contrast views that mimic atypical, isoechoic lesions, the `toward` operator shifts both foreground and background pixel intensities toward a shared target intensity $\mu_{\text{target}} = \frac{1}{2}(\mu_{\text{in}} + \mu_{\text{out}})$ controlled by an attenuation factor $\gamma \in (0, 1)$:

$$I_{\text{toward}}(p; \gamma) = \begin{cases} 
\text{clip}\big(I(p) + \gamma (\mu_{\text{target}} - \mu_{\text{in}}),\; 0,\; 255\big), & \text{if } p \in \Omega_{\text{in}} \\
\text{clip}\big(I(p) + \gamma (\mu_{\text{target}} - \mu_{\text{out}}),\; 0,\; 255\big), & \text{if } p \in \Omega_{\text{out}}
\end{cases}$$

As $\gamma \to 1$, the mean intensities of the lesion and background converge toward $\mu_{\text{target}}$, driving $C(I_{\text{toward}}, M) \to 1$ and forcing the network to rely on subtle internal texture and morphological cues rather than coarse intensity differences.

### 3.3 Six-Phase Curriculum Scheduling Strategies
Given a total training budget of $T = 60$ epochs, we divide training into $K = 6$ sequential phases of equal duration ($\Delta T = \lfloor T / 6 \rfloor = 10$ epochs per phase). At epoch $t \in \{0, 1, \dots, T-1\}$, the active curriculum phase index is determined by $k = \min(\lfloor t / \Delta T \rfloor, K - 1)$. Rather than relying on static augmentation, both curriculum schedules progressively anneal the transformation strength so that the final phase ($k = 5$, epochs 50–59) trains exclusively on unmodified original images:

* **Easy-to-Original Curriculum (`EASY_CL`):** Starts with maximally exaggerated lesion contrast ($k=0$) to establish clear decision boundaries early in training, and gradually relaxes the contrast amplification down to the original image distribution:
  $$\mathcal{S}_{\text{easy}} = \Big\{ (\alpha_k, \beta_k) \Big\}_{k=0}^{5} = \Big\{ (1.25, 0.75),\; (1.20, 0.80),\; (1.15, 0.85),\; (1.10, 0.90),\; (1.05, 0.95),\; \text{Original} \Big\}$$

* **Hard-to-Original Curriculum (`HARD_CL`, Anti-Curriculum):** Starts with heavily attenuated lesion contrast ($\gamma_0 = 0.9$) to suppress shortcut learning from obvious intensity cues and enforce robust feature extraction under severe low-contrast conditions, gradually restoring natural contrast toward the original images:
  $$\mathcal{S}_{\text{hard}} = \Big\{ \gamma_k \Big\}_{k=0}^{5} = \Big\{ 0.9,\; 0.7,\; 0.5,\; 0.3,\; 0.1,\; \text{Original} \Big\}$$

---

## 4. Experiments and Results

### 4.1 Dataset and Experimental Protocol
We evaluated our framework on the publicly available Breast Ultrasound Images (BUSI) dataset [13], restricting our analysis to the 647 diagnostic tumor cases comprising 437 benign ($67.54\%$) and 210 malignant ($32.46\%$) images with corresponding expert-annotated lesion masks (excluding normal non-lesion scans).

To eliminate evaluation bias from single data splits or lucky weight initializations, we designed a rigorous multi-seed evaluation protocol across four representative CNN backbones: **ResNet-18**, **ResNet-34**, **ResNet-50** [14], and **DenseNet-121** [15]. For each outer split seed (`skf_seed`), the dataset was partitioned via 5-fold stratified cross-validation (`StratifiedKFold`). Within each fold, the held-out $20\%$ partition ($n = 129\text{--}130$) was equally divided without overlap into a validation set ($n = 64\text{--}65$) for checkpoint selection and an independent test set ($n = 65$; 44 benign, 21 malignant) for final evaluation. Across all experiments, we evaluated 30 `skf_seed` splits for ResNet-34, 22 for DenseNet-121, and 20 each for ResNet-18 and ResNet-50 (92 outer splits in total). Every fold was trained under three regimes—`Baseline` (unmodified images), `EASY_CL`, and `HARD_CL`—using 10 strictly paired random training seeds (`run_seed`), yielding **13,800 independent training runs** ($92 \times 5 \times 3 \times 10$). All models were trained for a maximum budget of $T = 60$ epochs, and the checkpoint maximizing validation AUC (`argmax(val_auc)`) was selected for test evaluation.

### 4.2 Overall Diagnostic Performance and Statistical Significance
Table 1 summarizes the diagnostic performance aggregated across all 92 outer splits, while Table 2 presents the split-level paired statistical significance tests across all outer splits.

**Table 1. Overall classification performance across all stratified splits (`mean ± std_skf`).**

| Backbone (`n_skf` / Runs) | Training Regime | AUC | Accuracy (%) | F1-Score | Precision (%) | Recall (%) | Brier Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-34** (30 / 4,500) | `Baseline` | $0.9052 \pm 0.0112$ | $85.05 \pm 1.06$ | $0.7412 \pm 0.0227$ | $83.56$ | $69.04$ | $0.1194$ |
| | `EASY_CL` | $0.9121 \pm 0.0119$ | $86.46 \pm 0.99$ | $0.7739 \pm 0.0186$ | $84.11$ | **$72.84$** | $0.1125$ |
| | `HARD_CL` | **$0.9164 \pm 0.0117$** | **$86.84 \pm 1.00$** | **$0.7751 \pm 0.0193$** | **$86.42$** | $71.49$ | **$0.1078$** |
| **DenseNet-121** (22 / 3,300) | `Baseline` | $0.9075 \pm 0.0125$ | $85.61 \pm 1.00$ | $0.7555 \pm 0.0203$ | $83.69$ | $70.50$ | $0.1115$ |
| | `EASY_CL` | $0.9149 \pm 0.0125$ | $86.83 \pm 1.07$ | **$0.7798 \pm 0.0207$** | $84.89$ | **$73.13$** | $0.1099$ |
| | `HARD_CL` | **$0.9162 \pm 0.0119$** | **$86.98 \pm 1.01$** | $0.7777 \pm 0.0188$ | **$86.58$** | $71.68$ | **$0.1056$** |
| **ResNet-18** (20 / 3,000) | `Baseline` | $0.9118 \pm 0.0122$ | $85.15 \pm 1.49$ | $0.7427 \pm 0.0283$ | $84.16$ | $68.61$ | $0.1158$ |
| | `EASY_CL` | **$0.9169 \pm 0.0111$** | **$86.48 \pm 0.98$** | **$0.7702 \pm 0.0178$** | $85.33$ | **$71.35$** | $0.1111$ |
| | `HARD_CL` | $0.9165 \pm 0.0126$ | $86.46 \pm 1.19$ | $0.7664 \pm 0.0219$ | **$86.28$** | $70.23$ | **$0.1100$** |
| **ResNet-50** (20 / 3,000) | `Baseline` | $0.8987 \pm 0.0129$ | $84.54 \pm 1.24$ | $0.7440 \pm 0.0237$ | $79.85$ | $71.71$ | $0.1187$ |
| | `EASY_CL` | $0.9008 \pm 0.0114$ | $85.12 \pm 1.24$ | $0.7654 \pm 0.0187$ | $78.73$ | $75.47$ | $0.1226$ |
| | `HARD_CL` | **$0.9080 \pm 0.0115$** | **$85.83 \pm 1.17$** | **$0.7755 \pm 0.0184$** | **$80.00$** | **$76.31$** | **$0.1136$** |

**Table 2. Paired statistical significance (`skf_seed`-level paired $t$-test $p_t$, effect size Cohen's $d$, and split win/tie/loss counts for Accuracy).**

| Backbone (`n_skf`) | Comparison | $\Delta\text{AUC}$ ($p_t$ / Cohen's $d$) | $\Delta\text{Accuracy}$ ($p_t$ / Cohen's $d$) | $\Delta\text{F1}$ ($p_t$ / Cohen's $d$) | Win / Tie / Loss |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **ResNet-34** (30) | `EASY - Base` | $+0.0069$ ($1.9\times 10^{-7}$ / $+1.24$) | $+1.41\%$ ($7.2\times 10^{-11}$ / $+1.82$) | $+0.0327$ ($1.0\times 10^{-10}$ / $+1.79$) | $29 / 1 / 0$ |
| | `HARD - Base` | **$+0.0112$** ($8.6\times 10^{-12}$ / **$+1.99$**) | **$+1.79\%$** ($4.2\times 10^{-15}$ / **$+2.71$**) | **$+0.0339$** ($1.6\times 10^{-12}$ / **$+2.14$**) | **$30 / 0 / 0$** |
| **DenseNet-121** (22) | `EASY - Base` | $+0.0074$ ($2.3\times 10^{-5}$ / $+1.15$) | $+1.22\%$ ($3.6\times 10^{-8}$ / $+1.79$) | **$+0.0243$** ($1.7\times 10^{-7}$ / $+1.63$) | **$22 / 0 / 0$** |
| | `HARD - Base` | **$+0.0087$** ($1.3\times 10^{-7}$ / **$+1.66$**) | **$+1.37\%$** ($2.8\times 10^{-8}$ / **$+1.82$**) | $+0.0222$ ($3.5\times 10^{-7}$ / $+1.55$) | **$22 / 0 / 0$** |
| **ResNet-18** (20) | `EASY - Base` | **$+0.0051$** ($7.9\times 10^{-4}$ / $+0.89$) | **$+1.32\%$** ($9.7\times 10^{-7}$ / $+1.58$) | **$+0.0275$** ($9.9\times 10^{-7}$ / $+1.58$) | **$20 / 0 / 0$** |
| | `HARD - Base` | $+0.0047$ ($1.0\times 10^{-5}$ / **$+1.33$**) | $+1.31\%$ ($7.1\times 10^{-7}$ / $+1.62$) | $+0.0238$ ($9.2\times 10^{-6}$ / $+1.34$) | **$20 / 0 / 0$** |
| **ResNet-50** (20) | `EASY - Base` | $+0.0020$ ($0.225$ / $+0.28$) | $+0.58\%$ ($5.7\times 10^{-3}$ / $+0.70$) | $+0.0214$ ($2.9\times 10^{-5}$ / $+1.22$) | $15 / 0 / 5$ |
| | `HARD - Base` | **$+0.0092$** ($5.9\times 10^{-7}$ / **$+1.64$**) | **$+1.29\%$** ($7.0\times 10^{-8}$ / **$+1.90$**) | **$+0.0315$** ($2.3\times 10^{-8}$ / **$+2.04$**) | **$20 / 0 / 0$** |

As shown in Tables 1 and 2, contrast curriculum scheduling yields substantial, statistically significant gains in accuracy and F1-score across all four backbones ($p < 0.01$ in all cases, and $p < 10^{-6}$ for `HARD_CL`). Notably, **`HARD_CL` achieved an unbroken 92/92 win rate ($100\%$) across every outer split**, with large effect sizes ($\text{Cohen's } d \in [1.62, 2.71]$). In a strictly controlled comparison across the 20 common `skf_seed` splits (`1..39`, odd) shared identically by all four models—where cross-model AUC correlations were strongly coupled ($r = 0.801\text{--}0.926$)—**ResNet-34 + `HARD_CL`** attained the highest overall AUC ($0.9176$, vs. $0.9070$ baseline), whereas **DenseNet-121 + `HARD_CL`** achieved the highest accuracy ($86.99\%$) and lowest Brier score ($0.1056$). While lightweight ResNet-18 exhibited the strongest baseline AUC ($0.9118$), deeper ResNet-50 suffered from severe baseline overfitting ($0.8987$ AUC) and benefited markedly more from `HARD_CL` ($+0.0092$ AUC, $p = 5.9 \times 10^{-7}$) than from `EASY_CL` ($+0.0020$, $p = 0.225$).

### 4.3 Clinical Trade-Off Analysis: Sensitivity vs. Precision Specialization
Beyond aggregate gains, our experiments uncovered a distinct, clinically actionable specialization between curriculum directions across ResNet-34, DenseNet-121, and ResNet-18:
* **`EASY_CL` (Sensitivity-Oriented):** Exaggerating lesion-background contrast early in training substantially increased malignant recall by **$+2.63\%$ to $+3.80\%$** over baseline (e.g., $69.04\% \to 72.84\%$ on ResNet-34), maximizing F1-score on DenseNet-121 ($0.7798$) and ResNet-18 ($0.7702$). This profile aligns with primary screening workflows where minimizing false negatives is paramount.
* **`HARD_CL` (Specificity- and Precision-Oriented):** Suppressing early intensity shortcuts significantly boosted positive predictive value (precision) by **$+2.12\%$ to $+2.89\%$** over baseline (outperforming `EASY_CL` in precision with $p \le 0.04$ across all three backbones), curbing false-positive alerts while delivering superior overall accuracy.

### 4.4 Variance Decomposition and Tail-Risk Mitigation
Decomposing total run-level accuracy variance into outer data-split variance and inner initialization (`run_seed`) variance revealed that under standard `Baseline` training, **$57.4\%$ to $64.0\%$ of total performance variance originated purely from random training seed stochasticity** rather than data partitioning. Curriculum scheduling substantially suppressed this initialization sensitivity, reducing the frequency of severe underperforming runs ($\text{Accuracy} < 80\%$) by **$50.9\%$ to $69.6\%$** under `HARD_CL` (e.g., dropping from $9.9\%$ to $3.0\%$ on ResNet-34, and from $5.3\%$ to $2.0\%$ on DenseNet-121) while increasing the proportion of high-accuracy runs ($\text{Accuracy} \ge 90\%$) by $1.4\times\text{--}1.7\times$.

### 4.5 Subgroup Analysis: Rescuing Atypical High-SNR Malignancies
Stratifying test images by baseline difficulty and intrinsic image quality metrics (`clarity`, `SNR`, `contrast`, `compactness`, `entropy`) revealed where curriculum learning exerts its strongest diagnostic impact:
1. **Concentration in Difficult Cases:** On hard test cases where baseline accuracy fell below $50\%$ (over $70\%$ of which were malignant), `EASY_CL` and `HARD_CL` improved accuracy by **$+4.80\%$ to $+7.89\%$** and **$+2.84\%$ to $+5.10\%$**, respectively. Only on over-parameterized ResNet-50 did `EASY_CL` slightly degrade easy-case benign accuracy ($-1.34\%$), explaining its inferior aggregate gain on that backbone.
2. **Atypical Malignant Nodules:** Within the malignant cohort ($n = 210$), tumors exhibiting high clarity, high SNR, and smooth margins (low compactness)—visually mimicking benign fibroadenomas—suffered from low baseline detection rates ($55\%\text{--}64\%$, compared to $82\%\text{--}86\%$ for low-SNR malignancies). Contrast curriculum learning specifically targeted these atypical cases, boosting detection accuracy by **$+4.1\%\text{--}4.5\%$** (`EASY_CL` on ResNet-34) and **$+5.5\%\text{--}6.9\%$** (`HARD_CL` on ResNet-50).

### 4.6 Training Dynamics and Calibration Analysis
Inspecting per-epoch training trajectories clarified two critical phenomena:
* **Generalization Gap Reduction:** Because each validation fold contained $64\text{--}65$ images, `Baseline` models triggered early stopping rapidly (median $18\text{--}20$ epochs; mean best epoch $9.6\text{--}12.1$) and exhibited a large validation-to-test AUC optimism gap of **$0.034\text{--}0.041$**. In contrast, `EASY_CL` and `HARD_CL` trained smoothly across all 60 epochs (mean best epochs $30.1\text{--}34.2$ and $23.2\text{--}26.8$, respectively) and narrowed the validation-to-test AUC gap to **$0.026\text{--}0.033$**, confirming stronger checkpoint transferability.
* **Probability Calibration vs. Overconfidence:** As reported in Table 1, **`HARD_CL` achieved the lowest (best) Brier score across all four architectures** ($0.1056\text{--}0.1136$). Conversely, while `EASY_CL` improved Brier score over baseline on three architectures, its prolonged late-stage convergence yielded sharper predictive probabilities, raising mean confidence on misclassified samples from $79.5\%\text{--}83.8\%$ (`Baseline`) to $85.5\%\text{--}87.2\%$ (`EASY_CL`) and thereby inflating average binary cross-entropy (BCE) log-loss on extreme outliers.

---

## 5. Discussion

Our findings validate the hypothesis that **curriculum learning functions effectively as a structured, difficulty-scheduled extension of data augmentation**. Unlike stochastic photometric jittering, which perturbs pixel intensities indiscriminately, mask-guided `Away` and `Toward` operators explicitly manipulate the diagnostic signal—lesion-to-background echogenicity contrast—along a controlled temporal trajectory.

The divergence between `EASY_CL` and `HARD_CL` offers valuable insights into neural feature learning on medical images. `EASY_CL` provides an explicit boundary prior during early optimization, facilitating rapid representation of lesion contours and enhancing sensitivity to subtle malignancies. However, on high-capacity backbones prone to overfitting (such as ResNet-50), early reliance on exaggerated contrast can induce overconfidence and slight degradation on benign cases. Conversely, `HARD_CL` acts as a progressive semantic regularizer: by initially attenuating intensity differences ($\gamma_0 = 0.9$), it prevents networks from latching onto coarse brightness shortcuts, compelling them to encode fine-grained speckle texture and boundary irregularity before natural contrast is restored. This mechanism explains why `HARD_CL` achieved universal split-level superiority ($92/92$ wins), optimal Brier calibration, and robust gains even on over-parameterized ResNet-50.

**Limitations and Future Work:** Two limitations warrant discussion. First, our contrast operators rely on ground-truth lesion segmentation masks during training; however, masks are **not required at inference time**, preserving clinical deployment efficiency. Future work will explore replacing manual masks with pseudo-masks generated by foundation segmentation models (e.g., SAM/MedSAM) or self-supervised saliency maps. Second, integrating post-hoc probability calibration (e.g., temperature scaling or label smoothing) into `EASY_CL` represents a promising avenue for suppressing overconfidence-induced log-loss inflation while retaining high recall.

---

## 6. Conclusion

In this paper, we presented a mask-guided contrast curriculum learning framework that extends conventional data augmentation with progressive, difficulty-scheduled photometric modulation for breast ultrasound classification. Across 13,800 rigorous cross-validation runs spanning ResNet-18, ResNet-34, ResNet-50, and DenseNet-121, our approach consistently improved diagnostic accuracy, F1-score, probability calibration, and cross-seed stability over standard training. By revealing the complementary clinical strengths of `EASY_CL` (high sensitivity) and `HARD_CL` (high precision, superior calibration, and $100\%$ split win rate), this work establishes difficulty-scheduled contrast augmentation as a practical and reliable training paradigm for computer-aided ultrasound diagnosis.

---

## References

1. Yap, M. H., Pons, G., Marti, J., Ganau, S., Sentis, M., Zwiggelaar, R., Davison, A. K., & Marti, R. (2017). Automated breast ultrasound lesions detection using convolutional neural networks. *IEEE Journal of Biomedical and Health Informatics*, 22(4), 1218–1226.
2. Byra, M., Galperin, M., Ojeda-Fournier, H., Olson, L., O'Boyle, M., Comstock, C., & Andre, M. (2019). Breast mass classification in sonography with transfer learning using a deep convolutional neural network and color conversion. *Medical Physics*, 46(2), 746–755.
3. Stavros, A. T., Thickman, D., Rapp, C. L., Dennis, M. A., Parker, S. H., & Sisney, G. A. (1995). Solid breast nodules: use of sonography to distinguish between benign and malignant lesions. *Radiology*, 196(1), 123–134.
4. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. In *Proc. International Conference on Machine Learning (ICML)* (pp. 1321–1330).
5. Shorten, C., & Khoshgoftaar, T. M. (2019). A survey on image data augmentation for deep learning. *Journal of Big Data*, 6(1), 1–48.
6. Perez, L., & Wang, J. (2017). The effectiveness of data augmentation in image classification using deep learning. *arXiv preprint arXiv:1712.04621*.
7. Zhang, H., Cisse, M., Dauphin, Y. N., & Lopez-Paz, D. (2018). mixup: Beyond empirical risk minimization. In *Proc. International Conference on Learning Representations (ICLR)*.
8. Yun, S., Han, D., Oh, S. J., Chun, S., Choe, J., & Yoo, Y. (2019). CutMix: Regularization strategy to train strong classifiers with localizable features. In *Proc. IEEE/CVF International Conference on Computer Vision (ICCV)* (pp. 6023–6032).
9. Bengio, Y., Louradour, J., Collobert, R., & Weston, J. (2009). Curriculum learning. In *Proc. International Conference on Machine Learning (ICML)* (pp. 41–48).
10. Jiménez-Sánchez, A., Mateus, D., Kirchhoff, S., Kirchhoff, C., Biberthaler, P., Navab, N., González Ballester, M. A., & Piella, G. (2022). Curriculum learning for improved femur fracture classification: Scheduling data with prior knowledge and uncertainty. *Medical Image Analysis*, 75, 102273.
11. Wei, J., Suriawinata, A., Ren, B., Liu, X., Lisovsky, M., Vaickus, L., Brown, C., Baker, M., Tomita, N., Torresani, J., Wei, J., & Hassanpour, S. (2021). Learn like a pathologist: Curriculum learning by annotator agreement for histopathology image classification. In *Proc. IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)* (pp. 2473–2483).
12. Hacohen, G., & Weinshall, D. (2019). On the power of curriculum learning in training deep networks. In *Proc. International Conference on Machine Learning (ICML)* (pp. 2535–2544).
13. Al-Dhabyani, W., Gomaa, M., Khaled, H., & Fahmy, A. (2020). Dataset of breast ultrasound images. *Data in Brief*, 28, 104863.
14. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In *Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 770–778).
15. Huang, G., Liu, Z., Van Der Maaten, L., & Weinberger, K. Q. (2017). Densely connected convolutional networks. In *Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 4700–4708).
