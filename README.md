<h1 align="center">NOTICE: Relation-Level Noise Benchmark and Reliability Calibration for Composed Image Retrieval</h1>

<p align="center">
  <strong>Xiangrun Li</strong> &ensp; <strong>Zixu Li</strong> &ensp; <strong>Zhiwei Chen</strong> &ensp; <strong>Zhiheng Fu</strong> &ensp; <br>
  <strong>Mingyu Zhang</strong> &ensp; <strong>Fangxu Liu</strong> &ensp; <strong>Yupeng Hu</strong><sup>*</sup>
</p>

<p align="center">
  <em>School of Software, Shandong University</em><br>
  <sup>*</sup>Corresponding author
</p>

<p align="center">
  <a href="mailto:liixiangrun@mail.sdu.edu.cn">liixiangrun@mail.sdu.edu.cn</a> · <a href="mailto:lizixu.cs@gmail.com">lizixu.cs@gmail.com</a><br>
  <a href="mailto:zivczw@gmail.com">zivczw@gmail.com</a> · <a href="mailto:fuzhiheng8@gmail.com">fuzhiheng8@gmail.com</a><br>
  <a href="mailto:zhmingyu.cs@gmail.com">zhmingyu.cs@gmail.com</a> · <a href="mailto:liufangxu@mail.sdu.edu.cn">liufangxu@mail.sdu.edu.cn</a> · <a href="mailto:huyupeng@sdu.edu.cn">huyupeng@sdu.edu.cn</a>
</p>

<p align="center">
  <strong>Data Download:</strong> <a href="https://huggingface.co/datasets/iLearn-Lab/Noise-CIR-AAAI2027">🤗 Hugging Face</a>
</p>

## 📌 Introduction

**Noise-CIR** is a benchmark for relation-level noise in composed image retrieval (CIR). Each query combines a reference image and modification text to retrieve a target image. The benchmark models cases where the elements remain semantically plausible while the conditional reference-to-target relation is corrupted.

**NOTICE (Noisy Triplet Relation Calibration Network)** learns from these triplets through two components. **Triplet Relation Reliability Estimation (TRE)** combines dual-space structural consistency with reference-bypass evidence to estimate a detached reliability prior. **Reliability-Guided Asymmetric Calibration (RAC)** retains negative discrimination for every query and uses the prior to control excessive positive matching to unreliable targets.

[Noise-CIR Benchmark](#noise-cir-benchmark) · [NOTICE Framework](#notice-framework) · [Experiment-Results](#experiment-results) · [Environment](#environment) · [Data Preparation](#data-preparation) · [Quick Start](#quick-start)

## Noise-CIR Benchmark

### Figure 1. CIR and relation-level noise

![Figure 1. CIR task, observed noise distribution, Noise-CIR examples, and random-shuffling settings.](assets/figure-1.png)

**Figure 1** illustrates the CIR task, the relation-level noise risks observed in **600 manually reviewed training triplets** from FashionIQ and CIRR, and representative corruption settings. Noise-CIR models **Editing Omission Noise (EON)**, **Constrained Mismatched Noise (CMN)**, and **Query Semantic Drift Noise (QSDN)**. The final panel presents the random-shuffling settings used in prior noisy-triplet studies.

### Figure 2. Noise-CIR construction pipeline

![Figure 2. Construction of editing omission, query semantic drift, and constrained mismatched noise.](assets/figure-2.png)

**Figure 2** shows how the three noise candidates are constructed.

- **EON** uses Qwen3-4B to extract modification attributes, remove a subset, and produce a fluent but incomplete edit.
- **CMN** uses SigLIP to select a semantically similar text or target image that introduces an attribute conflict.
- **QSDN** uses Qwen3-VL-4B to generate a target-oriented description, weakening the dependence on the reference image.

Noise is injected into the **training sets** at nominal rates of **20%, 50%, and 80%**. The selected triplets receive cached EON, CMN, and QSDN candidates in equal proportions. At **0%**, the original pairs are used. The original validation/test sets and evaluation protocols are preserved.

## NOTICE Framework

### Figure 3. Reliability estimation and asymmetric calibration

![Figure 3. NOTICE combines Triplet Relation Reliability Estimation with Reliability-Guided Asymmetric Calibration.](assets/figure-3.png)

**Figure 3** presents the two components of NOTICE.

- **TRE** compares batch-wise relation profiles in the composed-query and target-image spaces. It also measures reference-bypass risk using the stability of predictions under reference permutation and the strength of modification-text-to-target matching. These signals produce a **detached triplet relation reliability prior**.
- **RAC** assigns equal negative-discrimination weight to every query. Its positive calibration term penalizes annotated target scores above a tolerance boundary, applying a larger penalty to the same excess when the annotation is less reliable. The batch contribution is normalized by the total unreliability.

## Experiment-Results

The following results summarize NOTICE on **Noise-CIR** at four training noise rates. Values are **mean ± standard deviation over three runs**, expressed as percentages.

| Training noise | FashionIQ average | CIRR average |
| --- | ---: | ---: |
| 0% | 65.78 ± 0.15 | 81.92 ± 0.26 |
| 20% | 65.65 ± 0.17 | 78.57 ± 0.06 |
| 50% | 64.28 ± 0.40 | 75.96 ± 0.47 |
| 80% | 62.88 ± 0.13 | 72.99 ± 0.92 |

**FashionIQ average** is the mean of R@10 and R@50 across dress, shirt, and toptee. **CIRR average** is the mean of full-gallery R@5 and group Rsub@1.

## Environment

The server runs Python 3.10.8 with a CUDA 12.1 build of PyTorch. The core package versions are listed below.

| Package | Version |
| --- | --- |
| torch | `2.1.2+cu121` |
| torchvision | `0.16.2+cu121` |
| torchaudio | `2.1.2+cu121` |
| scikit-learn | `1.3.2` |
| transformers | `4.44.2` |
| timm | `1.0.27` |

Run the scripts from the repository root so Python imports the project's bundled `lavis/` implementation.

## Project Structure

```text
.
├── train.sh                          # Launch FashionIQ or CIRR training
├── train_NOTICE.py                   # NOTICE training loop and checkpoint selection
├── test_BLIP2.py                     # FashionIQ and CIRR validation metrics
├── run_cirr_test.sh                  # Run CIRR test prediction from a checkpoint directory
├── cirr_sub_BLIP2.py                 # Write full-gallery and group rankings for CIRR
├── datasets.py                       # Load training data and apply noise
├── data_utils.py                     # Image preprocessing
├── utils.py                          # Logging and metric utilities
├── lavis/                            # Bundled model code and configurations
│   └── models/blip2_models/
│       ├── blip2.py                  # BERT and vision encoder initialization
│       └── blip2_cir.py              # NOTICE retrieval model and training losses
└── assets/                           # Figures and README resources
```

## Data Preparation

Obtain the benchmark images, captions, and image splits from the [FashionIQ repository](https://github.com/XiaoxiaoGuo/fashion-iq) and the [CIRR repository](https://github.com/Cuberick-Orion/CIRR).

The Hugging Face dataset linked above contains the NOTICE training files for FashionIQ and CIRR. Place each JSON file in the local directory shown below.

### FashionIQ layout

In the filenames below, `<category>` stands for `dress`, `shirt`, or `toptee`.

```text
FashionIQ/
├── fashion_iq_data_train_noisy.json   # NOTICE training data
├── captions/
│   ├── cap.<category>.train.json
│   ├── cap.<category>.val.json
│   └── correction_dict_<category>.json
├── image_splits/
│   ├── split.<category>.train.json
│   ├── split.<category>.val.json
│   └── split.<category>.test.json
└── resized_image/
    ├── dress/<image_id>.jpg
    ├── shirt/<image_id>.jpg
    └── toptee/<image_id>.jpg
```

Include all three caption correction dictionaries. On the first run, the loader uses them with the validation captions and splits to build the per-category query and target caches.

### CIRR layout

```text
CIRR/
├── captions/
│   ├── cirr_train_noisy.json      # NOTICE training data
│   ├── cap.rc2.train.json
│   ├── cap.rc2.val.json
│   └── cap.rc2.test1.json
├── image_splits/
│   ├── split.rc2.train.json
│   ├── split.rc2.val.json
│   └── split.rc2.test1.json
├── train/<shard>/<image_id>.png
├── dev/<image_id>.png
└── test1/<image_id>.png
```

## Quick Start

**Configure the BERT checkpoint first.** In `lavis/models/blip2_models/blip2.py`, set the three empty `from_pretrained` paths in `init_tokenizer` and `init_Qformer` to your local `bert-base-uncased` directory. The vision encoder and BLIP-2 initialization also load pretrained weights, so the first run needs access to those downloads or their cached files.

These examples use the directory names shown above. Run them from the repository root with your local dataset directory.

```bash
# FashionIQ, 20% training noise
DATASETS=fashioniq FASHIONIQ_PATH=./FashionIQ NOISE=0.2 bash train.sh

# CIRR, 20% training noise
DATASETS=cirr CIRR_PATH=./CIRR NOISE=0.2 bash train.sh
```

Set `NOISE` to `0.0`, `0.2`, `0.5`, or `0.8` to select a table setting. The launcher writes each run under `exp/`, including `best_model.pt` and `metrics_best.json` in the model directory. For CIRR it also generates the full-gallery and group submission JSONs after training.

To regenerate the CIRR predictions from a saved run, pass the directory containing `best_model.pt` as the first argument.

```bash
bash run_cirr_test.sh "/path/to/model_directory" ./CIRR
```
