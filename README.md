<h1 align="center">NOTICE: Relation-Level Noise Benchmark and Reliability Calibration for Composed Image Retrieval</h1>

<p align="center">
  <strong>Xiangrun&nbsp;Li</strong><sup>1</sup> &ensp; <strong>Zixu&nbsp;Li</strong><sup>1</sup> &ensp; <strong>Zhiwei&nbsp;Chen</strong><sup>1</sup> &ensp; <strong>Zhiheng&nbsp;Fu</strong><sup>1</sup><br>
  <strong>Mingyu&nbsp;Zhang</strong><sup>1</sup> &ensp; <strong>Fangxu&nbsp;Liu</strong><sup>1</sup> &ensp; <strong>Yupeng&nbsp;Hu</strong><sup>1,*</sup>
</p>

<p align="center">
  <sup>1</sup> School of Software, Shandong University, Jinan 250100, China<br>
  <sup>*</sup> Corresponding author
</p>

<p align="center">
  <a href="https://huggingface.co/datasets/iLearn-Lab/Noise-CIR-AAAI2027/resolve/main/fashion_iq_data_train_noisy.json?download=true"><img src="assets/badges/fashioniq.svg" height="24" alt="FashionIQ annotations"></a>&nbsp; <a href="https://huggingface.co/datasets/iLearn-Lab/Noise-CIR-AAAI2027/resolve/main/cirr_train_noisy.json?download=true"><img src="assets/badges/cirr.svg" height="24" alt="CIRR annotations"></a>&nbsp; <a href="#experiment-results"><img src="assets/badges/results.svg" height="24" alt="Results tables"></a>
</p>

## 📌 Introduction

NOTICE learns composed image retrieval from noisy training triplets. Given a reference image and a text description of the desired change, the model retrieves a target image. During training, NOTICE estimates how reliably each query matches its paired target and uses that confidence to weight a calibration loss alongside the retrieval loss.

[Experiment-Results](#experiment-results) · [Environment](#environment) · [Project Structure](#project-structure) · [Data Preparation](#data-preparation) · [Quick Start](#quick-start)

## Experiment-Results

The tables compare retrieval performance at four training noise ratios (0%, 20%, 50%, and 80%). All recall values are percentages. At 0%, the data loader uses the original training pairs.

### FashionIQ

Recall at ranks 10 and 50 on the validation set, reported for dress, shirt, and toptee. The last column averages the six category-level recall scores.

![FashionIQ validation results. At 80% training noise, NOTICE achieves 62.88% average recall across categories and ranks.](assets/results-fashioniq.png)

### CIRR

Recall over the full gallery (R@K) and within each query’s candidate group (Rsub@K). The last column averages full-gallery R@5 and group Rsub@1.

![CIRR retrieval results. At 80% training noise, NOTICE achieves 75.95% full-gallery R@5 and 70.03% group Rsub@1.](assets/results-cirr.png)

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
├── datasets.py                       # Read annotations and apply training noise
├── data_utils.py                     # Image preprocessing
├── utils.py                          # Logging and metric utilities
├── lavis/                            # Bundled model code and configurations
│   └── models/blip2_models/
│       ├── blip2.py                  # BERT and vision encoder initialization
│       └── blip2_cir.py              # NOTICE retrieval model and training losses
└── assets/                           # Result tables and README badges
```

## Data Preparation

Obtain the benchmark images, captions, and image splits from the [FashionIQ repository](https://github.com/XiaoxiaoGuo/fashion-iq) and the [CIRR repository](https://github.com/Cuberick-Orion/CIRR).

Download the NOTICE training annotations from [iLearn-Lab/Noise-CIR-AAAI2027 on Hugging Face](https://huggingface.co/datasets/iLearn-Lab/Noise-CIR-AAAI2027). Place each JSON file in the location shown below before training. Both dataset roots can be anywhere on disk.

| Dataset | Download from Hugging Face | Where to place it in your dataset |
| --- | --- | --- |
| FashionIQ | [fashion_iq_data_train_noisy.json](https://huggingface.co/datasets/iLearn-Lab/Noise-CIR-AAAI2027/resolve/main/fashion_iq_data_train_noisy.json?download=true) | Place the file directly in the FashionIQ root, alongside the `captions/` and `image_splits/` directories. |
| CIRR | [cirr_train_noisy.json](https://huggingface.co/datasets/iLearn-Lab/Noise-CIR-AAAI2027/resolve/main/cirr_train_noisy.json?download=true) | Place the file inside the CIRR root’s `captions/` directory, alongside `cap.rc2.train.json`. |

### FashionIQ layout

In the filenames below, `<category>` stands for `dress`, `shirt`, or `toptee`.

```text
FashionIQ/
├── fashion_iq_data_train_noisy.json   # NOTICE training annotations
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
│   ├── cirr_train_noisy.json      # NOTICE training annotations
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
