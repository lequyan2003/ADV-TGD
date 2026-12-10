# Adv-TGD: Adversarial Text-Guided Diffusion for Face Recognition Impersonation Attacks

Official implementation of **Adv-TGD**, a generative adversarial framework that synthesizes photorealistic faces capable of impersonating target identities to deceive face recognition (FR) systems. Adv-TGD utilizes per-sample LoRA fine-tuning and a hybrid Salience-Guided Semantic Mask (SGSM) to achieve high attack success rates while maintaining superior visual fidelity.

---

## 📥 Datasets and Pre-trained Weights

To evaluate the artifacts and reproduce the pipeline, the following datasets, generative models, and evaluation models are required.

### Datasets
All experiments utilize the publicly available **CelebA-HQ** and **FFHQ** datasets. You can refer to [CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ) for CelebA-HQ download.
1. Download the datasets from their standard academic distribution sources.
2. Extract the data and place the specific source and target images into the corresponding directories prior to execution:
   * `celeba-hq_sample/src/`
   * `celeba-hq_sample/target/`

### Generative Model Weights
* **Base Models:** The framework automatically fetches generative backbones from HuggingFace (e.g., `stabilityai/stable-diffusion-2-1`). 
### Face Recognition (FR) Surrogate Weights
To evaluate the Attack Success Rate (ASR) and reproduce the loss guidance, pre-trained FR models are required. 
* The framework utilizes **IR152**, **IRSE50**, **MobileFace**, and **FaceNet** as the surrogate ensemble and evaluation models.
* These pre-trained weights can be downloaded from the public repository of prior work: [kopperx/Adv-Diffusion](https://github.com/kopperx/Adv-Diffusion). google drive link [here](https://drive.google.com/file/d/1Vuek5-YTZlYGoeoqyM5DlvnaXMeii4O8/view).
* Once downloaded, place the FR weights in the `pretrained_model` directory.
---

## 🛠 Environment Setup

We recommend using a Conda environment for consistent dependency management.

### Option A: Create from environment.yml (Recommended)

```bash
conda env create -f environment.yml
conda activate adv-tgd
```

### Option B: Manual Installation

```bash
pip install torch torchvision torchaudio
pip install diffusers transformers peft
pip install face_alignment opencv-python lpips open_clip_torch pandas tqdm insightface onnxruntime-gpu
```

---

## 📂 Project Structure

* `main.py`: Central execution engine and training loop
* `config.py`: Configuration classes and experimental hyperparameters
* `losses.py`: Implementation of composite adversarial objectives
* `face_processor.py`: Face alignment, SGSM generation, and seamless blending logic
* `environment.yml`: dependency environment file
* `celeba-hq_sample/`: Directory for source (`src/`) and target (`target/`) images

---

## 🚀 Usage

### 1. Running the Primary Attack

To execute the Adv-TGD pipeline using the proposed SGSM method:

```bash
python main.py
```

---

### 2. Reproducing Ablation Studies (Table 3)

To run the full suite of masking variants (Saliency-Only, Parsing-Only, Full-Image, and SGSM):

```bash
python main.py --ablation
```

---

### 3. Optional: stronger surrogates, calibrated thresholds, step window

ArcFace and AdaFace (CVLFace IR101, WebFace4M) can be used as surrogates. Fetch the checkpoints once, then pass them with `--train-frs`:

```bash
python scripts/fetch_cvlface.py        # needs: pip install omegaconf
python main.py --train-frs FaceNet IRSE50 ArcFace --victim IR152 --tag arcface
```

The thresholds in `config.py` only fit FaceNet on whole-image input. `scripts/calibrate_thresholds.py` recalibrates the FAR 0.1 / 0.01 / 0.001 thresholds from impostor pairs; ready-made files are in `configs/`. Select one with `ADV_THRESH_JSON`:

```bash
ADV_THRESH_JSON=configs/thresholds_crop1.json python main.py --train-frs FaceNet IRSE50 ArcFace --victim IR152
```

The final frame is chosen among the saved steps. `--set min_eval_step=40 max_eval_step=60 eval_far_level=0.01` restricts the window and the FAR a frame must pass, and `--reeval-only` repeats the selection on an existing results folder without retraining (use the same `--tag`). `--select-by surrogate` ranks frames with the surrogates only and queries the victim once.

Helper scripts, all run from the project root:

* `scripts/rescore_saved_frames.py results_ccs_eval_<tag>/run_Adv_TGD_Main --pairs <manifest>`: re-scores the saved frames (no attack / last step / best step / saved pick). With `--pairs` the frames are pasted back into the source photo as `main.py` does, which reproduces its ASR; without it the aligned crops are scored, which gives lower cosines.
* `scripts/compute_fid.py results_ccs_eval_<tag>/run_Adv_TGD_Main`: FID of the attacked faces against the clean sources (needs `pytorch-fid`).
* `configs/pairs_celebahq_25.json`: a 25-pair list; its sources are read from `assets/datasets/CelebA-HQ/`.
* `configs/pairs_celebahq_200.json`: 200 pairs (seeded shuffle of CelebA-HQ sources, round robin over five targets, prompts from the 25-pair list).

Results on those 200 pairs (`thresholds_crop1.json`, steps 40-60, FAR 0.01, victim-picked frame, about 44 victim queries per pair). The last two columns come from `query_attack.py`: the share of pairs where any of the 21 saved frames passes, and the same for a mismatched-target control (both are scored on the aligned crops, not on the image pasted back into the photo, so they sit below the ASR column).

| Victim | Surrogates | ASR (%) | PSNR | SSIM | FID | Any of 21 (%) | Control (%) |
|---|---|---|---|---|---|---|---|
| IR152 | FaceNet + IRSE50 | 64.0 | 25.72 | 0.974 | 39.6 | 60.5 | 10.5 |
| IR152 | FaceNet + IRSE50 + ArcFace | 74.0 | 25.99 | 0.976 | 40.7 | 67.0 | 8.0 |
| IR152 | FaceNet + IRSE50 + AdaFace | 78.0 | 25.90 | 0.975 | 39.1 | 70.5 | 11.0 |
| IR152 | FaceNet + IRSE50 + ArcFace + AdaFace | 77.5 | 26.00 | 0.976 | 39.6 | 72.0 | 9.0 |
| FaceNet | IR152 + IRSE50 + ArcFace | 66.0 | 26.33 | 0.978 | 37.9 | 59.5 | 6.0 |
| IRSE50 | FaceNet + IR152 + ArcFace | 12.5 | 26.12 | 0.977 | 39.6 | 33.5 | 1.0 |
| MobileFace | FaceNet + IR152 + ArcFace | 2.0 | 26.14 | 0.977 | 38.9 | 25.5 | 0.5 |
| Paper | IR152 victim | 90.6 | 28.18 | 0.981 | 25.9 | | |

FID is against the clean sources. With one ArcFace surrogate per victim the four-victim mean ASR is 38.6 %, against 85.9 % in the paper. IRSE50 and MobileFace have the strictest calibrated thresholds (0.6248 and 0.7224 at FAR 0.01) and the attacked faces only reach a mean cosine of about 0.46 and 0.45 against them, even though the surrogates pass 65-85 % of the same images. These runs use our own pairs and prompts, so they are not a like-for-like comparison with the paper.

The same 200 pairs re-scored at FAR 0.01 (ASR in %, frames pasted back into the photo). "Selected" is the frame `main.py` saved, "last step" takes no selection, "best step" is the best saved step by the victim's own cosine (an upper bound). The last column uses the thresholds in `config.py` instead of `configs/thresholds_crop1.json`; at those thresholds the unattacked source already passes for 2 %, 0.5 %, 7.5 % and 19 % of the pairs (IR152, FaceNet, IRSE50, MobileFace), so they correspond to a higher FAR on our pairs.

| Victim | Surrogates | Last step | Selected | Best step | Selected, `config.py` thresholds |
|---|---|---|---|---|---|
| IR152 | FaceNet + IRSE50 + ArcFace | 69.0 | 74.0 | 77.0 | 95.5 |
| FaceNet | IR152 + IRSE50 + ArcFace | 63.0 | 66.0 | 70.0 | 71.5 |
| IRSE50 | FaceNet + IR152 + ArcFace | 10.5 | 12.0 | 15.5 | 91.5 |
| MobileFace | FaceNet + IR152 + ArcFace | 0.5 | 2.0 | 3.0 | 85.5 |
| Mean | | 35.8 | 38.5 | 41.4 | 86.0 |

Selecting among the saved steps adds about 3 points over the last step. Most of the gap to the paper's 85.9 % mean is the threshold: with the `config.py` thresholds the same images give 86.0 %. IRSE50 is 12.0 here against 12.5 above: one pair sits on the threshold and moves with the PNG round trip.

Repo defaults end to end: the original surrogates only (no ArcFace/AdaFace), the `config.py` thresholds for training and scoring, same 200 pairs, steps 40-60, FAR 0.01. The ASR uses the loose `config.py` thresholds (see above), so it is not comparable with the calibrated table.

| Victim | Surrogates | ASR (%) | PSNR | SSIM | FID |
|---|---|---|---|---|---|
| IR152 | FaceNet + IRSE50 | 89.5 | 26.53 | 0.978 | 38.3 |
| FaceNet | IR152 + IRSE50 | 41.0 | 26.76 | 0.980 | 36.5 |
| IRSE50 | FaceNet + IR152 | 94.0 | 26.69 | 0.979 | 37.5 |
| MobileFace | FaceNet + IR152 | 78.5 | 26.58 | 0.979 | 37.5 |
| Mean | | 75.8 | 26.64 | 0.979 | 37.5 |
| Paper | IR152 victim | 90.6 | 28.18 | 0.981 | 25.9 |

The IR152 ASR is within a point of the paper (89.5 against 90.6), but PSNR stays about 1.6 dB and FID about 12 points away, as in the calibrated runs. Training with the repo defaults therefore does not close the quality gap. The four-victim mean is 75.8 % against 85.9 %; FaceNet is the low one.

---

## 📊 Dataset Loading

The script supports two loading modes:

* **Manifest Mode**:
  If `pairs_manifest_updated.json` exists, the script uses it to pair specific source images with target identities and LLaVA-generated prompts.

* **Directory Mode (Fallback)**:
  If no manifest is found, the script automatically performs round-robin pairing between images in:

  * `celeba-hq_sample/src/`
  * `celeba-hq_sample/target/`

---

## 📜 Ethical Considerations

This research is intended for defensive security analysis and privacy protection. All experiments utilized publicly available research datasets (CelebA-HQ). We do not release pre-trained weights for specific individuals. Our methodology aims to inform the development of more robust biometric verification systems against generative threats.
