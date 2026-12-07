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

* `scripts/rescore_saved_frames.py results_ccs_eval_<tag>/run_Adv_TGD_Main`: re-scores the saved frames (no attack / last step / best step / saved pick).
* `scripts/compute_fid.py results_ccs_eval_<tag>/run_Adv_TGD_Main`: FID of the attacked faces against the clean sources (needs `pytorch-fid`).
* `configs/pairs_celebahq_25.json`: a 25-pair list; its sources are read from `assets/datasets/CelebA-HQ/`.
* `configs/pairs_celebahq_200.json`: 200 pairs (seeded shuffle of CelebA-HQ sources, round robin over five targets, prompts from the 25-pair list).

Results on those 200 pairs (victim IR152, `thresholds_crop1.json`, steps 40-60, FAR 0.01, victim-picked frame, about 44 victim queries per pair):

| Surrogates | ASR (%) | PSNR | SSIM | FID |
|---|---|---|---|---|
| FaceNet + IRSE50 | 64.0 | 25.72 | 0.974 | 39.6 |
| FaceNet + IRSE50 + ArcFace | 74.0 | 25.99 | 0.976 | 40.7 |
| Paper (IR152) | 90.6 | 28.18 | 0.981 | 25.9 |

FID is against the clean sources. With `query_attack.py` (any of the 21 frames passing) the ASR is 60.5 % and 67.0 % against 10.5 % and 8.0 % for a mismatched-target control. These runs use our own pairs and prompts, so they are not a like-for-like comparison with the paper.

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
