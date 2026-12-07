# ChangeBridge: Spatiotemporal Image Generation with Multimodal Controls for Remote Sensing

[[arXiv]](https://arxiv.org/abs/2507.04678) [[CVPR]](https://openaccess.thecvf.com/content/CVPR2026/html/Zhao_ChangeBridge_Spatiotemporal_Image_Generation_with_Multimodal_Controls_for_Remote_Senisng_CVPR_2026_paper.html)

## Abstract

ChangeBridge generates post-event scenes from pre-event observations under multimodal controls.

- It supports conditional forecasting from planned changes.
- It serves as a data engine for change detection tasks.

<p align="left">
  <a href="./figures/abstract.png"><img src="./figures/abstract.png" width="55%" alt="ChangeBridge task overview"></a>
</p>

## ChangeBridge Overview

<p align="left">
  <a href="./figures/experiment6.png"><img src="./figures/experiment6.png" width="55%" alt="ChangeBridge qualitative results"></a>
</p>

<details>
<summary>Method details</summary>

<p align="left">
  <a href="./figures/method1.png"><img src="./figures/method1.png" width="55%" alt="ChangeBridge method details"></a>
</p>

</details>

## A. Preparations

### 1. Datasets

| Modality | Dataset |
|---|---|
| Layout | [WHU-CD](https://gpcv.whu.edu.cn/data/building_dataset.html) (Building change detection dataset add.zip) |
| Semantic | [SECOND](https://drive.google.com/file/d/1mN8jzCKKK27p3ODGoDgepjiRYGQpB34u/view) |
| Text | [LEVIR-CC](https://huggingface.co/datasets/lcybuaa/LEVIR-CC/resolve/main/Levir-CC-dataset.zip?download=true) · [LevirCC_Coords.zip](LevirCC_Coords.zip?raw=true) |

Extract `LevirCC_Coords.json` into the LEVIR-CC dataset root.

```text
<dataset-root>/
├── A/                           # Pre-event images
├── B/                           # Post-event targets
├── label/                       # Multimodal controls
│                                # a) Layout: binary change mask
│                                # b) Semantic: post-event semantic-change mask
│                                # c) Text: foreground mask for asynchronous drift
├── cond/                        # Text only: RGB spatial control for the denoiser
├── LevirCC_Coords.json          # Text only: captions and coordinates
└── list/
    ├── train.txt
    ├── val.txt
    └── test.txt
```

For Text, use [caption_to_scribble.py](preprocess/caption_to_scribble.py) to draw the images for `cond/` from the coordinates in `LevirCC_Coords.json`, then use [scribble_to_layout.py](preprocess/scribble_to_layout.py) to turn those images into masks for `label/`.

<details>
<summary>Text preprocessing commands</summary>

```bash
root=../datasets/LEVIR-CC
python preprocess/caption_to_scribble.py --json "$root/LevirCC_Coords.json" --out "$root/scribbles" --size 256 --line-width 2
mkdir -p "$root/cond"
find "$root/scribbles" -maxdepth 1 -name '*.png' -exec cp -t "$root/cond" {} +
python preprocess/scribble_to_layout.py --input "$root/cond" --output "$root/label" --road-width 13
```

</details>

### 2. Create and activate the environment

Tested on Linux with Python 3.10.21 and PyTorch 1.12.1+cu113.

```bash
conda create -n changebridge python=3.10 pip
conda activate changebridge
python -m pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
python -m pip install -r requirements.txt
python -m pip check
```

### 3. Pretrained weights

| Checkpoint | Used by | Download |
|---|---|---|
| VQGAN-f4 (BBDM) | U-Net image encoder and decoder | [VQ-f4 (.zip)](https://ommer-lab.com/files/latent-diffusion/vq-f4.zip) |
| KL-f8 | DiT image encoder and decoder | [Download (.ckpt)](https://github.com/zhenghuizhao/ChangeBridge/releases/download/weights-v1/CelebAMaskHQ-KL-f8-DiT-finetuned.ckpt) |
| DiT-XL/2 | DiT backbone initialization | [Download (.pt)](https://dl.fbaipublicfiles.com/DiT/models/DiT-XL-2-256x256.pt) |
| SkyCLIP ViT-B/32 | Text conditioning | [Download (.zip)](https://opendatasharing.s3.us-west-2.amazonaws.com/SkyScript/ckpt/SkyCLIP_ViT_B32_top50pct.zip) |

See the [weight manifest](weights_manifest.json) for checkpoint filenames and checksums.

## B. Train and Sample

Both bridge modes support U-Net and DiT for Layout, Semantic and Text.

- [`nonasy`](configs/nonasy) uses the baseline Brownian bridge. 
- [`asy`](configs/asy) uses a drift-asynchronous diffusion bridge.

<table>
<thead><tr><th>Layout</th><th>Semantic</th><th>Text</th></tr></thead>
<tbody>
<tr>
<td valign="top"><details><summary>U-Net (nonasy)</summary>
<pre><code>python main.py --config configs/nonasy/unet_layout.yaml --train \
  --data-root ../datasets/WHU \
  --encoder-checkpoint ../ChangeBridge_Weights/Encoder/CelebAMaskHQ-VQGAN-f4.ckpt \
  --gpu_ids 0

python main.py --config configs/nonasy/unet_layout.yaml --sample_to_eval \
  --data-root ../datasets/WHU \
  --encoder-checkpoint ../ChangeBridge_Weights/Encoder/CelebAMaskHQ-VQGAN-f4.ckpt \
  --weights-only --resume_model results/WHU/UNet-nonasy/checkpoint/last_model.pth \
  --gpu_ids 0</code></pre>
</details></td>
<td valign="top"><details><summary>U-Net (nonasy)</summary>
<pre><code>python main.py --config configs/nonasy/unet_semantic.yaml --train \
  --data-root ../datasets/SECOND \
  --encoder-checkpoint ../ChangeBridge_Weights/Encoder/CelebAMaskHQ-VQGAN-f4.ckpt \
  --gpu_ids 0

python main.py --config configs/nonasy/unet_semantic.yaml --sample_to_eval \
  --data-root ../datasets/SECOND \
  --encoder-checkpoint ../ChangeBridge_Weights/Encoder/CelebAMaskHQ-VQGAN-f4.ckpt \
  --weights-only --resume_model results/SECOND/UNet-nonasy/checkpoint/last_model.pth \
  --gpu_ids 0</code></pre>
</details></td>
<td valign="top"><details><summary>U-Net (nonasy)</summary>
<pre><code>python main.py --config configs/nonasy/unet_text.yaml --train \
  --data-root ../datasets/LEVIR-CC \
  --encoder-checkpoint ../ChangeBridge_Weights/Encoder/CelebAMaskHQ-VQGAN-f4.ckpt \
  --clip-checkpoint ../ChangeBridge_Weights/CLIP/SkyCLIP_ViT_B32.pt \
  --gpu_ids 0

python main.py --config configs/nonasy/unet_text.yaml --sample_to_eval \
  --data-root ../datasets/LEVIR-CC \
  --encoder-checkpoint ../ChangeBridge_Weights/Encoder/CelebAMaskHQ-VQGAN-f4.ckpt \
  --clip-checkpoint ../ChangeBridge_Weights/CLIP/SkyCLIP_ViT_B32.pt \
  --weights-only --resume_model results/LEVIR-CC/UNet-nonasy/checkpoint/last_model.pth \
  --gpu_ids 0</code></pre>
</details></td>
</tr>
<tr>
<td valign="top"><details><summary>U-Net (asy)</summary>
<pre><code>python main.py --config configs/asy/unet_layout.yaml --train \
  --data-root ../datasets/WHU \
  --encoder-checkpoint ../ChangeBridge_Weights/Encoder/CelebAMaskHQ-VQGAN-f4.ckpt \
  --gpu_ids 0

python main.py --config configs/asy/unet_layout.yaml --sample_to_eval \
  --data-root ../datasets/WHU \
  --encoder-checkpoint ../ChangeBridge_Weights/Encoder/CelebAMaskHQ-VQGAN-f4.ckpt \
  --weights-only --resume_model results/WHU/UNet-asy/checkpoint/last_model.pth \
  --gpu_ids 0</code></pre>
</details></td>
<td valign="top"><details><summary>U-Net (asy)</summary>
<pre><code>python main.py --config configs/asy/unet_semantic.yaml --train \
  --data-root ../datasets/SECOND \
  --encoder-checkpoint ../ChangeBridge_Weights/Encoder/CelebAMaskHQ-VQGAN-f4.ckpt \
  --gpu_ids 0

python main.py --config configs/asy/unet_semantic.yaml --sample_to_eval \
  --data-root ../datasets/SECOND \
  --encoder-checkpoint ../ChangeBridge_Weights/Encoder/CelebAMaskHQ-VQGAN-f4.ckpt \
  --weights-only --resume_model results/SECOND/UNet-asy/checkpoint/last_model.pth \
  --gpu_ids 0</code></pre>
</details></td>
<td valign="top"><details><summary>U-Net (asy)</summary>
<pre><code>python main.py --config configs/asy/unet_text.yaml --train \
  --data-root ../datasets/LEVIR-CC \
  --encoder-checkpoint ../ChangeBridge_Weights/Encoder/CelebAMaskHQ-VQGAN-f4.ckpt \
  --clip-checkpoint ../ChangeBridge_Weights/CLIP/SkyCLIP_ViT_B32.pt \
  --gpu_ids 0

python main.py --config configs/asy/unet_text.yaml --sample_to_eval \
  --data-root ../datasets/LEVIR-CC \
  --encoder-checkpoint ../ChangeBridge_Weights/Encoder/CelebAMaskHQ-VQGAN-f4.ckpt \
  --clip-checkpoint ../ChangeBridge_Weights/CLIP/SkyCLIP_ViT_B32.pt \
  --weights-only --resume_model results/LEVIR-CC/UNet-asy/checkpoint/last_model.pth \
  --gpu_ids 0</code></pre>
</details></td>
</tr>
<tr>
<td valign="top"><details><summary>DiT (nonasy)</summary>
<pre><code>python main.py --config configs/nonasy/dit_layout.yaml --train \
  --data-root ../datasets/WHU \
  --encoder-checkpoint ../ChangeBridge_Weights/Encoder/CelebAMaskHQ-KL-f8-DiT-finetuned.ckpt \
  --dit-checkpoint ../ChangeBridge_Weights/DiT/DiT-XL-2-256x256.pt \
  --gpu_ids 0

python main.py --config configs/nonasy/dit_layout.yaml --sample_to_eval \
  --data-root ../datasets/WHU \
  --encoder-checkpoint ../ChangeBridge_Weights/Encoder/CelebAMaskHQ-KL-f8-DiT-finetuned.ckpt \
  --dit-checkpoint ../ChangeBridge_Weights/DiT/DiT-XL-2-256x256.pt \
  --weights-only --resume_model results/WHU/DiT-nonasy/checkpoint/last_model.pth \
  --gpu_ids 0</code></pre>
</details></td>
<td valign="top"><details><summary>DiT (nonasy)</summary>
<pre><code>python main.py --config configs/nonasy/dit_semantic.yaml --train \
  --data-root ../datasets/SECOND \
  --encoder-checkpoint ../ChangeBridge_Weights/Encoder/CelebAMaskHQ-KL-f8-DiT-finetuned.ckpt \
  --dit-checkpoint ../ChangeBridge_Weights/DiT/DiT-XL-2-256x256.pt \
  --gpu_ids 0

python main.py --config configs/nonasy/dit_semantic.yaml --sample_to_eval \
  --data-root ../datasets/SECOND \
  --encoder-checkpoint ../ChangeBridge_Weights/Encoder/CelebAMaskHQ-KL-f8-DiT-finetuned.ckpt \
  --dit-checkpoint ../ChangeBridge_Weights/DiT/DiT-XL-2-256x256.pt \
  --weights-only --resume_model results/SECOND/DiT-nonasy/checkpoint/last_model.pth \
  --gpu_ids 0</code></pre>
</details></td>
<td valign="top"><details><summary>DiT (nonasy)</summary>
<pre><code>python main.py --config configs/nonasy/dit_text.yaml --train \
  --data-root ../datasets/LEVIR-CC \
  --encoder-checkpoint ../ChangeBridge_Weights/Encoder/CelebAMaskHQ-KL-f8-DiT-finetuned.ckpt \
  --dit-checkpoint ../ChangeBridge_Weights/DiT/DiT-XL-2-256x256.pt \
  --clip-checkpoint ../ChangeBridge_Weights/CLIP/SkyCLIP_ViT_B32.pt \
  --gpu_ids 0

python main.py --config configs/nonasy/dit_text.yaml --sample_to_eval \
  --data-root ../datasets/LEVIR-CC \
  --encoder-checkpoint ../ChangeBridge_Weights/Encoder/CelebAMaskHQ-KL-f8-DiT-finetuned.ckpt \
  --dit-checkpoint ../ChangeBridge_Weights/DiT/DiT-XL-2-256x256.pt \
  --clip-checkpoint ../ChangeBridge_Weights/CLIP/SkyCLIP_ViT_B32.pt \
  --weights-only --resume_model results/LEVIR-CC/DiT-nonasy/checkpoint/last_model.pth \
  --gpu_ids 0</code></pre>
</details></td>
</tr>
<tr>
<td valign="top"><details><summary>DiT (asy)</summary>
<pre><code>python main.py --config configs/asy/dit_layout.yaml --train \
  --data-root ../datasets/WHU \
  --encoder-checkpoint ../ChangeBridge_Weights/Encoder/CelebAMaskHQ-KL-f8-DiT-finetuned.ckpt \
  --dit-checkpoint ../ChangeBridge_Weights/DiT/DiT-XL-2-256x256.pt \
  --gpu_ids 0

python main.py --config configs/asy/dit_layout.yaml --sample_to_eval \
  --data-root ../datasets/WHU \
  --encoder-checkpoint ../ChangeBridge_Weights/Encoder/CelebAMaskHQ-KL-f8-DiT-finetuned.ckpt \
  --dit-checkpoint ../ChangeBridge_Weights/DiT/DiT-XL-2-256x256.pt \
  --weights-only --resume_model results/WHU/DiT-asy/checkpoint/last_model.pth \
  --gpu_ids 0</code></pre>
</details></td>
<td valign="top"><details><summary>DiT (asy)</summary>
<pre><code>python main.py --config configs/asy/dit_semantic.yaml --train \
  --data-root ../datasets/SECOND \
  --encoder-checkpoint ../ChangeBridge_Weights/Encoder/CelebAMaskHQ-KL-f8-DiT-finetuned.ckpt \
  --dit-checkpoint ../ChangeBridge_Weights/DiT/DiT-XL-2-256x256.pt \
  --gpu_ids 0

python main.py --config configs/asy/dit_semantic.yaml --sample_to_eval \
  --data-root ../datasets/SECOND \
  --encoder-checkpoint ../ChangeBridge_Weights/Encoder/CelebAMaskHQ-KL-f8-DiT-finetuned.ckpt \
  --dit-checkpoint ../ChangeBridge_Weights/DiT/DiT-XL-2-256x256.pt \
  --weights-only --resume_model results/SECOND/DiT-asy/checkpoint/last_model.pth \
  --gpu_ids 0</code></pre>
</details></td>
<td valign="top"><details><summary>DiT (asy)</summary>
<pre><code>python main.py --config configs/asy/dit_text.yaml --train \
  --data-root ../datasets/LEVIR-CC \
  --encoder-checkpoint ../ChangeBridge_Weights/Encoder/CelebAMaskHQ-KL-f8-DiT-finetuned.ckpt \
  --dit-checkpoint ../ChangeBridge_Weights/DiT/DiT-XL-2-256x256.pt \
  --clip-checkpoint ../ChangeBridge_Weights/CLIP/SkyCLIP_ViT_B32.pt \
  --gpu_ids 0

python main.py --config configs/asy/dit_text.yaml --sample_to_eval \
  --data-root ../datasets/LEVIR-CC \
  --encoder-checkpoint ../ChangeBridge_Weights/Encoder/CelebAMaskHQ-KL-f8-DiT-finetuned.ckpt \
  --dit-checkpoint ../ChangeBridge_Weights/DiT/DiT-XL-2-256x256.pt \
  --clip-checkpoint ../ChangeBridge_Weights/CLIP/SkyCLIP_ViT_B32.pt \
  --weights-only --resume_model results/LEVIR-CC/DiT-asy/checkpoint/last_model.pth \
  --gpu_ids 0</code></pre>
</details></td>
</tr>
</tbody>
</table>

Run from the repository root with your dataset and checkpoint paths. To continue training from a full checkpoint, use `--train --resume-training --resume_model <checkpoint>` with the matching configuration. The sampling commands use `--weights-only`.

## C. Visual Results

<p align="left">
  <a href="./figures/method0.png"><img src="./figures/method0.png" width="55%" alt="ChangeBridge method overview"></a>
</p>

## Acknowledgments

We thank the authors of [BBDM](https://github.com/xuekt98/BBDM) for sharing the Brownian bridge implementation used in ChangeBridge.

## Citation

```bibtex
@InProceedings{Zhao_2026_CVPR,
  author    = {Zhao, Zhenghui and Wu, Chen and Cao, Xiangyong and Wang, Di and Chen, Hongruixuan and Tang, Datao and Zhang, Liangpei and Zheng, Zhuo},
  title     = {ChangeBridge: Spatiotemporal Image Generation with Multimodal Controls for Remote Senisng},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  month     = {June},
  year      = {2026},
  pages     = {27761-27771}
}
```
