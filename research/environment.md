# Host & Environment Audit

- **Measured At (UTC):** `2026-12-06T08:20:14.353185+00:00`
- **Repository Root:** `/home/student/peter/surf3d-lab`

## Compute Hardware

- **CPU:** `Intel(R) Xeon(R) W-1370P @ 3.60GHz` (8 cores / 16 threads)
- **System RAM:** `61.3 GiB` total (`52.1 GiB` available)
- **GPU 0:** `NVIDIA GeForce RTX 3080, 10240 MiB, 595.99.02`

## Software Toolchain

- **OS:** `Linux-7.0.0-38-generic-x86_64-with-glibc2.43`
- **Python:** `3.13.17` (`/home/student/peter/surf3d-lab/.venv/bin/python`)
- **uv:** `uv 0.13.5 (x86_64-unknown-linux-gnu)`
- **git:** `git version 2.53.0`
- **nvcc:** `not installed`

## Storage & Guardrails

| Tier | Path | Footprint | Cap | Filesystem Free | Safety Floor | Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Local NVMe (Repo) | `/home/student/peter/surf3d-lab` | 0.240 GiB | <= 150 GiB | 396.6 / 936.8 GiB | >= 20 GiB | OK |
| Bulk HDD | `/mnt/hdd` | 0.000 GiB | <= 1000 GiB | 7019.6 / 7392.2 GiB | >= 20 GiB | OK |

## Read-Only Standard Cache Inventory

Read-only discovery of standard local/HDD model & dataset caches (prior experimental logs excluded).

### HuggingFace Hub (`/home/student/.cache/huggingface/hub`, total cache `37.57 GiB`)

| Cache Entry | Snapshot/Dir Size |
| --- | ---: |
| `datasets--nvidia--SAGE-10k` | 0.000 GiB |
| `models--Qwen--Qwen3-VL-2B-Instruct` | 0.011 GiB |
| `models--Ruicheng--moge-2-vitl-normal` | 1.233 GiB |
| `models--Ruicheng--moge-3-vitl` | 1.380 GiB |
| `models--apple--DepthPro-hf` | 1.773 GiB |
| `models--apple--DepthPro2` | 0.000 GiB |
| `models--depth-anything--DA3-BASE` | 0.504 GiB |
| `models--depth-anything--Depth-Anything-V2-Large-hf` | 1.249 GiB |
| `models--depth-anything--Depth-Anything-V2-Metric-Indoor-Large-hf` | 1.249 GiB |
| `models--facebook--VGGT-1B` | 4.681 GiB |
| `models--facebook--dinov2-base` | 0.645 GiB |
| `models--facebook--dinov2-large` | 1.134 GiB |
| `models--facebook--dinov2-small` | 0.082 GiB |
| `models--facebook--mask2former-swin-base-ade-semantic` | 0.402 GiB |
| `models--facebook--mask2former-swin-large-ade-semantic` | 0.807 GiB |
| `models--facebook--mask2former-swin-tiny-ade-semantic` | 0.354 GiB |
| `models--facebook--sam-vit-huge` | 7.166 GiB |
| `models--facebook--sam2.1-hiera-large` | 1.673 GiB |
| `models--facebook--sam2.1-hiera-small` | 0.172 GiB |
| `models--facebook--sam3` | 6.422 GiB |
| `models--google--siglip-base-patch16-224` | 0.760 GiB |
| `models--google--siglip-large-patch16-256` | 2.433 GiB |
| `models--jgkwak--solv3r` | 0.437 GiB |
| `models--naver--MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric` | 2.565 GiB |
| `models--nvidia--dvlt` | 0.436 GiB |

### PyTorch Checkpoints (`/home/student/.cache/torch/hub/checkpoints`, total cache `5.31 GiB`)

| Checkpoint File | Size |
| --- | ---: |
| `depthpro2-fov-ew55zg4kq7.pt` | 0.087 GiB |
| `depthpro2-h-eivtm5w7m5.pt` | 3.249 GiB |
| `depthpro2-l-tegstu7fim.pt` | 1.244 GiB |
| `dinov2_vitb14_reg4_pretrain.pth` | 0.323 GiB |
| `dsine.pt` | 0.271 GiB |
| `raft_large_C_T_SKHT_V2-ff5fadd5.pth` | 0.020 GiB |
| `tf_efficientnet_b5_ap-9e82fae8.pth` | 0.114 GiB |

### Bulk HDD (`/mnt/hdd`)

_No user directories present on `/mnt/hdd` yet._
