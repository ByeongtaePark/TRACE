# Teacher-Referenced Gradient Alignment with Domain-Conflict Elimination for Out-of-Domain Knowledge Distillation

**Byeongtae Park\*, Seonggyeom Kim\*, Dong-Kyu Chae** · Hanyang University · **WACV 2027**

[Project Page](https://byeongtaepark.github.io/TRACE/) · Paper (coming soon)

\*Equal contribution

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="Overview of TRACE">
</p>

**TRACE** is a framework for out-of-domain knowledge distillation (OOD-KD). A lightweight VAE-based **domain rectifier**
maps teacher and student features into a shared rectified space. **Consensus Gradient Surgery (CGS)** resolves
conflicts between teacher and student gradients. The student is then trained with **multi-level distillation** in the
rectified space. The rectifier is discarded at test time.

## Results

Accuracy averaged over three seeds (ResNet-34 → MobileNetV3-Small). See the paper for per-dataset results.

| Method | M2S | S2S | S2M | Total Avg. |
|---|:---:|:---:|:---:|:---:|
| NoKD | 0.617 | 0.661 | 0.628 | 0.635 |
| AuG-KD | 0.632 | 0.663 | 0.619 | 0.638 |
| **TRACE** | **0.659** | **0.691** | **0.651** | **0.667** |

## Installation

Python 3.9 and an NVIDIA GPU are required.

```bash
git clone https://github.com/ByeongtaePark/TRACE.git
cd TRACE
pip install -r requirements.txt
```

## Data

Place Office-31, OfficeHome, PACS and VisDA-2017 under `datasets/`. Each domain folder is a torchvision `ImageFolder`
root, with class folders directly inside it.

```
datasets/
├── office/       amazon/  webcam/  dslr/
├── officehome/   Art/  Clipart/  Product/  RealWorld/
├── pacs/         art_painting/  cartoon/  photo/  sketch/
└── visda/        train/  validation/
```

For Office-31, move the class folders out of `<domain>/images/` up one level.

## Usage

Run the scripts from the repository root. Set `dataset=`, `seed=` and `ablation=` at the top of each script.

**1. Train teachers**

```bash
bash run_teacher_single.sh   # teacher on one domain      (for S2S, S2M)
bash run_teacher_multi.sh    # teacher on other domains   (for M2S, VFM)
```

**2. Distill into the student**

```bash
bash run_m2s.sh   # multiple teacher domains → one student domain
bash run_s2s.sh   # one teacher domain → one student domain
bash run_s2m.sh   # one teacher domain → multiple student domains
bash run_vfm.sh   # CLIP / DINOv2 teacher → ResNet-34 student (224×224)
```

`ablation` is one of `TRACE`, `hyper_search`, `nokd` and `rawkd`. To reproduce the paper, use `hyper_search`. It
searches the adaptive EMA coefficients α (`--q`) and β (`--r`) and selects them on the validation split. Results
are written to `model/<teacher>_to_<student>/`.

## Citation

```bibtex
% The official BibTeX entry will be provided after the WACV 2027 proceedings are published.
```

## Acknowledgements

Our implementation builds on the code of [AuG-KD](https://github.com/IshiKura-a/AuG-KD) (MIT License). We thank the
authors for releasing their code.

## License

This project is released under the [MIT License](LICENSE).
