# A Hybrid Dual-View and Artifact-Aware Framework for Multi-Class Face Anti-Spoofing

This repository contains the paper and experiment artifacts for a UGM DAC 2026 face anti-spoofing solution. This README is a short markdown digest of the paper. For complete equations, tables, visualizations, citations, and appendix details, read [`paper/main.pdf`](paper/main.pdf).

## Problem

Face authentication systems can be attacked with presentation media such as printed photos, screen replays, masks, mannequins, or other spoof objects. The task in this work is six-class face anti-spoofing:

| Class | Meaning |
| --- | --- |
| `realperson` | genuine human face image |
| `fake_printed` | printed face photograph attack |
| `fake_screen` | screen replay/display attack |
| `fake_mask` | face mask attack |
| `fake_mannequin` | mannequin or face-like object attack |
| `fake_unknown` | heterogeneous spoof type outside the main categories |

The main challenge is that spoof evidence is not always located only on the face. Some cues are local, such as facial texture or surface artifacts, while others are global, such as screen borders, paper edges, hands, background objects, or the overall shape of the spoof medium.

## Core Idea

The paper proposes a hybrid system that combines:

- Dual-view deep learning: each image is processed as both a full image and a face crop.
- Multiple visual backbones: DINOv3 ViT-H+, DINOv3 ConvNeXt-Large, and FSFM ViT-B/16.
- Frequency-aware input: the ConvNeXt branch uses RGB plus FFT magnitude channels.
- Artifact-aware machine learning: Rotated-ML uses metadata, color, texture, frequency, and frozen visual embedding features.
- Conservative meta-fusion: DINOv3 ViT-H+ is used as the base decision, with correction signals from ConvNeXt and Rotated-ML for ambiguous cases.

The design is intentionally not a single-model solution. The deep models capture semantic and spatial evidence, while the artifact branch captures non-semantic traces such as texture, compression, frequency patterns, and metadata.

## Data Cleaning

The training set was cleaned before modeling to reduce duplicate leakage and redundant samples.

| Step | Count |
| --- | ---: |
| Initial training images | 1,652 |
| Test images | 404 |
| Duplicate groups found with DINOv3 embeddings | 199 |
| Images removed by embedding-based deduplication | 225 |
| Remaining after embedding deduplication | 1,427 |
| Additional images removed by manual visual review | 106 |
| Final experimental training/validation set | 1,321 |

Near-duplicates were detected using DINOv3 embeddings and cosine similarity with threshold `0.97`. For each duplicate group, the retained image was selected by closeness to the class centroid. Anomaly candidates were used only as review signals, not removed automatically.

## Method Notes

The deep-learning branch uses feature-level dual-view fusion. The full image and face crop are passed through the same backbone separately, then their features are concatenated before the classifier. This avoids simply averaging two independent predictions and lets the classifier learn how local and global evidence interact.

| Model | Input | Resolution | Role |
| --- | --- | ---: | --- |
| DINOv3 ViT-H+ | full + crop RGB | 448x448 | strongest general visual backbone |
| DINOv3 ConvNeXt-Large | full + crop RGB+FFT | 384x384 | local structure and frequency artifacts |
| FSFM ViT-B/16 | full + crop RGB | 224x224 | face-security-specific representation |
| Rotated-ML | tabular artifact features | mixed | metadata, texture, frequency, and embedding evidence |

DINOv3 ViT-H+ and FSFM are adapted with LoRA using rank `8`, alpha `16`, and dropout `0.05`. Inference uses three test-time augmentations: standard resize, horizontal flip, and larger resize followed by center crop.

## Results

The main validation metric is macro-F1 because every class should contribute equally.

| Model or branch | Validation metric |
| --- | ---: |
| DINOv3 ViT-H+ | 0.979 macro-F1 |
| DINOv3 ConvNeXt-Large | 0.973 macro-F1 |
| FSFM ViT-B/16 | 0.864 macro-F1 |
| Rotated-ML | 0.87519 out-of-fold macro-F1 |

The ablation study supports the dual-view design. Best dual-view performance was equal to or better than full-only and crop-only settings for the three deep models.

| Model | Best full-only | Best crop-only | Best dual-view |
| --- | ---: | ---: | ---: |
| DINOv3 ConvNeXt-Large | 0.970 | 0.952 | 0.973 |
| DINOv3 ViT-H+ | 0.967 | 0.973 | 0.979 |
| FSFM ViT-B/16 | 0.776 | 0.841 | 0.864 |

The final submitted system uses the conservative algorithmic meta-layer:

| Leaderboard split | Score |
| --- | ---: |
| Public | 0.95715 |
| Private | 0.97538 |

These leaderboard scores are treated as competition evidence, not as proof of broad cross-dataset generalization, because hidden test labels are unavailable.

## Main Takeaways

- Full-image context matters because many spoof clues appear outside the cropped face.
- Face crops still matter, especially for face-security-specific models such as FSFM.
- Frequency and handcrafted artifact features remain useful as support signals even when large vision backbones dominate validation performance.
- A conservative correction layer can help ambiguous cases, but it is still manual and should not be treated as a learned general fusion model.
- The `fake_unknown` class remains the hardest conceptual class because it groups heterogeneous attack types.

## Limitations

The paper reports several limitations:

- Deep-model evaluation uses a single stratified validation split rather than k-fold validation.
- Hidden test labels are unavailable, so test-set per-class error analysis cannot be performed.
- The meta-layer is rule-based and manually chosen, not learned end-to-end.
- The full system is computationally heavy because it uses multiple large backbones, dual views, TTA, and a tabular branch.
- Face-crop margin and fallback crop parameters are heuristic.
- Results should be understood in the context of this competition dataset.

## Repository Structure

```text
.
├── fig/       # figures used by the paper
├── notebook/  # cleaned experiment notebook
├── paper/     # LaTeX source, IEEE class, and compiled PDF
└── README.md
```

Build the paper from the repository root:

```bash
cd paper
tectonic main.tex
```

The compiled paper is [`paper/main.pdf`](paper/main.pdf).
