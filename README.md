# UGM DAC 2026 Face Anti-Spoofing Research

This repository contains the research paper, supporting figures, and experiment notebook for a six-class face anti-spoofing system developed for UGM DAC 2026.

## Paper Summary

The paper proposes a hybrid framework for classifying face images into `fake_mannequin`, `fake_mask`, `fake_printed`, `fake_screen`, `fake_unknown`, and `realperson`. The method combines:

- Dual-view deep learning, where each sample is represented by both a full image and a detected face crop.
- Three visual backbones: DINOv3 ViT-H+, DINOv3 ConvNeXt-Large with RGB+FFT input, and FSFM ViT-B/16.
- An artifact-aware Rotated-ML branch using color, texture, frequency, metadata, and frozen visual embedding features.
- A conservative rule-based meta-layer that uses DINOv3 ViT-H+ as the base decision and correction signals from ConvNeXt and Rotated-ML.

Key reported results:

- DINOv3 ViT-H+ validation macro-F1: `0.979`
- DINOv3 ConvNeXt-Large validation macro-F1: `0.973`
- FSFM ViT-B/16 validation macro-F1: `0.864`
- Rotated-ML out-of-fold macro-F1: `0.87519`
- Final leaderboard public score: `0.95715`
- Final leaderboard private score: `0.97538`

## Repository Layout

```text
.
├── notebook/
│   └── UGM_DAC_paper_ready_rerun_notebook.ipynb
├── fig/
│   ├── cleaning_diagram.png
│   ├── dataset_challenge_examples.png
│   ├── diagramspoofing.jpeg
│   └── ...
├── paper/
│   ├── IEEEtran.cls
│   ├── main.tex
│   └── main.pdf
└── README.md
```

## Build the Paper

From the repository root:

```bash
cd paper
tectonic main.tex
```

The compiled PDF is `paper/main.pdf`.

## Notes

Large local archives are ignored by Git. The notebook is included as the experiment reference, while the paper is the cleaned research artifact intended for reading and submission.
