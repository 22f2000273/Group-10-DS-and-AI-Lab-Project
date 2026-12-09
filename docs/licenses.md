# Licences and References

## 1. Code licence

The project code is released under the **MIT License** (see `LICENSE` at the repository root; copyright 2026). The trained model checkpoints were produced by the project team from the datasets below and are kept on the team server; they are covered by the same project licence, subject to the dataset terms in Section 2.

## 2. Dataset licences and terms

| Dataset | Licence / terms | Notes |
|---|---|---|
| WHU building dataset (aerial, Christchurch) | **CC BY 4.0** | Source: https://gpcv.whu.edu.cn/data/building_dataset.html — attribution to the WHU group is required under CC BY 4.0 |
| Inria Aerial Image Labeling dataset | No named licence; distributed by Inria for research use under the terms on the dataset page | Source: https://project.inria.fr/aerialimagelabeling/ — the test-split labels are withheld by the organisers; this project evaluates on the labelled portion released for training/validation-style use as prepared in Milestone 2 |
| Massachusetts Buildings dataset | No licence stated on the distribution page | Source: https://www.cs.toronto.edu/~vmnih/data (V. Mnih, University of Toronto). The building footprints originate from OpenStreetMap data (© OpenStreetMap contributors), which is available under the Open Database License (ODbL) |
| AIRS (deferred, test-only) | Not used in any reported result | Held for possible future evaluation only |

The datasets are **not** redistributed in this repository; only preparation code, tile metadata, and results are included. Anyone reproducing the work should obtain each dataset from its source under its own terms.

## 3. Model and method sources

| Item | Source |
|---|---|
| U-Net architecture | Ronneberger, O., Fischer, P., Brox, T. — "U-Net: Convolutional Networks for Biomedical Image Segmentation", MICCAI 2015 |
| ResNet-34 encoder variant (supplementary comparison only) | He, K. et al. — "Deep Residual Learning for Image Recognition", CVPR 2016; ImageNet pre-trained weights via `segmentation-models-pytorch` |
| AdaBN (extra test) | Li, Y. et al. — "Revisiting Batch Normalization for Practical Domain Adaptation" (AdaBN) |
| Massachusetts Buildings dataset | Mnih, V. — "Machine Learning for Aerial Image Labeling", PhD thesis, University of Toronto, 2013 |
| Inria Aerial Image Labeling dataset | Maggiori, E. et al. — "Can Semantic Labeling Methods Generalize to Any City? The Inria Aerial Image Labeling Benchmark", IGARSS 2017 |
| WHU building dataset | Ji, S., Wei, S., Lu, M. — "Fully Convolutional Networks for Multisource Building Extraction from an Open Aerial and Satellite Imagery Data Set", IEEE Transactions on Geoscience and Remote Sensing, 2019 |

## 4. Software

The implementation uses PyTorch and torchvision (BSD-style licences), NumPy, pandas, Pillow, Matplotlib, SciPy, and pytest, each under its own open-source licence; `segmentation-models-pytorch` (MIT) is used only for the supplementary encoder variant. The planned demo uses Gradio (Apache-2.0) hosted on Hugging Face Spaces.
