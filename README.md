# SVHN Multi-Digit Recognition Using Deep Learning

A computer vision research project for recognising multi-digit house numbers in natural street-view imagery using PyTorch, residual convolutional neural networks and ensemble learning.

**Final result: 95.36% exact-sequence accuracy on the official SVHN test set**, with 12,461 of 13,068 sequences correctly recognised.

## Results

| Metric | Validation | Official test |
| --- | ---: | ---: |
| Length accuracy | 98.59% | 98.64% |
| Digit accuracy | 96.09% | 97.61% |
| Exact-sequence accuracy | 92.93% | **95.36%** |
| Correct sequences | 3,104 / 3,340 | 12,461 / 13,068 |

Compared with the previous three-model ensemble, the advanced ensemble improved official test exact-sequence accuracy from 93.67% to 95.36% (+1.68 percentage points), correctly recognised 220 additional sequences and reduced sequence errors by 26.60%.

## Project objective

Automate the transcription of house numbers from supplied image regions. Unlike single-digit classification, the task requires predicting both the number of digits and their ordered identities. A sequence is counted as correct only when its length and every digit are correct.

## Dataset and preprocessing

**Dataset sources:**

- [Kaggle – Street View House Numbers (SVHN)](https://www.kaggle.com/datasets/stanfordu/street-view-house-numbers) — dataset download source used in this project.
- [Stanford University – Original SVHN Dataset](http://ufldl.stanford.edu/housenumbers/) — original dataset source.
  
| Partition | Images |
| --- | ---: |
| Training split | 30,062 |
| Validation split | 3,340 |
| Extra training data | 202,353 |
| Official test | 13,068 |

The preprocessing pipeline combines digit bounding boxes, expands the crop by 30% overall, preserves aspect ratio during resizing and pads images to 64 × 64 or 96 × 96 RGB. Pixel values are scaled to [0, 1]. Label 10 is mapped to zero; unused digit positions are masked with -100. The fixed validation split is reused throughout development.

## Architecture and methodology

```mermaid
flowchart TD
    A[Annotated house-number image] --> B[Crop, resize and pad]
    B --> C[11 CNN checkpoints at 64 or 96 pixels]
    C --> D[Length probabilities]
    C --> E[Digit probabilities]
    D --> F[Weighted length fusion]
    E --> G[Weighted digit fusion]
    F --> H[Decode ordered digit sequence]
    G --> H
```

The residual CNN family uses spatial feature extraction and separate classification heads for sequence length (six classes) and six digit positions (ten classes each). Training combines length cross-entropy with masked digit cross-entropy.

The advanced investigation evaluated 14 distinct candidate checkpoints and selected 11 active models using validation performance. Length and digit probability distributions are fused independently with fixed weights, then decoded using argmax. The final configuration uses original images only, without temperature scaling, adaptive reliability weighting or test-time augmentation.

## Experimental progression

| Experiment | Validation exact-sequence accuracy |
| --- | ---: |
| CNN-014 | 90.06% |
| CNN-018 — extra-data fine-tuning | 90.33% |
| CNN-020 — higher-resolution adaptation | 91.59% |
| Previous three-model ensemble | 91.92% |
| Advanced 11-model ensemble | **92.93%** |

Further experiments investigated deeper residual networks, mild augmentation, expanded spatial pooling, model complementarity, probability calibration and adaptive fusion. Calibration improved probability-quality metrics but did not improve the best exact-sequence result. Horizontal test-time augmentation improved individual candidates but reduced the selected ensemble's validation accuracy (92.69% for three views and 92.46% for five views).

## Error analysis

Of the 607 incorrect official test sequences, 380 contained one incorrect digit with correct length, 49 contained multiple incorrect digits with correct length and 178 had incorrect length. Macro-average digit recall was 97.46%.

| True sequence length | Test samples | Exact-sequence accuracy |
| --- | ---: | ---: |
| 1 | 2,483 | 95.85% |
| 2 | 8,356 | 95.66% |
| 3 | 2,081 | 94.14% |
| 4 | 146 | 88.36% |
| 5 | 2 | 0.00% |

The five-digit result is based on only two examples and should not be generalised.

## Research materials

Repository layout:

```text
SVHN-Multi-Digit-Recognition/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── SVHN_Advanced_Optimisation_GitHub.ipynb
├── docs/
│   └── SVHN_Research_White_Paper.pdf
├── src/
├── figures/
└── results/
```

The notebook documents the experimental workflow, including the final frozen configuration (STEP 54G) and official test evaluation (STEP 54H). The white paper provides the research methodology, results, figures and limitations.

## Reproducibility

The original experiments were conducted in Google Colab with Python, PyTorch, CUDA, NumPy, pandas, SciPy, Pillow and Matplotlib. The notebook uses Google Drive paths and requires the original SVHN images, annotation metadata, fixed split, source modules and saved model checkpoints. It is a research record, not a standalone inference application.

To reproduce the final evaluation, prepare the original dataset and metadata, restore the required checkpoints and source modules, configure the project paths, and follow the notebook's dependency and recovery steps before STEP 54G and STEP 54H. The recorded final run verified checkpoint integrity, saved prediction reconstruction and protection of previous experimental files. A fresh end-to-end run of the cleaned notebook has not been verified. Dataset images and large checkpoint files are not intended for inclusion in the Git repository.

## Limitations and future work

- The system uses annotation-assisted cropping; it is not an end-to-end house-number detector.
- Repeated validation-based optimisation and earlier exposure to the official test set limit evaluation independence. The final configuration was frozen before its final test evaluation, with no subsequent test-based adjustment.
- Digit accuracy is measured at ground-truth positions, including samples with incorrect predicted lengths.
- Longer sequences are underrepresented, and the ensemble requires 11 model forward passes per image. Deployment latency has not been benchmarked.

Future work could investigate end-to-end detection, stronger sequence modelling, knowledge distillation and improved training-data diversity.

## References

- Netzer et al. (2011). *Reading Digits in Natural Images with Unsupervised Feature Learning.* NIPS Workshop on Deep Learning and Unsupervised Feature Learning.
- Goodfellow et al. (2014). *Multi-digit Number Recognition from Street View Imagery using Deep Convolutional Neural Networks.* ICLR.

## Project context

Developed as an applied machine learning research project for the Artificial Intelligence Skill Set at North Metropolitan TAFE.

## Included research artifacts

- [Research notebook](notebooks/SVHN_Advanced_Optimisation_GitHub.ipynb)
- [White paper (PDF)](docs/SVHN_Research_White_Paper.pdf)
- [Final performance table](results/final_performance.csv)

![Final accuracy comparison](figures/01_final_accuracy_comparison.png)

The source modules were recovered from notebook code cells. The CSV tables were exported from recorded notebook outputs (display precision), not copied from the original Drive files. The original prediction cache, frozen configuration JSON, checkpoint weights and dataset are not included. Requirements are a suggested unpinned dependency list, not a verified environment lock.
