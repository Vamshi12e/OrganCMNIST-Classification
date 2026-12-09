# Explainable Deep Learning for Abdominal Organ Classification Using OrganCMNIST

**Module:** Introduction to AI Technologies (44-710914)

## Reproducibility

In Google Colab, open the file [main.ipynb](main.ipynb), set a T4 GPU in Runtime settings and hit Run all. Internet is needed to install dependencies and to download OrganCMNIST and pretrained weights. The notebook processes the pre-processing, training, validation, test, robustness analysis and visualisation by Grad-CAM. It produces the results as a zip file at its last cell.

The notebooks have internal settings definition and export [config.yaml](config.yaml). [Requirements.txt](requirements.txt) and [environment.json](environment.json) contain the versions of software. There are six checkpoints named as `organcmnist_<seed>_<model>.pth`. The `restore()` function shows how to load a checkpoint. Fixed seeds are provided to support reproducibility, but the results may differ across different hardware/versions of libraries.

## 1. Introduction

An automatic anatomical recognition system based on computed tomography (CT) images can help organize medical images. But, having similar organs in view, unequal class frequencies and poor image quality can make classification difficile. This is a project that will examine if a pre-trained ResNet18 model will achieve better results in anatomical classification than a randomly initialised ResNet18 or a compact CNN. It is based on a public benchmark of small image patches extracted from the coronal CT images dataset in MedMNIST v2 ( Yang et al., 2023).

The hypothesis is that transfer learning will outperform scratch baseline in terms of macro F1-score and early learning, given the architecture matched baseline. The higher the Gaussian noise, the lower the predictive performance is expected to be. Grad-CAM gives extra insights into the spatial features linked to predictions, such as classification mistakes.

## 2. Methodology

It is a simple CNN with 3 convolutional blocks (32, 64 and 128 channels) that includes batch normalisation, ReLU and max pooling. The architecture is completed by adaptive pooling, dropout (0.2) and an 11-output classifier. This is a lightweight baseline.

ResNet18 is a method that enhances the propagation of gradients by utilizing residual connections (He et al., 2016). Compared to the scratch model, the proposed model uses the ImageNet-1K V1 pretrained weights. Both architectures are trained end-to-end with an 11 output layer in place of its original classifier. They are matched and isolate the effect of initialisation within the same computational budget.

Grad-CAM is a method that uses gradient-weighted feature maps of the last residual block to find the regions that are important for predicting a class (Selvaraju et al., 2017). The Gaussian noise is added in the original pixel domain and the values of the pixels are clipped and then re-normalised. Model is trained only once, then equivalent perturbations are used throughout.

## 3. Experimental Setup

OrganCMNIST contains 23,583 images representing 11 anatomical classes. The official splits remain unchanged:

| Split | Images | Purpose |
| --- | ---: | --- |
| Training | 12,975 | Weight optimisation |
| Validation | 2,392 | Model selection |
| Testing | 8,216 | Final evaluation |

The image is loaded at 64×64 pixels, repeated three times and normalised with ImageNet statistics. In order to maintain the anatomical orientation, strong geometric augmentation and flipping are avoided. Class frequencies vary widely, which means that overall accuracy is not enough but macro metrics can help.

![Dataset examples](figures/dataset_examples.png)

**Figure 1.** Examples of the 11 anatomical classes.

Experiments ran in Google Colab on a Tesla T4 GPU using Python 3.13.16, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, CUDA 13.0 and MedMNIST 3.0.2. Automatic mixed precision led to faster computation. For all models, AdamW optimizer was used with 0.0001 weight decay and cross-entropy loss.

For the learning rates, 0.0003 and 0.001, and batch size, 64 and 128, grid search was performed. The two epochs were completed for each combination with the same seed: 11. Final training: five epochs/seed 42/43. Hyperparameter selection and checkpoint retention were done with the highest validation macro F1. These decisions were not made using the test set. The experiment was conducted in three architectures with a total of 54 epochs.

Precision, recall and F1 weight classes are equally considered in macro precision, whereas overall accuracy is also considered. Macro one-vs-rest ROC-AUC evaluates class discrimination over thresholds. Confusion matrices are used to detect errors specific to each class.

## 4. Results and Discussion

### 4.1 Hyperparameter selection

The table reports the best validation macro F1 achieved during each tuning run.

| Learning rate | Batch size | CNN | Scratch | Transfer |
| ---: | ---: | ---: | ---: | ---: |
| 0.0003 | 64 | 0.9758 | 0.9646 | 0.9842 |
| 0.0003 | 128 | 0.9727 | 0.9610 | 0.9855 |
| 0.001 | 64 | 0.9779 | 0.9445 | 0.9743 |
| 0.001 | 128 | **0.9870** | **0.9687** | **0.9873** |

The learning rate and batch size for all architectures were set to 0.001 and 128. These settings worked best in the restricted grid and did not set the optimal parameters for the system globally. Tuning results can be found in full in [tuning_results.csv](results/tuning_results.csv).

### 4.2 Classification performance

The following test scores are means across both final seeds.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Macro AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| CNN | 0.89861 | 0.89025 | 0.88389 | 0.88532 | 0.99178 |
| Scratch | 0.87804 | 0.86833 | 0.87018 | 0.86368 | 0.99009 |
| Transfer | 0.89855 | 0.90050 | 0.88370 | 0.88678 | 0.99181 |

![Model comparison](figures/model_comparison.png)

**Figure 2.** Mean test metrics with standard deviation error bars.

This transfer learning method gained an additional 2.31% macro F1 score compared to scratch ResNet18. The first-epoch validation F1 was also higher (0.9650 compared to 0.9294), which backs up the earlier learning’s. CNN achieved slightly better accuracy and slightly more variance in accuracy across seeds, however. The method of transfer learning was not found to be superior to CNN macro F1 by more than 0.15 points.

For right lung, the transfer model got the F1 score of 0.9892, while for left kidney, it got the F1 score of 0.7879. There may be a part due to anatomical similarity and part due to class imbalance but these were not separated out. The generalisation gap was also evident by the mean best validation F1 of the transfer model of 0.9746, which was higher than the test F1 of 0.8868. Additional support is provided in [per-class results](results/per_class_metrics.csv), [test metrics](results/test_metrics.csv) and [learning curves](figures/learning_loss.png). The [test_std.csv](results/test_std.csv) file contains standard deviations.

### 4.3 Robustness testing

| Noise sigma | CNN F1 | Scratch F1 | Transfer F1 |
| ---: | ---: | ---: | ---: |
| 0.00 | 0.8853 | 0.8637 | 0.8868 |
| 0.05 | 0.6124 | 0.8543 | 0.7008 |
| 0.10 | 0.3068 | 0.7186 | 0.4209 |
| 0.20 | 0.0514 | 0.4113 | 0.1362 |

![Noise robustness](figures/noise_robustness.png)

**Figure 3.** Mean macro F1 under Gaussian noise.

In all models, there was a deterioration with increasing noise. To our surprise, all the nonzero noise levels for scratch ResNet18 were the strongest. At sigma 0.10, its F1 was 0.7186 compared with 0.4209 for transfer learning. Pretraining was thus found to boost the accuracy of clean images, but not resistance to these perturbations. Synthetic noise can not produce all real CT acquisition artefacts.

### 4.4 Explainability and responsible AI

![Grad-CAM examples](figures/gradcam_examples.png)

**Figure 4.** Correct and incorrect transfer model predictions with Grad-CAM overlays.

The first 3 and last 3 predictions from seed 42 are shown in Grad-CAM visualisations. The 1st pancreas image was misclassified with a 99.97% softmax score for bladder. This shows that having high confidence is not enough to be correct. The coarse activation maps also constrain the anatomical localisation. Heatmaps do not have clinical validity without segmentation masks and experts assessments.

The public benchmark does not require any private clinical records. Yet, despite this, the issues of demographic fairness, scanner-specific performance, and probability calibration and external hospital generalisation are not yet tested. Appropriate data governance, independent validation and human oversight would be needed for clinical deployment. This project is a research prototype and is not a diagnostic system.

### 4.5 Limitations

The use of 5 (or more) training epochs may be biasing results for randomly initialised networks, and 2 seeds allows for limited evidence of variability. A small image resolution and a narrow tuning grid can also limit the performance. Differences noted should not be regarded as statistically significant. Further training, more seeds, medical domain pretraining and realistic acquisition perturbations would further benefit future evaluation.

## 5. Conclusion

To validate the hypothesis that superior clean-image classification compared to scratch training, re-trained ResNet18 models outperformed both the other pre-trained models and the scratch-trained models in terms of macro F1 and AUC. CNN, however, was competitive and scratch ResNet18 showed significantly improved noise robustness. Grad-CAM identified areas with potentially informative information as well as confident errors. There should be a trade-off between classification accuracy, robustness and computational efficiency in model selection. Before considering medical deployment, future research should cover calibration, external validation, and quantitative explainability assessment should take place.

## Appendix – AI Transparency Declaration

**AITS Level 1 – No AI**

Artificial Intelligence (AI) has not been used
for any part of the activity.

## References

- He, K. et al. (2016). Deep Residual Learning for Image Recognition. CVPR. [Paper](https://arxiv.org/abs/1512.03385).

- Selvaraju, R.R. et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. ICCV. [Paper](https://arxiv.org/abs/1610.02391).

- Yang, J. et al. (2023). MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification. Scientific Data, 10, 41. [Paper](https://doi.org/10.1038/s41597-022-01721-8).
