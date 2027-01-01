# Member 4 - Hyperparameter Tuning and Output Processing

## Final Selected Model

- Architecture: U-Net ResNet-34
- Initial learning rate: 0.0001
- Batch size: 4
- Best epoch: 34
- Validation mIoU: 84.04%
- Model: results/unet_resnet34/best_model.pth

The final configuration was selected through team
hyperparameter experiments.

## Final Coverage Results

| Land Cover | Rural | Urban |
|---|---:|---:|
| Vegetation | 73.70% | 2.47% |
| Water | 26.17% | 0.00% |
| Roads | 0.02% | 31.24% |
| Buildings | 0.11% | 66.08% |
| Bare soil | 0.00% | 0.21% |
| Impervious surface | 0.13% | 97.32% |

Green-space coverage is calculated from vegetation.
Impervious coverage is calculated from roads and buildings.

These values represent predicted pixel coverage.

## Additional Batch Size 1 Experiment

| Initial LR | Best Epoch | Validation mIoU |
|---|---:|---:|
| 0.001 | 4 | 34.34% |
| 0.0001 | 10 | 59.42% |
| 0.00001 | 6 | 62.67% |

These preliminary experiments were conducted using
FP32 and batch size 1. They are retained as additional
experimental evidence, not the deployed model.

## Deliverables

- Five-class colour-coded segmentation maps
- Coverage calculation module
- Rural and urban demonstrations
- Hyperparameter tuning results
- Model performance graphs

## Final Demonstration Files

results/final_model_bs4/rural/
results/final_model_bs4/urban/

Run demo_final_model.py to regenerate the demonstrations
using the final selected model.

Earlier batch-size-1 results are retained separately
in results/final_model/ and results/tuning_10epochs_fp32/.

## Limitations

The model may misclassify narrow roads and land-cover
boundaries. Predicted coverage is an estimate rather
than a verified ground measurement.

The reported mIoU is a validation result.
Independent test evaluation remains separate.