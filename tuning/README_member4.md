# Member 4 - Hyperparameter Tuning and Output Processing

## Objective

Optimise the U-Net ResNet-34 model and develop
land-cover segmentation and coverage analysis modules
for sponge city assessment.

## Experimental Settings

- Dataset: LoveDA
- Image size: 512 x 512
- Training patches: 11,568
- Validation patches: 2,476
- Optimiser: Adam
- Loss function: Cross-Entropy + Dice
- Batch size: 1
- Precision: FP32
- Random seed: 42
- Selection metric: Validation mIoU
- Preliminary training: 10 epochs per trial

Batch size 1 was selected to reduce GPU memory usage
and maintain a fixed batch size during learning-rate comparison.

FP32 was used after numerical instability was observed
during mixed-precision training.

## Grid Search Results

| Initial LR | Best Epoch | mIoU | Pixel Accuracy |
|---|---:|---:|---:|
| 0.001 | 4 | 34.34% | 65.18% |
| 0.0001 | 10 | 59.42% | 80.95% |
| 0.00001 | 6 | 62.67% | 82.67% |

The best initial learning rate was 0.00001.

Trials were conducted using Google Colab and an
NVIDIA RTX 3050 laptop GPU.

## Final Model Training

- Selected initial learning rate: 0.00001
- Maximum epochs: 50
- Completed epochs: 16
- Early stopping patience: 10
- Best checkpoint: Epoch 6
- Best validation mIoU: 62.67%
- Validation pixel accuracy: 82.67%

Training resumed from epoch 11 and stopped at
epoch 16 because validation mIoU did not improve.

The best checkpoint from epoch 6 was retained.

## Output Processing

The system produces five-class segmentation maps:

- Green: Vegetation
- Blue: Water
- Grey: Roads
- Red: Buildings
- Tan: Bare soil

Green-space percentage is calculated from vegetation pixels.
Impervious-surface percentage is calculated from road
and building pixels.

Pixels labelled 255 are ignored.

## Demonstration Results

| Coverage | Rural Sample | Urban Sample |
|---|---:|---:|
| Green space | 71.86% | 21.23% |
| Impervious surface | 0.36% | 75.74% |

These percentages are model predictions, not verified
ground measurements.

## Limitations

The model may misclassify dark surfaces, narrow roads
and buildings. Image padding can also be incorrectly
classified. Independent test evaluation is required.

## Deliverables

- grid_search.py
- analyze_results.py
- analyze_final.py
- utils/coverage.py
- utils/segmentation.py
- Training histories and performance graphs
- Rural and urban segmentation demonstrations
- Optimised best_model.pth (shared separately)

Use the --amp false training argument to reproduce
FP32 training with the updated training script.