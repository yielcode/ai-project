# DeepLabV3+ for Satellite Image Semantic Segmentation

**Member 3 – Kuggan**  
**AI Project – Satellite Image Semantic Segmentation**

## 1. Project Overview

This project implements DeepLabV3+ with a ResNet-34 encoder for semantic segmentation of satellite images.

The model classifies satellite image pixels into five land-cover categories: vegetation, water, roads, buildings and bare soil.

The implementation covers model development, training, evaluation and comparison against the U-Net model developed by Member 2.

## 2. Model Architecture

- **Architecture:** DeepLabV3+
- **Encoder:** ResNet-34
- **Encoder weights:** ImageNet pretrained
- **Input channels:** 3 (RGB)
- **Output classes:** 5
- **Input image size:** 512 × 512 pixels
- **Number of parameters:** 22,438,485

### Land-cover Classes

| Class ID | Class Name |
|---|---|
| 0 | Vegetation |
| 1 | Water |
| 2 | Roads |
| 3 | Buildings |
| 4 | Bare soil |
| 255 | Ignore index (excluded from evaluation) |

## 3. Dataset

The project uses the prepared satellite image dataset provided by Member 1.

| Dataset split | Number of images |
|---|---:|
| Training | 11,568 |
| Validation | 2,476 |
| Testing | 2,485 |
| **Total** | **16,529** |

- Image dimensions: 512 × 512 pixels.
- Input images are normalised using ImageNet mean and standard deviation.
- Ignore index 255 is excluded from loss and evaluation calculations.

The original dataset is maintained separately and is not included in this repository.

## 4. Training Configuration

The DeepLabV3+ model was trained using the following configuration:

| Parameter | Configuration |
|---|---|
| Epochs | 50 |
| Batch size | 4 |
| Learning rate | 0.0001 |
| Optimiser | Adam |
| Loss function | Cross-Entropy + Dice Loss |
| Early stopping patience | 10 |
| Random seed | 42 |
| Encoder | ResNet-34 |
| Encoder initialisation | ImageNet pretrained |

The best checkpoint was obtained at epoch 49, with a validation mIoU of 84.32%.

## 5. Model Evaluation

The trained model was evaluated using the complete test dataset of 2,485 images.

### Overall Test Results

| Evaluation Metric | Result |
|---|---:|
| Test mIoU | **84.99%** |
| Pixel Accuracy | **94.27%** |
| Macro Precision | **91.71%** |
| Macro Recall | **91.61%** |
| Macro F1-score | **91.65%** |

### Per-Class IoU

| Land-cover Class | IoU |
|---|---:|
| Vegetation | 92.43% |
| Water | 85.08% |
| Roads | 87.25% |
| Buildings | 91.22% |
| Bare soil | 68.96% |

Bare soil recorded the lowest IoU, indicating that this class remains more challenging for the model to segment accurately.

Detailed evaluation results are available in `evaluation/results/`.

## 6. Comparison with U-Net

DeepLabV3+ was compared against the U-Net model developed by Member 2 (Syafiq).

Both models were evaluated using the same test dataset and evaluation methodology.

### Overall Performance Comparison

| Metric | U-Net | DeepLabV3+ |
|---|---:|---:|
| Test mIoU | 83.91% | **84.99%** |
| Pixel Accuracy | 93.78% | **94.27%** |
| Macro Precision | 90.77% | **91.71%** |
| Macro Recall | 91.28% | **91.61%** |
| Macro F1-score | 90.96% | **91.65%** |

DeepLabV3+ achieved higher results across all five overall evaluation metrics.

### Visual Comparison

Ten selected test images were used to illustrate the segmentation outputs of both models.

The comparison includes:
- Original satellite images.
- Ground-truth segmentation masks.
- U-Net predictions.
- DeepLabV3+ predictions.
- Individual sample mIoU scores.

These ten images are illustrative examples. The overall performance conclusion is based on the complete test-set evaluation, not only the selected samples.

Comparison graphs and prediction examples are available in `comparison/`.

## 7. Project Folder Structure

```text
Member3_DeepLabV3Plus/
│
├── comparison/
│   ├── graphs/
│   ├── predictions/
│   ├── unet/
│   └── per_sample_iou_comparison.csv
│
├── evaluation/
│   ├── graphs/
│   ├── predictions/
│   └── results/
│
├── models/
│   ├── deeplabv3plus.py
│   └── inference.py
│
├── runs/
│   └── deeplabv3plus/
│       ├── best_model.pth
│       ├── last_model.pth
│       ├── config.json
│       ├── history.csv
│       └── history.json
│
├── training/
│   ├── loss.py
│   └── train_deeplab.py
│
└── README.md
```

## 8. Model Integration for Streamlit Dashboard

The trained DeepLabV3+ model can be integrated into the Streamlit dashboard using the inference functions provided in `models/`.

### Important: Which Checkpoint to Use

**Use `best_model.pth` for dashboard inference.**

Location:

```text
runs/deeplabv3plus/best_model.pth
```

This checkpoint contains the model weights from epoch 49, which achieved the highest validation mIoU of 84.32%.

`last_model.pth` is the final training checkpoint from epoch 50. It is retained for training resumption and backup purposes and is not the recommended checkpoint for dashboard inference.

### Loading the Model

```python
from models.inference import load_model, predict_image

WEIGHTS_PATH = "runs/deeplabv3plus/best_model.pth"

model = load_model(WEIGHTS_PATH)
```

### Generating a Prediction

```python
prediction = predict_image(
    model,
    uploaded_image
)
```

The `predict_image()` function accepts:
- An image file path.
- A PIL image.
- An RGB NumPy array.

It returns a NumPy segmentation mask with dimensions 512 × 512. Each pixel contains a predicted class ID from 0 to 4.

### Class Mapping

```python
CLASS_NAMES = [
    "vegetation",
    "water",
    "roads",
    "buildings",
    "bare_soil"
]
```

**Note:** The inference function resizes input images to 512 × 512 pixels. The dashboard should resize the predicted mask back to the original image dimensions when displaying results at the original resolution.

## 9. Dependencies

The implementation uses:

- Python
- PyTorch
- Torchvision
- Segmentation Models PyTorch (SMP)
- NumPy
- Pandas
- Matplotlib
- Pillow

The training and evaluation work was conducted using Google Colab with GPU acceleration.

## 10. Notes

- The original dataset is maintained separately and is not included in this project folder.
- The trained `best_model.pth` checkpoint is required for inference.
- The training history and evaluation files are retained for experiment documentation.
- The U-Net checkpoint belongs to the Member 2 implementation and should only be redistributed with the owner's agreement.

---

**Project:** Satellite Image Semantic Segmentation  
**Module:** DeepLabV3+ with ResNet-34  
**Member:** 3 – Kuggan
