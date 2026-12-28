# Face Mask Detection

Detects every face in a photo and labels it **Mask** or **No mask**, with a Gradio web app for uploads and webcam captures.

![Demo](assets/demo.png)

## How it works

```
Photo → YuNet face detector → crop each face → EfficientNet-B0 → Mask / No mask
```

## Features

- Handles more than one face per photo
- Upload an image or use a webcam snapshot
- Draws a labelled box with the model score for each face
- Reports a face, mask and no-mask count

## Quick start

1. Open `face_mask_detection_colab.ipynb` in [Google Colab](https://colab.research.google.com).
2. Select Runtime → Change runtime type → **T4 GPU**.
3. Select Runtime → **Run all** and allow Google Drive access.
4. Open the Gradio link printed by the last cell.

## Training

| Setting | Value |
|---|---|
| Dataset | [Face Mask Dataset](https://www.kaggle.com/datasets/omkargurav/face-mask-dataset) |
| Split | 70% train, 10% validation, 20% test (stratified) |
| Model | EfficientNet-B0, ImageNet pretrained |
| Epochs | 5 |
| Batch size | 64 |
| Optimizer | AdamW with one-cycle schedule |
| Loss | Cross-entropy with label smoothing 0.05 |
| Augmentation | crop, flip, rotation, colour jitter, grayscale |

The dataset downloads automatically and is not included in this repository.

## Results

### Accuracy and loss
![Accuracy and loss](assets/accuracy_loss.png)

### Confusion matrix (test set)
![Confusion matrix](assets/confusion_matrix.png)

## Limitations

- Incorrectly worn masks (for example below the nose) are not a separate class.
- Small, blurred, turned or covered faces may be missed or misclassified.
- A hand or scarf over the mouth may be mistaken for a mask.
- Scores are not calibrated probabilities.
- A high test score on this dataset does not guarantee the same accuracy on live cameras.

## Tech stack

Python, PyTorch, timm, OpenCV, scikit-learn, Gradio
