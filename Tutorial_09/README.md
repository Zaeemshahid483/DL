# Tutorial 9 – Object Detection using SSD & YOLO

## Objective
Understand the backbones, detection heads and prediction layers of the two main single-stage object detectors, SSD (Single Shot MultiBox Detector) and YOLO (You Only Look Once), implement both from scratch, and compare them with pretrained versions on a self-labelled dataset.

- **SSD** attaches prediction heads to feature maps of several sizes. Each cell of each map predicts 6 boxes with different aspect ratios (anchor boxes), so large feature maps find small objects and small feature maps find large ones.
- **YOLO** divides the image into an S×S grid. Each grid cell predicts a few boxes, each with 4 coordinates, 1 confidence score and one probability per class.

The tutorial was given in TensorFlow/Keras and has been implemented here in **PyTorch**.

## Files
| File | Description |
|---|---|
| `Tutorial_9.py` | Complete code, split into numbered blocks |
| `Tutorial_9_Colab.ipynb` | The same blocks as a Colab notebook |

## Tutorial Steps
**SSD (Blocks 2–5):** a 3-layer backbone turns a 300×300 image into a 75×75×128 feature map. Prediction heads are attached at 3 scales (75×75, 38×38 and 19×19), with a stride-2 convolution between them. With 6 boxes per cell, the model predicts **44,580 boxes**, giving outputs of shape (1, 44580, 21) for 21 classes and (1, 44580, 4) for the boxes, the same as the Keras version.

**YOLO (Blocks 6–9):** a 5-layer backbone turns a 416×416 image into a 13×13×512 feature map. A 1×1 convolution predicts 3 boxes per grid cell, giving an output of shape (1, 13, 13, 3, 25): 4 coordinates + 1 confidence + 20 class scores (Pascal VOC) for each box.

## Tasks
Both tasks use the same 150 road sign images as Tutorial 8 (crosswalk, speedlimit, stop, trafficlight), with the **same 119/30 train/test split**, so the results can be compared with the Faster R-CNN from Tutorial 8. All models are tested with the same IoU, precision, recall and mAP functions.

**Task 1 – Train and test the models from scratch, and improve them by adding and removing layers:** The tutorial's models only produce raw outputs, so the parts needed for training were added:
- **SSD:** anchor boxes at 5 aspect ratios plus one extra square box per cell; matching of anchors to labelled boxes (IoU ≥ 0.5); a loss made of smooth L1 for the boxes and cross-entropy for the classes with hard negative mining; and non-maximum suppression for the final detections.
- **YOLO:** 3 anchor sizes found by k-means clustering of the training boxes; assignment of each object to the grid cell containing its centre; a loss for box position, size, confidence and class; and non-maximum suppression.

Both tutorial models were then improved:
- **Improved SSD:** batch normalization, 2 extra convolution layers in the backbone, and a 4th prediction scale (10×10) for large signs.
- **Improved YOLO (Darknet style):** batch normalization and LeakyReLU, extra 1×1 and 3×3 convolution layers, and the last max-pooling layer removed, so the grid is 26×26 instead of 13×13, which helps with small signs.

**Task 2 – Train and test one pretrained SSD and one pretrained YOLO:**
- **SSD300 (VGG16 backbone)** from `torchvision`, pretrained on COCO, with a new classification head for the four road sign classes.
- **YOLOv8n** from Ultralytics, pretrained on COCO, trained on the same images written in YOLO format.

## How to Run
In Google Colab, select **Runtime → Change runtime type → T4 GPU**, upload `Tutorial_9_Colab.ipynb` (File → Upload notebook) and run the cells in order. Block 11 asks for the zip of labelled images (images with the boxes drawn on them, or images with Pascal VOC `.xml` / YOLO `.txt` label files). Block 20 installs the `ultralytics` package.

## Requirements
Python 3, PyTorch, torchvision, Ultralytics, OpenCV, NumPy, Matplotlib, Pillow, PyYAML (all preinstalled in Google Colab except Ultralytics, which the notebook installs)
