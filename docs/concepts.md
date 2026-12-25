# CNNs and image classification

## Convolutions and pooling

A convolution applies a learned filter at many image positions. A feature map contains the responses of one filter. Early layers can respond to edges and colors. Later layers combine responses into more complex patterns. Pooling reduces spatial dimensions and can make small position changes less important.

The CIFAR model starts with pixel unshuffle, which rearranges each 2 by 2 patch into channels without discarding pixels. Three convolution blocks then learn features. Each block uses two convolutions, batch normalization, SiLU activations, a residual addition and max pooling. Global average pooling feeds a ten-class linear classifier. All weights start randomly.

## Architecture history

- LeNet uses convolution and pooling for early digit recognition.
- AlexNet demonstrated deep convolutional image classification at large scale.
- VGGNet stacks small convolution kernels.
- ResNet uses residual connections to help train deeper networks.
- Inception combines branches with different receptive fields.

## Classification and detection

Image classification predicts a label for an entire image. Object detection also predicts locations, often as bounding boxes. The leaf app performs image classification. Grad-CAM highlights regions that influenced a class score. It does not provide a verified disease location.

## Transfer learning

ResNet50 begins with ImageNet-trained features. The project trains a new five-class head, then unfreezes the last residual block for fine-tuning. Earlier blocks remain frozen. Validation accuracy selects the checkpoint. The test set is used for final reporting.

## Augmentation

Random resized crops, horizontal flips, rotations and zoom create varied training views. Validation and test images receive deterministic resizing and normalization. The baseline and augmented runs share the same split, seed, schedule and model initialization.

## Grad-CAM

Grad-CAM averages the gradient of a target class score over a convolutional feature map. The weighted sum of maps is rectified and normalized to produce a heatmap. A bright region indicates relative contribution for this model and input. It does not establish a causal explanation.
