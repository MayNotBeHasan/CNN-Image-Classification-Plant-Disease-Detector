# Week 2 assignment report

## 1. Synthetic binary classification

The experiment uses 1,500 noisy two-moon samples generated with seed 42. A stratified 70/15/15 split separates training, validation and testing. A linear classifier and two-layer ReLU networks are trained with Adam for 150 full-batch updates using cross-entropy. The hidden width and learning rate vary across the nonlinear runs.

The linear model can draw only a straight boundary. A nonlinear hidden layer can bend the decision boundary around the two curved groups. The plots show validation points and the learned boundaries.

ReLU applies a nonlinearity to each hidden activation. Cross-entropy penalizes low probability assigned to the true class. A model with insufficient capacity can underfit both training and validation data. A model that memorizes training examples can overfit, producing a larger gap between training and validation performance. Validation results guide model selection while the test split remains reserved for the final estimate.

![Decision boundaries](../artifacts/moons-boundaries.png)

Validation results and binary precision and recall are recorded in [moons-results.json](../artifacts/moons-results.json). The highest validation accuracy selects the final model, with ties resolved by the first configuration in the experiment. The selected model is evaluated once on the held-out test partition.

The 16-unit network at learning rate 0.1 and the 64-unit network at learning rate 0.01 tied on validation accuracy. The smaller network was selected by the stated tie rule. Its nonlinear boundary can follow the curved groups more closely than the linear boundary. One split and one seed cannot establish that this setting is universally best.


### Measured validation results

| Model | Hidden units | Learning rate | Accuracy | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| linear | 0 | 0.01 | 88.44% | 89.91% | 86.73% |
| mlp16-lr001 | 16 | 0.01 | 94.22% | 94.64% | 93.81% |
| mlp16-lr010 | 16 | 0.1 | 97.33% | 97.35% | 97.35% |
| mlp64-lr001 | 64 | 0.01 | 97.33% | 97.35% | 97.35% |
| mlp64-lr010 | 64 | 0.1 | 96.89% | 96.49% | 97.35% |

Selected mlp16-lr010 achieved 98.67% held-out test accuracy.

Accuracy is the proportion of correct predictions. Precision is the fraction of predicted positives that are actually positive. Recall is the fraction of actual positives identified. The confusion matrix records actual classes in rows and predicted classes in columns.

## 2. Fully connected MNIST classifier

MNIST consists of 28 by 28 grayscale handwritten digits. Pixels are scaled to the interval from zero to one and flattened into 784 inputs. The network has hidden layers of 128 and 64 ReLU units followed by ten output logits. Adam optimizes cross-entropy for 12 epochs. The training set is split into 55,000 training and 5,000 validation images. The original 10,000 test images remain held out.

Actual test accuracy was **97.62%**, macro precision 97.62% and macro recall 97.59%. The model misclassified 238 of 10,000 test images.

![MNIST confusion matrix](../artifacts/mnist-confusion.png)

![Incorrect MNIST predictions](../artifacts/mnist-errors.png)

The eight displayed mistakes were sampled reproducibly from the actual test errors. For example, test image 9839 is a 2 predicted as 3, and image 5734 is a 3 predicted as 2. Their curved strokes can make the distinction difficult. Image 7945 is a 2 predicted as 6, image 3422 is a 6 predicted as 0, and image 3474 is a 2 predicted as 1. The images illustrate visually ambiguous strokes, although they do not establish why the model made each error. All displayed indices and predictions are in [mnist-errors.json](../artifacts/mnist-errors.json).

## 3. CIFAR-10 CNN

The model is initialized randomly and trained on ten classes. Pixel unshuffle rearranges each 2 by 2 patch into channels. Three convolution blocks learn increasingly complex features using batch normalization, SiLU, residual additions and max pooling. Global average pooling feeds a linear classifier.

The official training set is split by class into 45,000 training and 5,000 validation images. The official 10,000-image test set is evaluated with the checkpoint having the highest validation accuracy. Training uses SGD with Nesterov momentum, weight decay, label smoothing, a cosine learning rate schedule, random crops, horizontal flips and cutout. The default run lasts 100 epochs.

![CIFAR learning curves](../artifacts/cifar-learning-curves.png)

The best validation accuracy was **88.54%**. Held-out test accuracy was **88.59%**, with loss 0.3687. This met the 85% target.

The recorded test accuracy and loss are in [cifar-test.json](../artifacts/cifar-test.json). The assignment target is 85% test accuracy. The complete epoch history is in [cifar-history.json](../artifacts/cifar-history.json).

## 4. Transfer learning and augmentation

ResNet50 starts with ImageNet weights. A new five-class output layer is trained first. The final residual block is then unfrozen for fine-tuning. The five tomato classes are Bacterial Spot, Early Blight, Healthy, Late Blight and Leaf Mold. A reproducible stratified split is used after removing exact duplicate image bytes. The experiments share the split, initial seed and training schedule.

The baseline uses deterministic resizing. The augmented run adds random resized crops, horizontal flips, rotations and zoom. Validation selects the best checkpoint for each run. The measured difference is reported in [plant-results.json](../artifacts/plant-results.json). The test set is never augmented. An improvement is not guaranteed from a single run.

### Measured transfer-learning results

| Training | Best validation accuracy | Test accuracy |
|---|---:|---:|
| baseline | 90.93% | 89.07% |
| augmented | 88.27% | 87.20% |

Augmentation changed test accuracy by -1.87 percentage points. The distributed half-precision checkpoint was reloaded and evaluated at 87.20%. The table uses the full-precision training checkpoints.

![Plant learning curves](../artifacts/plant-learning-curves.png)

## 5. Model interpretation

![Learned filters](../artifacts/cifar-filters.png)

![Feature maps](../artifacts/cifar-feature-maps.png)

![CIFAR Grad-CAM](../artifacts/cifar-gradcam.png)

![Plant Grad-CAM](../artifacts/plant-gradcam.png)

Filters are displayed after normalization per filter. Feature maps show individual channel responses. Grad-CAM uses gradients of a class score to weight convolutional maps. The heatmap is a qualitative indication of model sensitivity and does not establish a verified disease location.

## 6. Limitations

The tomato images are from a controlled dataset. Related leaves may appear in different splits even after exact-byte deduplication. Results may overestimate performance on new farms or devices. The model cannot identify classes outside its five labels. Scores are uncalibrated and should not be used as a diagnosis. See the README for data sources and reproduction instructions.
