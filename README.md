# CNN Image Classification and Plant Disease Detector

Deep Learning Week 2 coursework covering neural network experiments, CIFAR-10 image classification, transfer learning and a Flask application for tomato leaf classification.

## Objectives

- Compare linear and nonlinear classifiers on synthetic data and evaluate a fully connected MNIST model.
- Train a convolutional neural network from random initialization on CIFAR-10.
- Fine-tune ImageNet-pretrained ResNet50 on five tomato leaf classes and compare augmentation with a baseline.
- Inspect filters, feature maps and Grad-CAM visualizations, then serve predictions through a local Flask interface.

## Setup on Windows

Install Python 3.13 and Git, then open PowerShell in the cloned repository. Python 3.11 or 3.12 can also be used if compatible wheels are available for your platform.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

For a different installed Python version, replace `-3.13` with its version. Training downloads several hundred MB of public data and pretrained weights. CPU training can take considerable time and disk space. The scripts use CPU by default.

## Run the application

```powershell
.\.venv\Scripts\python.exe -m cnn_lab.app
```

Open http://127.0.0.1:5000 in your browser. Choose a tomato leaf image and select **Classify image**. The app displays the most likely supported class, its softmax score, class scores and a Grad-CAM overlay. The ImageNet backbone downloads on first use if it is not cached. Stop the server with Ctrl+C.

## Explore the notebooks

```powershell
.\.venv\Scripts\python.exe -m notebook
```

Open the notebooks in `notebooks/` in numeric order. Run cells from top to bottom. The notebooks load the included trained checkpoints and recorded results. Dataset files download on demand for examples that require them. Select the environment's Python kernel if prompted.

## Reproduce the experiments

Run these commands from the repository root. Training overwrites the corresponding generated artifacts. CIFAR training resumes from `.cache/cifar-resume.pt` when present. Use `--fresh` to start over.

```powershell
.\.venv\Scripts\python.exe -m cnn_lab.classification
.\.venv\Scripts\python.exe -m cnn_lab.cifar
.\.venv\Scripts\python.exe -m cnn_lab.plants
.\.venv\Scripts\python.exe -m scripts.visualize_models
.\.venv\Scripts\python.exe -m scripts.plot_training
```

The default CIFAR run uses 100 epochs. For a quick smoke run use `-m cnn_lab.cifar --epochs 2 --fresh`. This will replace the saved CIFAR checkpoint and results with a short run. Preserve the included artifacts first if you want to keep the original experiment.

## Project structure

```text
cnn_lab/             Model definitions, training, data loading and Flask app
  templates/         Flask HTML interface
notebooks/           Executed coursework notebooks
scripts/             Plotting and visualization scripts
tests/               Automated smoke tests
docs/                Assignment report and conceptual notes
artifacts/           Trained weights, recorded metrics and figures
requirements.txt     Python dependencies
```

## Results

| Experiment | Held-out accuracy |
|---|---:|
| Synthetic two-moon selected model | 98.67% |
| MNIST fully connected | 97.62% |
| CIFAR-10 CNN | 88.59% |
| Tomato ResNet50 baseline | 89.07% |
| Tomato ResNet50 augmented | 87.20% |

CIFAR-10 met the 85% target. Tomato augmentation changed test accuracy by -1.87 percentage points. The distributed plant checkpoint scored 87.20% after reloading.


See [the assignment report](docs/assignment-report.md) for measured results, comparisons and error analysis. Machine-readable metrics and figures are in `artifacts/`. The report distinguishes validation selection from held-out test evaluation.

## Data and model sources

- [CIFAR-10 dataset](https://huggingface.co/datasets/uoft-cs/cifar10), originally collected by the University of Toronto.
- [Tomato leaf dataset](https://huggingface.co/datasets/Project-AgML/tomato_leaf_disease), a PlantVillage-derived collection. See the dataset card for provenance and terms.
- [MNIST](http://yann.lecun.com/exdb/mnist/), downloaded from the Keras public dataset mirror.
- [Torchvision ResNet50](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html), ImageNet V2 weights. The included checkpoint stores the fine-tuned final residual block and classifier. The base weights download from PyTorch.

Raw datasets and downloaded base weights are excluded from Git. Dataset rights remain with their respective owners.

## Limitations

The leaf model supports five tomato classes only. It can confidently misclassify unrelated plants, unseen diseases and field photographs. The dataset contains controlled images and may contain related or near-duplicate leaves across splits. Exact duplicate image bytes were removed before splitting, but related images were not grouped. The model is an educational demonstration and is unsuitable for agricultural diagnosis without external validation. Softmax scores are uncalibrated. Grad-CAM is a qualitative visualization, not proof of a disease location. Results use one random seed and may vary across hardware and library versions. The local Flask development server is intended for coursework use.
