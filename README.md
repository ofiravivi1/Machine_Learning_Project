# 👕 Fashion MNIST: Neural Network from Scratch

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

A neural network that recognizes clothing items in 28×28 grayscale images.
The forward pass, backpropagation, gradient descent and evaluation metrics are all written by hand in **NumPy**, with no TensorFlow, PyTorch or scikit-learn.

[![Demo: the network classifying clothing images and a drawing](assets/demo.gif)](https://github.com/ofiravivi1/Machine_Learning_Project/blob/main/demo/demo.mp4)

*Click the animation to watch the [full-quality video](https://github.com/ofiravivi1/Machine_Learning_Project/blob/main/demo/demo.mp4).*

## Results

| Metric (10,000 test images) | Score |
|---|---|
| Accuracy | **88.45%** |
| Macro F1 | **0.8840** |

The weights are initialized randomly without a fixed seed, so results vary slightly between runs.

**Strongest and weakest classes:** the model recognizes about 98% of trousers, 97% of ankle boots and 96% of bags. Shirts are the hardest at about 68%, because at this resolution they look very similar to T-shirts, pullovers and coats.

**What made the difference:** the first version updated the weights once per epoch (full-batch) and reached about 76% accuracy. Switching to mini-batches raised it to about 88%.

![Sample predictions on the test set](assets/predictions.png)

## How it works

```mermaid
flowchart LR
    A["Input<br/>784 pixels"] --> B["Hidden layer<br/>64 neurons, ReLU"]
    B --> C["Output layer<br/>10 classes, Softmax"]
    C --> D["Predicted item"]
```

1. **Preprocessing:** pixels are scaled to 0–1 and labels are one-hot encoded.
2. **Training:** mini-batch gradient descent (batches of 128, 20 epochs), with He weight initialization.
3. **Tuning:** a grid search over learning rate and hidden layer size, scored with 5-fold cross-validation.
4. **Evaluation:** accuracy and a hand-written macro F1 score on the test set.

### Grid search

| Learning rate | Hidden size | Average macro F1 |
|---|---|---|
| **0.10** | **64** | **0.856** |
| 0.10 | 32 | 0.851 |
| 0.05 | 64 | 0.843 |
| 0.05 | 32 | 0.839 |

These runs used 5 epochs per fold. The final model was trained for 20 epochs on the full training set.

## Getting started

**1. Clone the repository and install the dependencies**

```bash
git clone https://github.com/ofiravivi1/Machine_Learning_Project.git
cd Machine_Learning_Project
pip install -r requirements.txt
```

**2. Download the data**

The CSV files are too large for the repository. Download them from [Fashion MNIST on Kaggle](https://www.kaggle.com/datasets/zalando-research/fashionmnist) and place them here:

```text
fashion mnist/
├── fashion-mnist_train.csv
└── fashion-mnist_test.csv
```

**3. Run the notebook**

Open `Fashion_MNIST.ipynb` in VS Code or Jupyter and run the cells in order. The grid search trains 20 models, so it is by far the slowest step.

## Project structure

```text
├── Fashion_MNIST.ipynb   # The full project: data, model, training, evaluation
├── fashion mnist/        # Dataset folder (add the CSV files here)
├── demo/                 # Interactive browser demo (open index.html) and video
├── assets/               # Images used in this README
├── requirements.txt      # Dependencies for pip
└── pyproject.toml        # Project configuration for uv
```

## Classes

| 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| T-shirt/top | Trouser | Pullover | Dress | Coat | Sandal | Shirt | Sneaker | Bag | Ankle boot |

## Possible improvements

- A wider grid search, including batch size and number of epochs
- A convolutional network (CNN), which is better suited to images

## Credits

Built as a team project for a machine learning course by Ofir Avivi and Matan A. 

Dataset: [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) by Zalando Research.
