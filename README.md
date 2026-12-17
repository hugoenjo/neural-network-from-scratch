# Neural Network from Scratch

[![Tests](https://github.com/hugoenjo/neural-network-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/hugoenjo/neural-network-from-scratch/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.13-blue)

A small neural-network library written **from scratch in NumPy** — no PyTorch, no TensorFlow — and trained to recognize handwritten digits. Forward pass, backpropagation, weight initialization, regularization and three optimizers are all implemented by hand, and the gradients are **verified numerically** against finite differences.

> **En resumen:** red neuronal en NumPy, sin PyTorch ni TensorFlow. Backpropagation, optimizadores SGD, Momentum y Adam implementados a mano, y gradientes verificados contra diferencias finitas. **96,9 %** de precisión en dígitos manuscritos, frente al 95,6 % de una regresión logística. **28 tests** en GitHub Actions.

## Results

Dataset: scikit-learn's handwritten *digits* (1,797 images, 8×8 pixels, 10 classes), split into 1,077 train / 360 validation / 360 test images. Every configuration is chosen **on validation only**; the test set is used once, at the end.

| Model | Test accuracy |
|---|---|
| **MLP from scratch** (64 → 128 ReLU → 10, Adam, L2 = 1e-4) | **96.9 %** (11 errors / 360) |
| Logistic regression baseline (scikit-learn) | 95.6 % |

The selected network has 9,610 parameters and trains in about 3 seconds on a laptop CPU.

**Optimizer comparison** (same network, 60 epochs):

![Optimizer comparison](results/figures/optimizer_comparison.png)

Momentum drives the training loss down fastest. Adam with its default learning rate (0.001) converges more slowly here, but it still came out best once the hidden size and L2 strength were tuned.

| Confusion matrix (test set) | |
|---|---|
| ![Confusion matrix](results/figures/confusion_matrix.png) | The most common mistakes are **8 → 1** (3 times) and **1 → 8** (2 times): at 8×8 pixels, a thin 8 and a 1 with a base can look very similar. |

Misclassified test digits:

![Misclassified digits](results/figures/misclassified.png)

*All numbers come from `python -m neural_network.train` with `seed=42`; they are saved in [`results/metrics.json`](results/metrics.json).*

### An honest note on the numbers

With 360 validation images, one image is worth 0.28 percentage points, so most of the configurations in the search (95.8 %–98.1 %) are within noise of each other. The clear takeaways are that **a hidden layer beats the linear baseline** and that **all three optimizers work**; the exact ranking between similar configurations would need repeated runs with different seeds to be trusted.

## What is implemented

| Component | File | Details |
|---|---|---|
| Dense layer | `layers.py` | `z = xW + b`, backward pass for `dW`, `db`, `dx`; He and Xavier initialization |
| Activations | `activations.py` | ReLU, sigmoid (overflow-safe), tanh, numerically stable softmax |
| Losses | `losses.py` | Softmax + cross-entropy (combined gradient `p − y`), MSE |
| Optimizers | `optimizers.py` | SGD, SGD with momentum, Adam with bias correction |
| Network | `network.py` | Multilayer perceptron, mini-batch training, L2 weight decay, training history |
| Gradient check | `gradient_check.py` | Compares backprop to central finite differences |
| Experiment | `train.py`, `plots.py` | Optimizer comparison, hyperparameter search, test evaluation, figures |

scikit-learn is used **only** to load and split the dataset and for the baseline comparison.

## How backpropagation works here

For one hidden layer, the forward pass is:

```text
z1 = x W1 + b1        a1 = ReLU(z1)
z2 = a1 W2 + b2       p  = softmax(z2)       L = −mean(sum(y · log p))
```

The backward pass applies the chain rule from the loss back to the input:

```text
dL/dz2 = (p − y) / batch
dL/dW2 = a1ᵀ · dL/dz2          dL/db2 = sum(dL/dz2)
dL/da1 = dL/dz2 · W2ᵀ
dL/dz1 = dL/da1 ⊙ (z1 > 0)
dL/dW1 = xᵀ · dL/dz1           dL/db1 = sum(dL/dz1)
```

Each layer class implements exactly one of these steps in its `backward` method, so a network of any depth is just the layers run in reverse.

## Testing

28 unit tests, run on every push with GitHub Actions:

- **Gradient checks:** analytic gradients match numerical ones (relative error < 1e-6) for ReLU, tanh and sigmoid networks, with and without L2.
- **Learning:** the network solves XOR (impossible without a hidden layer) and reaches > 95 % validation accuracy on digits.
- **Components:** activations, losses, initialization, each optimizer on a convex function, metrics, data splits.
- **Reproducibility:** the same seed gives exactly the same training run.

## Run it

```bash
git clone https://github.com/hugoenjo/neural-network-from-scratch.git
cd neural-network-from-scratch
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Train and regenerate all results and figures:

```bash
PYTHONPATH=src python -m neural_network.train
```

Run the tests:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

On Windows PowerShell, run `$env:PYTHONPATH = "src"` first and drop the `PYTHONPATH=src` prefix.

Use the library directly:

```python
from neural_network import MLP, Adam
from neural_network.data import load_splits, one_hot

splits = load_splits()
x_train, y_train = splits["train"]
model = MLP([64, 128, 10], activation="relu", l2=1e-4, seed=42)
model.fit(x_train, one_hot(y_train), Adam(lr=0.001), epochs=60)
print(model.predict(splits["test"][0][:10]))
```

## Project structure

```text
neural-network-from-scratch/
├── src/neural_network/
│   ├── activations.py
│   ├── layers.py
│   ├── losses.py
│   ├── optimizers.py
│   ├── network.py
│   ├── gradient_check.py
│   ├── metrics.py
│   ├── data.py
│   ├── plots.py
│   └── train.py
├── tests/
├── results/
│   ├── metrics.json
│   └── figures/
└── requirements.txt
```

## Qué aprendí

Lo más difícil fue hacer que el backpropagation coincidiera con los gradientes numéricos: un signo mal puesto o un `batch` mal dividido solo se nota en el resultado final, así que construí la comprobación de gradientes antes de entrenar nada. También aprendí que, con 360 imágenes de validación, muchas diferencias entre configuraciones son ruido, y que es más honesto decirlo que buscar el número más alto.

## Limitations and next steps

- Only fully connected layers: a convolutional layer would use the 2-D structure of the images.
- The digits images are tiny (8×8); the next step is the full 28×28 MNIST dataset.
- No early stopping or learning-rate schedules yet.

## Author

**Hugo Enjo** · [GitHub profile](https://github.com/hugoenjo)
