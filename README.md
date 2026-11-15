# MathOptAI Hackathon -- Winter Grid School 2027

### Agenda

0. Homework: Install MathOptAI (with JuMP and Ipopt) and Pytorch. Train an MNIST
  classifier and run an adversarial example problem.
1. Brief introduction to MathOptAI (cover full/reduced/gray-box formulations
  and using `config` to change formulation of an activation function)
2. Demonstration: Adversarial attack on CANOS-PF model
3. Hacking time! Experiment with different network architectures and activation
  functions on the MNIST example.
4. Wrap-up: Common pitfalls and interesting research directions

## Preparation
Please follow the instructions below to install all dependencies needed for
this hackathon. **Run the corresponding script(s) for each section to make
sure your dependencies are installed correctly!**

### Install Python dependencies
We require the following Python dependencies:
1. NumPy
2. Torch
3. TorchVision (only necessary for obtaining the MNIST data)

To install Python, turn on your computer. It is probably already installed.
Then follow the following instructions to install our dependencies:
1. Locate your Python executable. This is likely `python`, `python3`,
  or `python3.XX` depending on your OS and the Python version you would like to
  use. I will just refer to this executable as `python`.
1. Create a virtual environment for this package: `python -m venv env`
2. Activate the virtual environment:

| OS | Command |
| -  | -       |
| Windows (CMD) | `.\env\Scripts\activate.bat` |
| Windows (PowerShell) | `.\env\Scripts\Activate.ps1` |
| Mac/Linux | `source env/bin/activate` |

3. Pip-install dependencies: `pip install numpy torch torchvision`
4. Download the MNIST dataset of handwritten images:
  `python MNIST/download_mnist.py`. This downloads the dataset into
  an `MNIST` directory inside our existing `MNIST` directory.

> [!NOTE]
> Sometimes the sites that host the MNIST data go down temporarily.
> If this download step fails, please open an issue and I will distribute the
> data in some other way.

You should now have all necessary Python dependencies installed.
You should have a directory structure something like this:
```
.
├── env
├── LICENSE
├── MNIST
│   ├── download_mnist.py
│   ├── MNIST
│   ├── train_mnist.py
│   └── tutorial.jl
└── README.md
```

Now that all Python dependencies are installed, let's train a quick classifier
for MNIST digits to make sure everything is working.
To do this, run:
```
python MNIST/train_mnist.py
```
This will train a dense, fully-connected multi-layer perceptron
neural network with 4 hidden layers, 128 neurons per hidden layer, and Tanh
activation functions to classify the MNIST images as digits 0-9.
The script will save the Python/Torch object for the trained neural
network in a `.pt` file in the `MNIST/weights` subdirectory.
You should now have the following file:
```
.
└── MNIST
    └── weights
        └── mnist-tanh128nodes4layers.pt
```

### Directory structure
```
.
├── CANOS
└── MNIST
```
