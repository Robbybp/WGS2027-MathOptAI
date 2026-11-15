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
1. Create a virtual environment for this package: `python3.14 -m venv env`
2. Activate the virtual environment:

| OS | Command |
| -  | -       |
| Windows | `.\env\Scripts\Activate.ps1` |
| Mac/Linux | `source env/bin/activate` |

3. Pip-install dependencies: `pip install numpy torch torchvision`

### Directory structure
```
.
├── CANOS
└── MNIST
```
