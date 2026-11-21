# MathOptAI Hackathon -- Winter Grid School 2027

### Agenda

0. Homework: Install MathOptAI (with JuMP and IPOPT) and Pytorch. Train an MNIST
  classifier and run an adversarial example problem.
1. Brief introduction to MathOptAI (cover full/reduced/gray-box formulations
  and using `config` to change formulation of an activation function)
2. Hacking time! Experiment with different network architectures and activation
  functions on the MNIST example.
3. Demonstration: Adversarial attack on CANOS-PF model
4. Wrap-up: Common pitfalls and interesting research directions

## Preparation
Please follow the instructions below to install all dependencies needed for
this hackathon. **Run the corresponding script(s) for each section to make
sure your dependencies are installed correctly!**

### Install Python dependencies
We require the following Python dependencies:
1. Torch
2. TorchVision (only necessary for obtaining the MNIST data)

To install Python, turn on your computer. It is probably already installed.
Then follow the following instructions to install our dependencies:
1. Locate your Python executable. This is likely `python`, `python3`,
  or `python3.XX` depending on your OS and the Python version you would like to
  use. I will just refer to this executable as `python`.
2. Create a virtual environment for this package: `python -m venv env`
3. Activate the virtual environment:

| OS | Command |
| -  | -       |
| Windows (CMD) | `.\env\Scripts\activate.bat` |
| Windows (PowerShell) | `.\env\Scripts\Activate.ps1` |
| Mac/Linux | `source env/bin/activate` |

4. Pip-install dependencies: `pip install numpy torch torchvision`
5. Download the MNIST dataset of handwritten images:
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

### Install Julia dependencies
To install Julia, we recommend using [`juliaup`](https://github.com/julialang/juliaup).
This will make it easy to upgrade to new versions of Julia later.
We will install Julia dependencies in an environment specific to our MNIST experiments.
To do this, every time we run Julia, we will use the `--project=MNIST` argument.
After installing Julia, run the following with `julia --project=MNIST`.
```julia
import Pkg
Pkg.add("JuMP")
Pkg.add("MathOptInterface")
Pkg.add("Ipopt")
Pkg.add("CondaPkg")
Pkg.add("PythonCall")
Pkg.add("MathOptAI")

import CondaPkg
CondaPkg.add("numpy")
CondaPkg.add("pytorch")
```

You should now see Project.toml, Manifest.toml, and CondaPkg.toml
files in your MNIST directory.

> [!NOTE]
> We have installed CondaPkg and PythonCall in order to call Python from Julia.
> This creates a Conda environment to manage our Python dependencies that is independent
> of the Python environment we created earlier. This is usually convenient, but not
> strictly necessary. For example, if we are on an HPC system with a pre-installed Python
> we would like to use, we can set the environment variable `JULIA_CONDAPKG_BACKEND="Null"`
> to force Julia to use whatever Python is found on the executable path.

Now let's make sure our Python-from-Julia setup is working correctly.
For a basic test, run:
```
julia --project=MNIST MNIST/test-pythoncall.jl
```
This should print some basic version about our Python dependencies.
This script will also print some information about a neural network
saved to a `.pt` file if we provide it as a command-line argument:
```
julia --project=MNIST MNIST/test-pythoncall.jl MNIST/weights/mnist-tanh128nodes4layers.pt
```
This should print the numbers of inputs, outputs, and trained parameters in our
neural network:
```
N. inputs:             784
N. outputs:            10
N. trained parameters: 167818
```

Congratulations! You have just called Python from Julia. Now let's run a quick test
to make sure we have JuMP, IPOPT, and MathOptAI installed correctly. Run the following
to construct a small model using JuMP and MathOptAI and solve it using IPOPT:
```
julia --project=MNIST MNIST/test-JuMP.jl
```

Finally, let's put it all together and run a small test that embeds our neural network
from above into an optimization problem:
```
julia --project=MNIST MNIST/test-MathOptAI-PythonCall.jl
```

If you are curious, this is a solve that minimizes the magnitude
of inputs (finds the closest-to-blank image) that our NN recognizes
as a "1" with 70% confidence. But we will go over this in more detail
during the tutorial. For now, if you have successfully solved this optimization
problem, you have successfully setup your environment!

### Optional licensed dependencies

#### HSL linear solvers
IPOPT uses MUMPS as its default linear solver. However, you may be able to
achieve better performance using HSL linear solvers such as MA57 or MA86.
To do this, obtain an HSL license and download `HSL_jll.jl` from
[https://licences.stfc.ac.uk/products/Software/HSL/LibHSL](https://licences.stfc.ac.uk/products/Software/HSL/LibHSL).
Then run the following Julia code (with `--project=MNIST`) to install `HSL_jll`
in this project.
```
import Pkg
Pkg.develop(path = "/full/path/to/HSL_jll.jl")
```

#### MINLP solvers
Even though neural networks with ReLU activation functions are MIP-representable,
we have chosen to use the NLP solver IPOPT because (a) many of our neural networks
will have SoftMax as the last layer and (b) we would like to use a "grey box"
formulation, where Pytorch is used for function and derivative evaluations.
However, if you would like to compare local and global optimization with compatible
formulations, you can install MINLP solvers by running the following Julia
code:
```
import Pkg
Pkg.add("SCIP")
Pkg.add("Gurobi")
```

### Directory structure
```
.
├── CANOS
└── MNIST
```
