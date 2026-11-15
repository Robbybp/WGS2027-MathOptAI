from torchvision import datasets
import os

DIR = os.path.dirname(__file__)
datasets.MNIST(root=DIR, download=True)
