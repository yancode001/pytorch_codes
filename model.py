import torch
import torch.nn as nn
import torch.nn.functional as F

import pdb

class NeuralNetwork(nn.Module):
    def __init__(self, d_in=10, d_hidden=32, d_out=2):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)

    def forward(self, x):                
        x = F.gelu(self.fc1(x))
        x = self.fc2(x)
        return x

class BigNeuralNetwork(nn.Module):
    def __init__(self, d_in=10, d_hidden=1024, d_out=2):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)

    def forward(self, x):
        x = F.gelu(self.fc1(x))
        x = self.fc2(x)
        return x

