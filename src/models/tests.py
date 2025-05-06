import torch
import numpy as np

x = [1, 5, -1, 6, 7, 5]
x = torch.tensor(x)
print(torch.min(x, dim=0))
