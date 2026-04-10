import torch

#=======================#
# Initializing a Tensor #
#=======================#

device = "cuda" if torch.cuda.is_available() else "cpu"

my_tensor = torch.tensor([[1,2,3], [4,5,6]], dtype=torch.float32,
                         device=device, requires_grad=True) # if you have a GPU, otherwise use "cpu"

#print(my_tensor)
#print(my_tensor.dtype)
#print(my_tensor.device)
#print(my_tensor.shape)
#print(my_tensor.requires_grad)

# Other initialization methods

x = torch.empty(size = (3,3))
x = torch.zeros((3,3))
x = torch.rand((3,3))
#print(x)
x = torch.ones((3,3))
#print(x)
x = torch.eye(5,5)
#print(x)
x = torch.arange(start=0, end=5, step=1)
#print(x)
x = torch.linspace(start=0.1, end = 1, steps = 10)
#print(x)
x = torch.empty(size=(1,5)).normal_(mean=0, std=1)
#print(x)
x = torch.empty(size=(1,5)).uniform_(0,1)
x = torch.diag(torch.ones(3))
#print(x)

# Initialise and convert tensors to other types
tensor = torch.arange(4)
print(tensor.bool()) #boolean
print(tensor.short()) #int16
print(tensor.long()) #int64
print(tensor.half()) #float16
print(tensor.float()) #float32
print(tensor.double()) #float64

#array to tensor and vice versa
import numpy as np
np_array = np.zeros((5,5))
tensor = torch.from_numpy(np_array)
np_array_back = tensor.numpy()