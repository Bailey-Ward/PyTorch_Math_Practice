import torch
# =============== #
# tensor indexing #
# =============== #

batch_size = 10
features = 25
x = torch.rand((batch_size, features))

print(x[0].shape) # = 25

print(x[:, 0].shape) #= 10

print(x[2, 0:10]) # list of elements from 0 -> 9

x[0, 0] = 100

# fancy indexing

x = torch.arange(10)
indices = [2, 5 ,8]
print(x[indices])

x = torch.rand((3,5))
rows = torch.tensor([1, 0])
cols = torch.tensor([4,0])
print(x[rows,cols].shape)

# advanced indexing
x = torch.arange(10)
print(x[(x < 2) | (x > 8)])
print(x[x.remainder(2) == 0])

# other useful operations
print(torch.where(x > 5, x, x*2))
print(torch.tensor([0,0,1,2,2,3,4]).unique())
print(x.ndimension())
