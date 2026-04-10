import torch

# ================ #
# Tensor Reshaping #
# ================ #

x = torch.arange(9)
x_3x3 = x.view(3, 3) 
x_3x3 = x.reshape(3, 3)


y = x_3x3.t() #transpose