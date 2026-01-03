import torch
import numpy as np

data = [[1, 2], [3, 4]]
print(f"data: {data}")
x_data = torch.tensor(data)

np_array = np.array(data)
print(f"np_array: {np_array}")
x_np = torch.from_numpy(np_array)
print(f"x_np: {x_np}")

x_ones = torch.ones_like(x_data)
print(f"Ones Tensor: \n {x_ones} \n")

x_rand = torch.rand_like(x_data, dtype=torch.float)
print(f"x_rand: {x_rand}")


tensor = torch.ones(4, 4)
# print(f"First row: {tensor[0]}")
# print(f"First column: {tensor[:, 0]}")
# print(f"Last column: {tensor[..., -1]}")
tensor[:,1] = 2
# tensor[1,] = 0
print(tensor)


t1 = torch.cat([tensor, tensor, tensor], dim=1)
print(t1)


# This computes the matrix multiplication between two tensors. y1, y2, y3 will have the same value
# ``tensor.T`` returns the transpose of a tensor
y1 = tensor @ tensor.T
print(f"y1: {y1}")
y2 = tensor.matmul(tensor.T)
print(f"y2: {y2}")

y3 = torch.rand_like(y1)
print(f"y3: {y3}")
torch.matmul(tensor, tensor.T, out=y3)
print(f"y3: {y3}")


# This computes the element-wise product. z1, z2, z3 will have the same value
z1 = tensor * tensor
print(f"z1: {z1}")
z2 = tensor.mul(tensor)
print(f"z2: {z2}")

z3 = torch.rand_like(tensor)
torch.mul(tensor, tensor, out=z3)


agg = tensor.sum()
print(f"agg: {agg}")
agg_item = agg.item()
print(agg_item, type(agg_item))


print(f"{tensor} \n")
tensor.add_(5)
print(tensor)

t = torch.ones(5)
print(f"t: {t}")
n = t.numpy()
print(f"n: {n}")
