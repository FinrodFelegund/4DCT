from bilateral_filter_layer_nd_kernel_embedding import BilateralFilterFunctionNdKernelEmbeddingGPU, pad_circular_t, unpad_circular_t, gaussian_4d
import torch
from torch.autograd import gradcheck

SHAPE = (1, 1, 1, 5, 7, 9)
PAD = 4
H, L = 8, 2
ACTIVATION = 2
NONDET_TOL = 1e-6

torch.manual_seed(69)

@torch.no_grad()
def kernel(requires_grad=False):
    kernel = gaussian_4d(0.5, 0.5, 0.5, 0.5, [5, 5, 5, 5], dtype=torch.double).to(device='cuda')
    kernel = kernel / kernel.max()
    kernel = torch.log(kernel + 1e-6)
    kernel = torch.exp(kernel)
    kernel = kernel / kernel.sum()
    return kernel.requires_grad_(requires_grad)

@torch.no_grad()
def embedding(required_grad=False):
    range_net = torch.nn.Sequential(
        torch.nn.Linear(4, H, dtype=torch.double),
        *[torch.nn.Linear(H, H, dtype=torch.float) for _ in range(L)],
        torch.nn.Linear(H, 1, dtype=torch.double),
    )

    first, hidden, last = range_net[0], range_net[1:-1], range_net[-1]
    parts = [first.weight.reshape(-1), first.bias]
    if hidden:
        parts += [torch.stack([l.weight for l in hidden]).reshape(-1),
                  torch.stack([l.bias for l in hidden]).reshape(-1)]

    parts += [last.weight.reshape(-1), last.bias]

    parts = torch.cat(parts).contiguous().cuda().requires_grad_(required_grad)
    return parts

def padded(layer_bf):
    def f(x, kernel, embedding):
        out = layer_bf(pad_circular_t(x, PAD), kernel, embedding, H, L, ACTIVATION, PAD)
        return unpad_circular_t(out, PAD)

    return f

def constant_input(layer_bf):
    tensor_in = torch.full(SHAPE, 0.5, dtype=torch.double, device='cuda')
    out = padded(layer_bf)(tensor_in, kernel(), embedding())
    print(bool(torch.isfinite(out).all()) and torch.allclose(out, tensor_in, atol=1e-6))

def gradient_input(layer_bf):
    tensor_in = torch.rand(SHAPE, dtype=torch.double, device='cuda', requires_grad=True)
    print(gradcheck(padded(layer_bf), (tensor_in, kernel(), embedding()), eps=1e-6, atol=1e-5, nondet_tol=NONDET_TOL, fast_mode=True))

def gradient_kernel(layer_bf):
    tensor_in = torch.rand(SHAPE, dtype=torch.double, device='cuda', requires_grad=False)
    print(gradcheck(padded(layer_bf), (tensor_in, kernel(requires_grad=True), embedding()), eps=1e-6, atol=1e-5, nondet_tol=NONDET_TOL))

def gradient_embedding(layer_bf):
    tensor_in = torch.rand(SHAPE, dtype=torch.double, device='cuda', requires_grad=False)
    print(gradcheck(padded(layer_bf), (tensor_in, kernel(), embedding(required_grad=True)), eps=1e-6, atol=1e-5, nondet_tol=NONDET_TOL))

layer_bf_gpu = BilateralFilterFunctionNdKernelEmbeddingGPU.apply

print('-------------------------------------------------------------')
print('Gradcheck is passed if no error occurs and \'True\' is printed.')
print('-------------------------------------------------------------')
print('Constant input is reproduced:')
constant_input(layer_bf_gpu)

print('Gradient with respect to input')
gradient_input(layer_bf_gpu)

print('Gradient with respect to kernel')
gradient_kernel(layer_bf_gpu)

print('Gradient with respetct to embedding:')
gradient_embedding(layer_bf_gpu)