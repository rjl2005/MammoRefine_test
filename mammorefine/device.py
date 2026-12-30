import torch

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if device.type == 'cpu':
    torch.set_num_threads(min(6, torch.get_num_threads()))


def autocast(dtype=torch.bfloat16):
    return torch.autocast(device.type, dtype=dtype, enabled=device.type == 'cuda' and dtype != torch.float32)
