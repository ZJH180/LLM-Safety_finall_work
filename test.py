import torch
print("CUDA 是否可用:", torch.cuda.is_available())
print("当前算力架构:", torch.cuda.get_device_capability(0))
print("物理显卡名称:", torch.cuda.get_device_name(0))