import torch
import torchvision
import numpy as np

print("-" * 30)
print(f"1. PyTorch 版本: {torch.__version__}")
print(f"2. CUDA 是否可用: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"   - 当前 GPU 设备: {torch.cuda.get_device_name(0)}")
else:
    print("   - ❌ 警告：未检测到 GPU，代码将以 CPU 模式运行（会很慢）")

try:
    from torchvision.ops import nms
    print("3. TorchVision Ops: ✅ 正常加载 (可以跑 YOLO)")
except Exception as e:
    print(f"3. TorchVision Ops: ❌ 报错了！错误信息: {e}")

print(f"4. Numpy 版本: {np.__version__}")
if np.__version__.startswith('2.'):
    print("   - ⚠️ 警告：检测到 Numpy 2.x，建议降级到 1.x 以避免兼容性问题。")

print("-" * 30)
