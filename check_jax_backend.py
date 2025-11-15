#!/usr/bin/env python3
"""
检查 JAX 当前使用的后端（CUDA、CPU、TPU 等）
"""

import jax
import jax.numpy as jnp

print("=" * 80)
print("JAX 后端检查")
print("=" * 80)

print("\n1. 检查默认后端:")
print("-" * 80)
print(f"默认后端: {jax.default_backend()}")
print(f"可用设备: {jax.devices()}")
print(f"默认设备: {jax.devices()[0]}")

print("\n2. 检查设备平台:")
print("-" * 80)
for i, device in enumerate(jax.devices()):
    print(f"设备 {i}: {device}")
    print(f"  - 平台: {device.platform}")
    print(f"  - 设备ID: {device.id}")
    print(f"  - 设备类型: {type(device)}")

print("\n3. 检查是否有 GPU:")
print("-" * 80)
try:
    gpu_devices = [d for d in jax.devices() if d.platform == 'gpu']
    cpu_devices = [d for d in jax.devices() if d.platform == 'cpu']
    
    print(f"GPU 设备数量: {len(gpu_devices)}")
    print(f"CPU 设备数量: {len(cpu_devices)}")
    
    if gpu_devices:
        print(f"✅ 检测到 GPU: {gpu_devices}")
        print(f"   默认使用: {jax.devices()[0].platform}")
    else:
        print("❌ 未检测到 GPU，使用 CPU")
        print(f"   当前使用: {jax.devices()[0].platform}")
except Exception as e:
    print(f"检查时出错: {e}")

print("\n4. 检查 JAX 版本和 CUDA 支持:")
print("-" * 80)
print(f"JAX 版本: {jax.__version__}")
print(f"JAXlib 版本: {jax.lib.__version__}")

# 检查 CUDA 相关信息
try:
    backend = jax.default_backend()
    print(f"\n后端信息:")
    print(f"  - 默认后端: {backend}")
except Exception as e:
    print(f"无法获取后端信息: {e}")

print("\n5. 实际测试计算在哪个设备上执行:")
print("-" * 80)
x = jnp.array([1.0, 2.0, 3.0])
print(f"数组 x: {x}")
print(f"数组所在的设备: {x.device}")
print(f"设备平台: {x.device.platform}")

# 执行一个计算
y = jnp.sum(x ** 2)
print(f"\n计算结果 y: {y}")
print(f"结果所在的设备: {y.device}")
print(f"设备平台: {y.device.platform}")

print("\n6. 检查 CUDA 是否可用:")
print("-" * 80)
try:
    import jaxlib
    cuda_available = jaxlib.version >= (0, 4, 0) and jax.default_backend() == 'gpu'
    print(f"CUDA 是否可用: {cuda_available}")
    
    # 尝试获取 CUDA 设备信息
    if jax.default_backend() == 'gpu':
        print("✅ CUDA 可用，使用 GPU")
    else:
        print("⚠️  CUDA 不可用或未安装，使用 CPU")
        print("   提示: 要使用 GPU，需要安装 CUDA 版本的 jaxlib:")
        print("   pip install 'jax[cuda12]' -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html")
except Exception as e:
    print(f"检查 CUDA 时出错: {e}")

print("\n" + "=" * 80)
print("JAX 后端选择机制")
print("=" * 80)
print("""
JAX 会自动选择后端，优先级如下：

1. **自动检测顺序**:
   - 如果检测到 GPU → 使用 GPU (CUDA)
   - 如果检测到 TPU → 使用 TPU
   - 否则 → 使用 CPU

2. **如何手动指定**:
   - 设置环境变量: JAX_PLATFORMS=cpu 或 JAX_PLATFORMS=gpu
   - 使用 jax.device_put() 将数组放到特定设备
   - 使用 with jax.default_device(): 临时改变默认设备

3. **检查当前配置**:
   - jax.default_backend() - 返回默认后端名称
   - jax.devices() - 返回所有可用设备
   - array.device() - 查看数组所在的设备
""")

print("\n7. 环境变量检查:")
print("-" * 80)
import os
jax_platforms = os.environ.get('JAX_PLATFORMS', '未设置')
print(f"JAX_PLATFORMS: {jax_platforms}")
if jax_platforms != '未设置':
    print(f"  → 手动指定了平台: {jax_platforms}")
else:
    print(f"  → 使用自动检测")

print("\n" + "=" * 80)
print("实用函数")
print("=" * 80)

def check_jax_backend():
    """快速检查 JAX 后端"""
    backend = jax.default_backend()
    devices = jax.devices()
    return {
        'backend': backend,
        'devices': devices,
        'platform': devices[0].platform if devices else 'unknown',
        'has_gpu': any(d.platform == 'gpu' for d in devices),
        'has_tpu': any(d.platform == 'tpu' for d in devices),
    }

info = check_jax_backend()
print(f"""
后端信息:
  - 后端名称: {info['backend']}
  - 平台: {info['platform']}
  - 有 GPU: {info['has_gpu']}
  - 有 TPU: {info['has_tpu']}
  - 设备列表: {[str(d) for d in info['devices']]}
""")

