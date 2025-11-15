#!/usr/bin/env python3
"""
快速检查 JAX 后端 - 一行代码版本
"""

import jax
import jax.numpy as jnp

# 最简单的方法
print("=" * 60)
print("快速检查 JAX 后端")
print("=" * 60)

print(f"\n1. 默认后端: {jax.default_backend()}")
print(f"2. 可用设备: {jax.devices()}")
print(f"3. 设备平台: {jax.devices()[0].platform}")

# 检查数组所在的设备
x = jnp.array([1.0, 2.0, 3.0])
print(f"4. 数组所在设备: {x.device.platform}")

# 检查是否有 GPU
has_gpu = any(d.platform == 'gpu' for d in jax.devices())
print(f"5. 是否有 GPU: {'是' if has_gpu else '否'}")

print("\n" + "=" * 60)
print("总结")
print("=" * 60)
backend = jax.default_backend()
if backend == 'gpu':
    print("✅ 当前使用 GPU (CUDA)")
elif backend == 'tpu':
    print("✅ 当前使用 TPU")
else:
    print("ℹ️  当前使用 CPU")
    print("\n提示: 要使用 GPU，需要安装 CUDA 版本的 jaxlib:")
    print("  uv add 'jax[cuda12]' -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html")



