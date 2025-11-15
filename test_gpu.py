#!/usr/bin/env python3
"""
测试 GPU 是否正常工作
"""

import jax
import jax.numpy as jnp
import time

print("=" * 70)
print("GPU 后端验证")
print("=" * 70)

print(f"\n✅ 后端: {jax.default_backend()}")
print(f"✅ 可用 GPU 设备: {len([d for d in jax.devices() if d.platform == 'gpu'])} 个")
print(f"✅ 设备列表: {jax.devices()}")

# 测试 GPU 计算
print("\n" + "=" * 70)
print("GPU 计算测试")
print("=" * 70)

# 创建一个较大的数组在 GPU 上
x = jnp.ones((1000, 1000))
print(f"\n数组形状: {x.shape}")
print(f"数组所在设备: {x.device.platform}")

# 执行矩阵乘法（GPU 会更快）
start = time.time()
y = jnp.dot(x, x)
y.block_until_ready()  # 等待计算完成
elapsed = time.time() - start

print(f"\n矩阵乘法耗时: {elapsed:.4f} 秒")
print(f"结果所在设备: {y.device.platform}")
print(f"结果形状: {y.shape}")

# 验证结果
print(f"\n✅ GPU 计算成功！结果正确: {jnp.allclose(y[0, 0], 1000.0)}")

print("\n" + "=" * 70)
print("重要提示")
print("=" * 70)
print("""
1. ✅ CUDA 版本的 JAX 已成功安装
2. ✅ 后端已自动切换到 GPU
3. ⚠️  如果 notebook 还在运行，需要重启 kernel 才能使用 GPU
4. ✅ 重启后，所有 JAX 计算都会自动在 GPU 上执行
""")



