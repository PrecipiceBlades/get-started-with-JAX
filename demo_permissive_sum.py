#!/usr/bin/env python3
"""
演示 permissive_sum 函数为什么效率低，以及如何改进
"""

from jax import make_jaxpr, jit
import jax.numpy as jnp
import numpy as np

# 原始版本 - 效率低
def permissive_sum(x):
    return jnp.sum(jnp.array(x))

# 改进版本 1: 在函数外部转换
def efficient_sum(x):
    return jnp.sum(x)

# 改进版本 2: 使用 JIT
@jit
def efficient_sum_jit(x):
    return jnp.sum(x)

print("=" * 60)
print("问题分析：为什么 permissive_sum 效率低？")
print("=" * 60)

x_list = list(range(10))
x_array = jnp.array(x_list)

print("\n1. 查看 JAXPR (JAX 的中间表示):")
print("\n原始版本 (permissive_sum):")
print(make_jaxpr(permissive_sum)(x_list))

print("\n改进版本 (efficient_sum):")
print(make_jaxpr(efficient_sum)(x_array))

print("\n" + "=" * 60)
print("原因分析：")
print("=" * 60)
print("""
1. **数组转换在函数内部**: 
   - `jnp.array(x)` 在函数内部执行，每次调用都要转换
   - 这个转换操作无法被 JIT 编译优化
   - 转换发生在 Python 层面，不是 JAX 计算图的一部分

2. **无法使用 JIT**:
   - 如果尝试 `jit(permissive_sum)`，每次调用都会重新转换列表
   - 无法利用 JAX 的编译优化

3. **类型不明确**:
   - 输入类型是 Python list，JAX 无法提前知道形状和类型
   - 导致每次都要进行类型检查和转换
""")

print("\n" + "=" * 60)
print("改进方法：")
print("=" * 60)
print("""
方法 1: 在函数外部转换（推荐）
  x_array = jnp.array(x_list)
  result = efficient_sum(x_array)

方法 2: 使用 JIT 编译
  @jit
  def efficient_sum_jit(x):
      return jnp.sum(x)
  
  然后传入 JAX 数组:
  result = efficient_sum_jit(x_array)
""")

print("\n性能对比:")
print("-" * 60)

# 性能测试
import time

# 准备数据
large_list = list(range(10000))
large_array = jnp.array(large_list)

# 测试原始版本
start = time.time()
for _ in range(100):
    _ = permissive_sum(large_list)
time1 = time.time() - start

# 测试改进版本
start = time.time()
for _ in range(100):
    _ = efficient_sum(large_array)
time2 = time.time() - start

# 测试 JIT 版本（第一次调用包含编译时间）
efficient_sum_jit(large_array).block_until_ready()  # 编译
start = time.time()
for _ in range(100):
    _ = efficient_sum_jit(large_array)
time3 = time.time() - start

print(f"原始版本 (permissive_sum):     {time1:.4f} 秒")
print(f"改进版本 (efficient_sum):      {time2:.4f} 秒 ({time1/time2:.2f}x 更快)")
print(f"JIT 版本 (efficient_sum_jit):  {time3:.4f} 秒 ({time1/time3:.2f}x 更快)")

