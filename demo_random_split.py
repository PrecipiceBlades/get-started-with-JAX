#!/usr/bin/env python3
"""
演示 JAX 中 random.split() 的原理和用法
"""

from jax import random
import jax.numpy as jnp

print("=" * 70)
print("问题 1: 为什么需要 split？")
print("=" * 70)

seed = 0
key = random.PRNGKey(seed)

print("\n1. 不使用 split - 问题演示:")
print("-" * 70)
print(f"初始 key: {key}")

# 使用同一个 key 多次
result1 = random.normal(key, shape=(3,))
result2 = random.normal(key, shape=(3,))

print(f"\n使用同一个 key 生成随机数:")
print(f"第一次: {result1}")
print(f"第二次: {result2}")
print(f"⚠️  问题: 两次结果完全相同！因为 key 没有被修改")

print("\n" + "=" * 70)
print("问题 2: split 之后为什么只用 subkey 而不用 key？")
print("=" * 70)

print("\n2. 使用 split - 正确做法:")
print("-" * 70)

# 重新初始化
key = random.PRNGKey(seed)
print(f"初始 key: {key}")

# Split: 生成两个新的独立 key
key, subkey = random.split(key)
print(f"\nSplit 后:")
print(f"  key (更新后的主 key):    {key}")
print(f"  subkey (用于生成随机数): {subkey}")

# 使用 subkey 生成随机数
random_value = random.normal(subkey, shape=(3,))
print(f"\n使用 subkey 生成随机数: {random_value}")

print("\n" + "=" * 70)
print("关键理解:")
print("=" * 70)
print("""
1. **为什么需要 split？**
   - JAX 的随机数生成是纯函数式的（pure function）
   - 同一个 key 总是产生相同的随机数
   - 要得到不同的随机数，必须使用不同的 key
   - split 从一个 key 生成多个独立的 key

2. **split 之后为什么只用 subkey？**
   - split 返回两个 key: (new_key, subkey)
   - new_key: 用于后续的 split，保持随机数流的连续性
   - subkey: 用于当前生成随机数
   - 这是 JAX 的函数式编程范式：状态显式传递

3. **key 和 subkey 只是命名约定**
   - 它们都是独立的 PRNGKey
   - 你可以用 new_key 生成随机数，用 subkey 做后续 split
   - 但约定是：用 subkey 生成随机数，用 key 做后续 split
""")

print("\n" + "=" * 70)
print("实际使用模式:")
print("=" * 70)

# 演示典型的使用模式
key = random.PRNGKey(42)

print(f"\n初始 key: {key}")

# 模式 1: 每次需要随机数时都 split
print("\n模式 1: 每次需要随机数时都 split")
for i in range(3):
    key, subkey = random.split(key)
    value = random.normal(subkey, shape=(2,))
    print(f"  第 {i+1} 次: key={key[0]}, 随机数={value}")

# 模式 2: 一次性 split 多个 subkey
print("\n模式 2: 一次性 split 多个 subkey")
key = random.PRNGKey(42)
subkeys = random.split(key, 3)
for i, subkey in enumerate(subkeys):
    value = random.normal(subkey, shape=(2,))
    print(f"  subkey {i+1}: {subkey[0]}, 随机数={value}")

print("\n" + "=" * 70)
print("为什么这样设计？")
print("=" * 70)
print("""
1. **可重现性 (Reproducibility)**
   - 相同的 seed 和 split 序列 → 相同的随机数
   - 不依赖全局状态，完全可预测

2. **可并行化 (Parallelizable)**
   - 可以提前 split 出多个 key
   - 不同线程/设备可以使用不同的 key
   - 不需要共享状态，避免竞争条件

3. **可向量化 (Vectorizable)**
   - 可以批量生成多个独立的随机数流
   - 使用 vmap 可以并行处理多个 key

4. **纯函数式 (Pure Functional)**
   - 符合 JAX 的设计哲学
   - 可以安全地使用 JIT 编译
   - 没有副作用，易于推理
""")

print("\n" + "=" * 70)
print("对比: NumPy vs JAX")
print("=" * 70)

import numpy as np

print("\nNumPy (有状态):")
np.random.seed(42)
print(f"  第1次: {np.random.normal(size=3)}")
print(f"  第2次: {np.random.normal(size=3)}")
print(f"  第3次: {np.random.normal(size=3)}")
print("  ✅ 每次结果不同，但依赖全局状态")

print("\nJAX (无状态，显式传递):")
key = random.PRNGKey(42)
for i in range(3):
    key, subkey = random.split(key)
    value = random.normal(subkey, shape=(3,))
    print(f"  第{i+1}次: {value}")
print("  ✅ 每次结果不同，状态显式传递")

