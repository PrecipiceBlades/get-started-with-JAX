#!/usr/bin/env python3
"""
演示 NumPy 随机数在并行环境下的问题，以及 JAX 的解决方案
"""

import numpy as np
from jax import random
import jax.numpy as jnp

print("=" * 80)
print("问题：NumPy 随机数在并行环境下的问题")
print("=" * 80)

seed = 42
np.random.seed(seed)

def bar(): 
    return np.random.uniform()

def baz(): 
    return np.random.uniform()

# foo 调用 bar() 和 baz()
def foo(): 
    return bar() + 2 * baz()

print("\n1. 串行执行（顺序确定）:")
print("-" * 80)
result1 = foo()
print(f"foo() = {result1}")

# 重新设置 seed，再次执行
np.random.seed(seed)
result2 = foo()
print(f"foo() = {result2} (重新设置 seed 后)")
print(f"✅ 串行环境下可重现: {result1 == result2}")

print("\n" + "=" * 80)
print("问题：并行环境下会发生什么？")
print("=" * 80)

print("""
在并行环境下，bar() 和 baz() 可能同时执行，或者以不确定的顺序执行。

假设：
- bar() 返回 0.3 (第1个随机数)
- baz() 返回 0.4 (第2个随机数)

串行执行（顺序确定）:
  foo() = bar() + 2 * baz() = 0.3 + 2 * 0.4 = 1.1

并行执行（顺序不确定）:
  情况1: bar() 先执行 → bar=0.3, baz=0.4 → foo() = 0.3 + 2*0.4 = 1.1
  情况2: baz() 先执行 → baz=0.3, bar=0.4 → foo() = 0.4 + 2*0.3 = 1.0
  
⚠️  结果不同！不可重现！
""")

print("\n2. 模拟并行执行的问题:")
print("-" * 80)

# 模拟并行执行：bar 和 baz 可能以不同顺序消耗随机数
np.random.seed(seed)
# 情况1: bar 先执行
bar_val1 = np.random.uniform()
baz_val1 = np.random.uniform()
result_case1 = bar_val1 + 2 * baz_val1

np.random.seed(seed)
# 情况2: baz 先执行
baz_val2 = np.random.uniform()
bar_val2 = np.random.uniform()
result_case2 = bar_val2 + 2 * baz_val2

print(f"情况1 (bar先): bar={bar_val1:.3f}, baz={baz_val1:.3f} → foo()={result_case1:.3f}")
print(f"情况2 (baz先): baz={baz_val2:.3f}, bar={bar_val2:.3f} → foo()={result_case2:.3f}")
print(f"⚠️  结果不同: {result_case1:.3f} vs {result_case2:.3f}")

print("\n" + "=" * 80)
print("为什么 NumPy 会有这个问题？")
print("=" * 80)

print("""
NumPy 使用全局状态管理随机数：
- np.random.uniform() 会修改全局的随机数生成器状态
- 在并行环境下，多个线程/进程共享这个全局状态
- 函数调用的顺序不确定 → 随机数消耗的顺序不确定 → 结果不可重现

这就是为什么注释说：
  "What if we want to parallelize this code? NumPy assumes too much. 2) is violated."
  
"2) is violated" 指的是"parallelizable"（可并行化）这个要求被违反了。
""")

print("\n" + "=" * 80)
print("JAX 的解决方案")
print("=" * 80)

print("\n3. JAX 版本（显式传递 key）:")
print("-" * 80)

def bar_jax(key):
    key, subkey = random.split(key)
    return random.uniform(subkey), key

def baz_jax(key):
    key, subkey = random.split(key)
    return random.uniform(subkey), key

def foo_jax(key):
    # 无论 bar 和 baz 哪个先执行，只要 key 的 split 顺序一致，结果就一致
    key, subkey_bar = random.split(key)
    key, subkey_baz = random.split(key)
    bar_val = random.uniform(subkey_bar)
    baz_val = random.uniform(subkey_baz)
    return bar_val + 2 * baz_val, key

# 测试可重现性
key1 = random.PRNGKey(seed)
result_jax1, _ = foo_jax(key1)

key2 = random.PRNGKey(seed)
result_jax2, _ = foo_jax(key2)

print(f"第一次执行: {result_jax1:.6f}")
print(f"第二次执行: {result_jax2:.6f}")
print(f"✅ JAX 版本可重现: {abs(result_jax1 - result_jax2) < 1e-6}")

print("\n4. JAX 在并行环境下的优势:")
print("-" * 80)

# 可以提前 split 出多个 key，分配给不同的并行任务
key = random.PRNGKey(seed)
keys = random.split(key, 4)  # 生成 4 个独立的 key

print("可以提前 split 出多个 key，分配给不同的并行任务:")
for i, k in enumerate(keys):
    val = random.uniform(k)
    print(f"  Task {i}: key={k[0]}, random={val:.6f}")

print("""
✅ 优势：
1. 每个并行任务使用独立的 key
2. 任务之间不共享状态，避免竞争条件
3. 结果完全可重现（只要 seed 和 split 顺序一致）
4. 可以安全地并行执行
""")

print("\n" + "=" * 80)
print("总结：三个问题的答案")
print("=" * 80)

print("""
1) reproducible (可重现性)?
   NumPy: ❌ 在并行环境下不可重现（依赖全局状态）
   JAX:   ✅ 完全可重现（显式传递 key）

2) parallelizable (可并行化)?
   NumPy: ❌ 全局状态导致竞争条件，难以并行化
   JAX:   ✅ 每个任务使用独立的 key，可以安全并行

3) vectorisable (可向量化)?
   NumPy: ⚠️  可以，但需要小心处理状态
   JAX:   ✅ 可以，使用 vmap 可以批量处理多个 key
""")

print("\n" + "=" * 80)
print("实际代码对比")
print("=" * 80)

print("\nNumPy 版本（有问题）:")
print("""
np.random.seed(seed)
def bar(): return np.random.uniform()
def baz(): return np.random.uniform()
def foo(): return bar() + 2 * baz()
# ❌ 并行环境下不可重现
""")

print("\nJAX 版本（正确）:")
print("""
key = random.PRNGKey(seed)
def bar_jax(key):
    key, subkey = random.split(key)
    return random.uniform(subkey), key
def baz_jax(key):
    key, subkey = random.split(key)
    return random.uniform(subkey), key
def foo_jax(key):
    key, subkey_bar = random.split(key)
    key, subkey_baz = random.split(key)
    return bar_val + 2 * baz_val, key
# ✅ 并行环境下可重现
""")



