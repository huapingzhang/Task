# SPECO-002 通俗说明

## 一句话

loader 已经按“这一组样本总共用了多少 token”选好一整包数据，trainer 又按
“这一包只能有几个样本”重新抽了一次，导致其中一部分样本被悄悄丢掉。

## 举个例子

假设一个训练 batch 的 token 上限是 8192：

| 样本 | token 数 |
|---|---:|
| A | 2000 |
| B | 3000 |
| C | 2500 |

loader 认为：

```text
A + B + C = 7500 <= 8192
可以作为一组一起训练
```

但 trainer 的 `batch_size_per_gpu` 配成 1，于是它又想：

```text
这一组只能保留 1 个样本
```

最后 A、B、C 中只剩一个。训练没有报错，step 数也正常增加，所以只看日志很
难发现数据已经少了。

## 为什么这不对

两种限制都在管“如何组 batch”：

- token budget：按 token 总量控制显存；
- batch size：按样本个数控制 batch。

如果已经由 token budget 决定了这一包能放哪些样本，那么 trainer 不应再用
样本个数重新采样。否则两套规则互相覆盖。

## 修复后

显式开启 token budget 时：

1. loader 按 padded token 长度组成一包；
2. 一个样本本身超过预算就明确报错，不悄悄丢；
3. 每个 rank 的包数对齐；
4. trainer 直接训练这一包里的全部样本；
5. 不开启 token budget 时，行为与旧版本完全一样。

## 实际结果

最小复现中：

```text
修复前：3 个输入样本 → sample_count 1
修复后：3 个输入样本 → sample_count 3
```

相关测试：

```text
143 passed
```

## 材料位置

- Patch：`SPECO-002.patch`
- Issue 草稿：`ISSUE_ZH.md`
- PR 描述：`PR.md`
- 本说明：`EXPLAIN_ZH.md`
