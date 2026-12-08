# Hotset Census 规格

输入是各工作者记录的嵌入行请求、行大小和所有者归属。`Collector` 只按序发布分片齐备的纪元。规划模块用保守收益和本轮传输上限分配有限缓存，`Roster` 等待逻辑搬运回执后激活。

## 模块职责

源码位于 `hotsetcensus/`，生产入口由 `hotsetcensus/__init__.py` 导出。

| 模块组 | 职责 | 文件名 |
| --- | --- | --- |
| `sketch` | 限空间收集候选、更新哈希计数矩阵与计算边界 | `candidates`, `counters`, `hashing`, `ingest`, `interval`, `merge`, `packet`, `shape` |
| `epochs` | 整理工作者分片并按完整纪元发布、留出和回放窗口 | `ledger`, `policy`, `publish`, `window`, `inbox`, `epoch` |
| `allocation` | 在所有者容量和全局传输预算内求放置 | `budgets`, `catalog`, `global_dp`, `offers`, `owner_dp`, `planning`, `proposal`, `selection` |
| `activation` | 绑定已激活布局、候选提议与迁移确认 | `accounting`, `residency`, `roster`, `transfer` |
| `evidence` | 检验估计区间和真实请求代价 | `__init__`, `exactness`, `traffic`, `replay`, `stability`, `uncertainty`, `verification` |

## 运行契约

- **热集换代、预算规划与回执激活**。从 `Collector / Roster` 进入。乱序完整分片按 0、1 发布，选择与穷举一致，所有回执齐备后切换布局。分片未齐或搬运未确认时旧结果保持。
- **权重与碰撞下的估计区间**。从 `Collector / assess` 进入。在 4,752 条加权请求上核对窗口计数边界。遗失候选仍有由计数上界得到的区间。
- **哈希歧义和旧纪元重试**。从 `Collector / unresolved` 进入。两行的规划收益分别落在 [0, 8] 和 [-2, 6]，过期纪元重试不改现有观测。保留窗之外的请求不可重新灌入。

## 范围

有损计数在碰撞和候选淘汰后只承诺区间。区间与可选放置的收益都可用完整流回放核对。规划的稀疏动态规划状态数随双预算和候选增长。缓存、工作者和迁移在进程内建模，外部调用方负责真正的数据搬运与持久化。

支持 Linux 上的 Python 3.11.2。示例使用固定输入并检查结果，便于跨架构重复执行。
