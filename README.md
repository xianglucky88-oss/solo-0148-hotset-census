# Hotset Census

面向嵌入行缓存的多工作者热度估计和放置规划器。输入是各工作者记录的嵌入行请求、行大小和所有者归属。`Collector` 只按序发布分片齐备的纪元。规划模块用保守收益和本轮传输上限分配有限缓存，`Roster` 等待逻辑搬运回执后激活。

## 在 Linux 上运行

依赖 Python 3.11.2 的标准库。在仓库根目录编译并运行第一个示例。

```sh
python3 -m compileall -q hotsetcensus examples
python3 -B -m examples.shifting_rows
```

也可构建容器。构建时会核对 Python 版本并编译源码，容器的默认命令会运行同一个示例。

```sh
docker build -t hotsetcensus .
docker run --rm --network none hotsetcensus
```

| 场景 | 命令 | 核对结果 |
| --- | --- | --- |
| 热集换代、预算规划与回执激活 | `python3 -B -m examples.shifting_rows` | 乱序完整分片按 0、1 发布，选择与穷举一致，所有回执齐备后切换布局 |
| 权重与碰撞下的估计区间 | `python3 -B -m examples.sketch_boundaries bounds` | 在 4,752 条加权请求上核对窗口计数边界 |
| 哈希歧义和旧纪元重试 | `python3 -B -m examples.sketch_boundaries uncertainty` | 两行的规划收益分别落在 [0, 8] 和 [-2, 6]，过期纪元重试不改现有观测 |

[生产模块和维护边界](PROJECT_SPEC.md)
