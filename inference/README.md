# 仓储事件续写｜Offline causal decoding

在离线回放仓储日志时，可以把多段等长的事件记录一起交给模型。用同一张 RTX 5070 Ti Laptop GPU，批量从 1 增到 4，**总吞吐从 1,304 增到 4,236 输出 token/s**，首个 token 的等待时间从 0.795 增到 0.955 ms。需要尽快返回单条结果时，这次测量里 batch 1 更快。

![三种离线批量的吞吐、首 token 延迟和 PyTorch 峰值分配](batch.png)

[训练与推理脚本](benchmark.py) · [逐次计时数据](measurements.json) · [绘图脚本](plot.py)

## 测的是什么

我用三个确定性模板生成 1,024 条合成记录。模型读入设备、工位、电量和通道状态，贪心续写 8 个事件。比如电量充足但通道受阻时，记录会出现暂停、改道、到站与卸货。

```text
boot unit0 dispatch bay0 battery ready aisle blocked
→ pause notify replan bypass resume arrive unload idle
```

- **质量对照**　按机器人和工位的组合留出 1/4，其余 768 条训练。测试集与训练集共用模板，模型整串命中 256/256，始终输出训练集最常见序列的基线命中 128/256。该检查用于验证推理输出，不能据此推断新任务泛化、物理可行性或真实机器人成功率。
- **实现**　两层带因果掩码的 Transformer，4 头、隐藏维度 64、75,321 个参数，FP32。固定种子从头训练 240 步。每步重新计算完整前缀，未使用 KV 缓存。此处使用 PyTorch 自带算子，仓库手写 CUDA 算子另行测量。
- **计时**　每种批量预热 10 次，计时 51 次，轮换 4 条固定输入，每次都核对输出。GPU 输入已就绪，首 token 和第 8 个 token 生成后各同步一次。吞吐为每批输出数除以整批耗时中位数，包含首 token。原始数据的 `runs_ms` 按 `[首 token, 整批]` 保存。
- **范围**　这里测量单进程离线批量。未计入排队、组批、分词、网络传输或服务端调度。显存取 `torch.cuda.max_memory_allocated()`，含权重和活跃张量，排除 GPU 驱动及 PyTorch 保留的空闲缓存。测试到 batch 4，没有遇到 OOM，未探测显存上限。

| Batch | 首 token 中位数 (ms) | 整批中位数 (ms) | 输出 token/s | 峰值分配 (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.795 | 6.133 | 1,304 | 17.568 |
| 2 | 0.894 | 7.463 | 2,144 | 17.589 |
| 4 | 0.955 | 7.554 | 4,236 | 17.633 |

## 复现

当前记录使用 Windows、Python 3.9、PyTorch 2.8.0+cu128 和 Matplotlib 3.9.4。从仓库根目录运行。第一条命令需要 CUDA 并会更新计时记录。仅重画存档图时运行第二条即可。

```bash
python inference/benchmark.py
python inference/plot.py
```
