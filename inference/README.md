# Offline Transformer decoding for warehouse events

A small causal Transformer predicts eight events from eight input tokens. On an RTX 5070 Ti Laptop GPU, increasing the batch from one to four raised aggregate throughput from **1,304 to 4,236 output tokens/s**. Batch one had the lowest median time to first token at 0.795 ms.

![Aggregate throughput, time to first token and peak PyTorch allocation for three offline batch sizes](batch.png)

[Training and inference](benchmark.py) · [Individual measurements](measurements.json) · [Plot script](plot.py) · [Reproduction](#reproduction)

| Batch | Median first token (ms) | Median full batch (ms) | Output tokens/s | Peak allocation (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.795 | 6.133 | 1,304 | 17.568 |
| 2 | 0.894 | 7.463 | 2,144 | 17.589 |
| 4 | 0.955 | 7.554 | 4,236 | 17.633 |

## Dataset and model

Three deterministic templates generate 1,024 synthetic event sequences. Each input describes a robot, a station, the battery state and aisle availability. The model uses greedy decoding. An obstructed aisle produces this sequence.

```text
boot unit0 dispatch bay0 battery ready aisle blocked
→ pause notify replan bypass resume arrive unload idle
```

Training uses 768 sequences. The other 256 hold out specific robot and station pairs while sharing the same templates. The model matched **256 of 256** target sequences exactly. Always predicting the most frequent training sequence matched 128 of 256. This test checks template completion only. It provides no evidence of generalization to new tasks, physical feasibility or robot success rates.

The FP32 model has two causally masked layers, four attention heads, a hidden width of 64 and 75,321 parameters. Training starts from a fixed seed and runs for 240 steps. Each decoding step recomputes the full prefix without a KV cache. The benchmark uses PyTorch operators. The [custom CUDA kernels](../README.md) have separate measurements.

## Measurement protocol

- Each batch size has 10 warmups and 51 timed runs rotating through four fixed inputs. Every run checks the generated sequence.
- Timing starts with inputs already on the GPU and synchronizes after the first and eighth generated tokens. Throughput divides all output tokens by median full-batch time, including the first token. Each `runs_ms` record holds `[first token, full batch]`.
- The single-process offline measurements exclude queueing, batch formation, tokenization, network transfers and server scheduling.
- `torch.cuda.max_memory_allocated()` includes weights and live tensors. It excludes the GPU driver and unused PyTorch cache reservations. All tested batches fit in memory. The largest tested batch was four and the memory limit remains unmeasured.

## Reproduction

The recorded run used Windows, Python 3.9, PyTorch 2.8.0+cu128 and Matplotlib 3.9.4. Run from the repository root. The first command requires CUDA and updates the measurements. Run only the second command to plot the archived results.

```bash
python inference/benchmark.py
python inference/plot.py
```
