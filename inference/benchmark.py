"""Tiny offline decoder benchmark on deterministic warehouse event templates."""
import collections
import json
import random
import statistics
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).parent
SEED = 137
STEPS = 8
RUNS = 51
DEVICE = "cuda"


def examples():
    """Hold out robot/station combinations, not event types."""
    for robot in range(16):
        for station in range(16):
            for charge in ("ready", "low"):
                for aisle in ("open", "blocked"):
                    prefix = ["boot", f"unit{robot}", "dispatch", f"bay{station}",
                              "battery", charge, "aisle", aisle]
                    if charge == "low":
                        suffix = "pause notify divert charger approach dock charge idle"
                    elif aisle == "blocked":
                        suffix = "pause notify replan bypass resume arrive unload idle"
                    else:
                        suffix = "accept plan depart enter approach arrive unload idle"
                    yield prefix, suffix.split(), (robot + station) % 4 == 0


class Decoder(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token = nn.Embedding(vocab_size, 64)
        self.pos = nn.Parameter(torch.randn(16, 64) * 0.1)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(64, 4, 128, dropout=0., batch_first=True)
            for _ in range(2)
        ])
        self.head = nn.Linear(64, vocab_size)
        self.register_buffer("mask", torch.ones(16, 16, dtype=torch.bool).triu(1))

    def forward(self, tokens):
        n = tokens.size(1)
        x = self.token(tokens) + self.pos[:n]
        for layer in self.layers:
            x = layer(x, src_mask=self.mask[:n, :n])
        return self.head(x)


@torch.inference_mode()
def generate(model, prompt):
    # One synchronized boundary for TTFT, one at completion. Inputs are resident.
    torch.cuda.synchronize()
    start = time.perf_counter()
    x = prompt
    for i in range(STEPS):
        next_id = model(x)[:, -1].argmax(dim=-1, keepdim=True)
        x = torch.cat((x, next_id), dim=1)
        if i == 0:
            torch.cuda.synchronize()
            first = time.perf_counter() - start
    torch.cuda.synchronize()
    return x[:, -STEPS:], first, time.perf_counter() - start


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.mha.set_fastpath_enabled(False)
    samples = list(examples())
    vocab = sorted({token for p, s, _ in samples for token in p + s})
    train, test = [
        torch.tensor([[vocab.index(t) for t in p + s] for p, s, held in samples
                      if held == split], device=DEVICE)
        for split in [False, True]
    ]
    model = Decoder(len(vocab)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    for _ in range(240):
        rows = train[torch.randint(len(train), (64,), device=DEVICE)]
        # Prompt is context only. Train all eight continuation positions.
        logits = model(rows[:, :-1])[:, 7:]
        loss = F.cross_entropy(logits.flatten(0, 1), rows[:, 8:].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    opt.zero_grad(set_to_none=True)
    model.eval()
    majority = collections.Counter(tuple(r) for r in train[:, 8:].tolist()).most_common(1)[0][0]
    baseline = sum(tuple(row) == majority for row in test[:, 8:].tolist())
    preds, _, _ = generate(model, test[:, :8])
    exact = (preds == test[:, 8:]).all(dim=1).sum().item()
    print("exact", exact, "baseline", baseline, flush=True)
    if exact <= baseline:
        raise ValueError("model failed to beat constant suffix")
    out = dict(seed=SEED, parameters=sum(p.numel() for p in model.parameters()),
               pytorch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
               train_rows=len(train), test_rows=len(test), exact=exact, baseline_exact=baseline,
               input_tokens=8, output_tokens=STEPS, repeats=RUNS, batches=[])
    del opt, logits, loss, rows, train, preds
    # A fixed mix of four held-out cases, including every charge/aisle combination.
    prompts = test[:4, :8].contiguous()
    expected = test[:4, 8:].contiguous()
    del test
    torch.cuda.empty_cache()
    for b in (1, 2, 4):
        for step in range(10):
            generate(model, prompts[:b])
        torch.cuda.reset_peak_memory_stats()
        measurements = []
        for step in range(RUNS):
            begin = (step * b) % 4
            ids, first, total = generate(model, prompts[begin:begin+b])
            if not torch.equal(ids, expected[begin:begin+b]):
                raise ValueError("timed batch diverged from reference")
            measurements.append((first, total))
            del ids
        peak = torch.cuda.max_memory_allocated() / 2**20
        ttft, latency = map(statistics.median, zip(*measurements))
        summary = dict(batch=b, ttft_ms=ttft * 1000, total_ms=latency * 1000,
                       output_tokens_s=b * STEPS / latency, peak_allocated_mib=peak)
        print(summary, flush=True)
        out["batches"].append(dict(**summary, runs_ms=[[round(a*1000, 5), round(z*1000, 5)]
                                                     for a, z in measurements]))
    (ROOT / "measurements.json").write_text(json.dumps(out, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
