"""CLI integration tests for the CUDA GEMM benchmark. Python standard library."""
import csv
import math
import subprocess
import sys


def run(*args, expected=0):
    result = subprocess.run([sys.argv[1], *map(str, args)], capture_output=True,
                            text=True, timeout=90)
    if result.returncode != expected:
        raise RuntimeError(f"{args} exited {result.returncode}: {result.stdout} {result.stderr}")
    if expected:
        assert "usage:" in result.stderr and not result.stdout, args
    return list(csv.DictReader(line for line in result.stdout.splitlines()
                               if not line.startswith("#")))


for invalid in [(0,), (-1,), (31,), (65,), (97,), (65536,), ("64x",),
                (96, 0), (64, -1), (64, 1, 2)]:
    run(*invalid, expected=2)

control = run("--probe96")
assert [(r["case"], int(r["nonfinite"]), r["verdict"]) for r in control] == [
    ("legacy_reused", 0, "pass"), ("legacy_isolated", 5120, "fail"),
    ("tail_isolated", 0, "pass")]
for n in [32, 64, 96, 128, 160, 1024, 2048]:
    rows = run(n, 5)
    assert [r["variant"] for r in rows] == [
        "cublas_fp32_simt", "custom_smem_32x32", "custom_reg_4x4",
        "cublas_tf32_tc", "cublas_fp16_tc"]
    for row in rows:
        limit = 5e-3 if row["variant"].endswith("_tc") else 1e-4
        assert int(row["n"]) == n and 0 <= float(row["rel_err_vs_cublas"]) <= limit
        assert 0 < float(row["ms"]) < math.inf
    print(f"PASS n={n}, five variants")
print("PASS shape guards, legacy negative control and tail handling")
