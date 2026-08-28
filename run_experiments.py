"""Run the full FedAvg vs FedProx vs SCAFFOLD comparison across three
heterogeneity levels (alpha-dirichlet = 100, 1, 0.01) and save each
result under a clear name in results/vary_alpha/.

Usage:
    python run_experiments.py
"""

import re
import subprocess
from pathlib import Path

ALPHAS = [100, 1, 0.01]
ALGORITHMS = ["fedprox", "fedavg", "scaffold"]
NUM_SUPERNODES = 20
NUM_ROUNDS = 15

OUT_DIR = Path("results/vary_alpha")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SAVED_RE = re.compile(r"Saved results to (results/\S+\.json)")


def run(cmd: list[str]) -> str:
    """Run a command, streaming its output live, and return the full output."""
    print(f"\n$ {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in proc.stdout:
        print(line, end="")
        lines.append(line)
    proc.wait()
    return "".join(lines)


for alpha in ALPHAS:
    alpha_label = str(alpha).replace(".", "")
    print(f"\n=== Regenerating data for alpha={alpha} ===")
    run(["python", "generate_data.py", "--alpha", str(alpha)])

    for algo in ALGORITHMS:
        print(f"\n=== Running {algo} at alpha={alpha} ===")
        output = run([
            "flwr", "run", ".", "--stream",
            f"--federation-config=num-supernodes={NUM_SUPERNODES}",
            "--run-config", f'algorithm="{algo}" fedprox-mu=0.5 num-server-rounds={NUM_ROUNDS}',
        ])
        match = SAVED_RE.search(output)
        if not match:
            print(f"!! Could not find results file for {algo} @ alpha={alpha}, skipping rename.")
            continue
        src = Path(match.group(1))
        dst = OUT_DIR / f"alpha_{alpha_label}_{algo}.json"
        src.rename(dst)
        print(f"-> saved as {dst}")

print("\nAll experiments done. Results in results/vary_alpha/")
