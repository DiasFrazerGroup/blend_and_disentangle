#!/usr/bin/env python3
"""
Benchmark the Blend & Disentangle pipeline across proteins of varying length.

Measures wall-clock time and peak RAM per model step. Use this to estimate
resource requirements before running large batches (100–1000 proteins).

Usage:
    python scripts/benchmark.py                             # 6 default proteins (76–928 aa)
    python scripts/benchmark.py --models awsem pottsmpnn   # skip ESM1v (slow on CPU)
    python scripts/benchmark.py --csv my_proteins.csv      # custom list
    python scripts/benchmark.py --output_dir bench_out     # save PDBs + CSVs here

Custom CSV format (columns: uniprot_id, name):
    uniprot_id,name
    Q5J5C9,Q5J5C9
    P04637,TP53

Or use the packaged sets (AlphaFold PDBs downloaded automatically):
    python scripts/benchmark.py --csv benchmark_data/proteins_10.csv --models awsem pottsmpnn

Output files (in --output_dir):
    benchmark_results.csv   — per-protein, per-model timing + memory
    benchmark_results.png   — time vs sequence length plot
"""

import argparse
import os
import sys
import time
import json
import requests
import tempfile

import numpy as np
import pandas as pd
import psutil
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ── Default benchmark set: covers 76–928 aa ───────────────────────────────────
# Note: monomeric ubiquitin P62988 is not in the AlphaFold DB (entry demerged);
# Q5J5C9 is the 76 aa protein used in benchmark_data/proteins_10.csv.
DEFAULT_PROTEINS = [
    ("Q5J5C9", "Q5J5C9"),   # (timing set)      ~76 aa
    ("P68871", "HBB"),      # Hemoglobin beta   ~147 aa
    ("P01116", "KRAS"),     # KRAS              ~189 aa
    ("P04637", "TP53"),     # TP53              ~393 aa
    ("P35222", "CTNNB1"),   # beta-catenin      ~781 aa
    ("P06400", "RB1"),      # Retinoblastoma    ~928 aa
]

def _rss_mb():
    return psutil.Process().memory_info().rss / 1e6


def download_alphafold(uniprot_id, out_dir, fragment=1):
    """Download AlphaFold PDB, trying model versions 6, 4, 3, 2 (newest first)."""
    for version in (6, 4, 3, 2):
        fname = f"AF-{uniprot_id}-F{fragment}-model_v{version}.pdb"
        pdb_path = os.path.join(out_dir, fname)
        if os.path.exists(pdb_path):
            return pdb_path
    for version in (6, 4, 3, 2):
        fname = f"AF-{uniprot_id}-F{fragment}-model_v{version}.pdb"
        pdb_path = os.path.join(out_dir, fname)
        url = f"https://alphafold.ebi.ac.uk/files/{fname}"
        print(f"  Downloading {url} ...", flush=True)
        r = requests.get(url, timeout=60)
        if r.status_code == 200:
            with open(pdb_path, "w") as fh:
                fh.write(r.text)
            return pdb_path
    raise ValueError(
        f"AlphaFold structure not found for {uniprot_id} (tried versions 6, 4, 3, 2)."
    )


def run_timed(label, fn):
    """Call fn(), return (result, elapsed_s, delta_ram_mb)."""
    mem_before = _rss_mb()
    t0 = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - t0
    delta_ram = _rss_mb() - mem_before
    print(f"  {label:<12} {elapsed:7.1f}s   Δ{delta_ram:+.0f} MB", flush=True)
    return result, elapsed, delta_ram


def benchmark_one(uniprot_id, name, out_dir, models, device, batch_size):
    """Run requested model steps on one protein. Returns list of result dicts."""
    from blend_and_disentangle.awsem import run_awsem
    from blend_and_disentangle.pottsmpnn import run_pottsmpnn
    from blend_and_disentangle.esm1v import run_esm1v, load_model as load_esm1v
    import frustratometer

    pdb_file  = download_alphafold(uniprot_id, out_dir)
    chain     = "A"
    sequence  = frustratometer.pdb.get_sequence(pdb_file, chain=chain)
    L         = len(sequence)

    print(f"\n{'─'*60}", flush=True)
    print(f"  {name} ({uniprot_id})  L={L} aa", flush=True)
    print(f"{'─'*60}", flush=True)

    rows = []

    def _row(model_name, elapsed, delta_ram, n_mut):
        return {
            "uniprot_id":   uniprot_id,
            "name":         name,
            "length":       L,
            "model":        model_name,
            "time_s":       round(elapsed, 2),
            "delta_ram_mb": round(delta_ram, 1),
            "n_mutations":  n_mut,
        }

    awsem_csv  = os.path.join(out_dir, f"{uniprot_id}_awsem.csv")
    potts_csv  = os.path.join(out_dir, f"{uniprot_id}_pottsmpnn.csv")
    esm1v_csv  = os.path.join(out_dir, f"{uniprot_id}_esm1v.csv")
    blend_csv  = os.path.join(out_dir, f"{uniprot_id}_blend_lambda0.6674.csv")
    de_csv     = os.path.join(out_dir, f"{uniprot_id}_results.csv")

    if "awsem" in models:
        if not os.path.exists(awsem_csv):
            df, t, mem = run_timed("AWSEM", lambda: run_awsem(pdb_file, awsem_csv, chain=chain))
        else:
            df = pd.read_csv(awsem_csv)
            t, mem = 0.0, 0.0
            print(f"  AWSEM        [cached]")
        rows.append(_row("AWSEM", t, mem, len(df)))

    if "pottsmpnn" in models:
        if not os.path.exists(potts_csv):
            df, t, mem = run_timed("PottsMPNN", lambda: run_pottsmpnn(pdb_file, potts_csv, chain=chain, device=device))
        else:
            df = pd.read_csv(potts_csv)
            t, mem = 0.0, 0.0
            print(f"  PottsMPNN    [cached]")
        rows.append(_row("PottsMPNN", t, mem, len(df)))

    if "esm1v" in models:
        if not os.path.exists(esm1v_csv):
            df, t, mem = run_timed("ESM1v", lambda: run_esm1v(sequence, esm1v_csv, device=device, batch_size=batch_size))
        else:
            df = pd.read_csv(esm1v_csv)
            t, mem = 0.0, 0.0
            print(f"  ESM1v        [cached]")
        rows.append(_row("ESM1v", t, mem, len(df)))

    if {"awsem", "pottsmpnn"} <= set(models) and os.path.exists(awsem_csv) and os.path.exists(potts_csv):
        from blend_and_disentangle.blend import blend as run_blend
        if not os.path.exists(blend_csv):
            _, t, mem = run_timed("Blend", lambda: run_blend(awsem_csv, potts_csv, blend_csv))
        else:
            t, mem = 0.0, 0.0
            print(f"  Blend        [cached]")
        rows.append(_row("Blend", t, mem, len(pd.read_csv(blend_csv)) if os.path.exists(blend_csv) else 0))

    if "esm1v" in models and os.path.exists(blend_csv) and os.path.exists(esm1v_csv):
        from blend_and_disentangle.disentangle import compute_dark_energy
        if not os.path.exists(de_csv):
            _, t, mem = run_timed("DarkEnergy", lambda: compute_dark_energy(blend_csv, esm1v_csv, de_csv))
        else:
            t, mem = 0.0, 0.0
            print(f"  DarkEnergy   [cached]")
        rows.append(_row("DarkEnergy", t, mem, len(pd.read_csv(de_csv)) if os.path.exists(de_csv) else 0))

    return rows


def plot_results(df, out_dir):
    models = [m for m in ["AWSEM", "PottsMPNN", "ESM1v"] if m in df["model"].values]
    if not models:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    colors = {"AWSEM": "#2166ac", "PottsMPNN": "#d6604d", "ESM1v": "#4dac26"}

    ax = axes[0]
    for model in models:
        sub = df[df["model"] == model].sort_values("length")
        ax.plot(sub["length"], sub["time_s"], "o-", label=model, color=colors.get(model))
    ax.set_xlabel("Sequence length (aa)")
    ax.set_ylabel("Wall-clock time (s)")
    ax.set_title("Runtime vs protein length")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    for model in models:
        sub = df[df["model"] == model].sort_values("length")
        ax.plot(sub["length"], sub["delta_ram_mb"].clip(lower=0), "o-",
                label=model, color=colors.get(model))
    ax.set_xlabel("Sequence length (aa)")
    ax.set_ylabel("ΔPeak RAM (MB)")
    ax.set_title("Memory use vs protein length")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "benchmark_results.png")
    plt.savefig(out_path, dpi=150)
    print(f"\nPlot saved: {out_path}")


def print_summary(df):
    print(f"\n{'='*72}")
    print(f"{'Name':<10} {'UniProt':<8} {'L':>5}  {'Model':<12} {'Time (s)':>9}  {'ΔRAM (MB)':>10}")
    print(f"{'─'*72}")
    for _, row in df.iterrows():
        cached = " [cached]" if row["time_s"] == 0 else ""
        print(f"{row['name']:<10} {row['uniprot_id']:<8} {row['length']:>5}  "
              f"{row['model']:<12} {row['time_s']:>9.1f}  {row['delta_ram_mb']:>10.1f}{cached}")
    print(f"{'='*72}")

    for model in df["model"].unique():
        sub = df[(df["model"] == model) & (df["time_s"] > 0)]
        if len(sub) < 2:
            continue
        corr = np.corrcoef(sub["length"], sub["time_s"])
        slope = np.polyfit(sub["length"], sub["time_s"], 1)[0]
        print(f"  {model}: ~{slope:.2f} s/aa  (r²={corr[0,1]**2:.3f} with length)")


def main():
    p = argparse.ArgumentParser(
        description="Benchmark Blend & Disentangle across proteins of varying length",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--csv", default=None,
                   help="CSV with columns uniprot_id, name (default: 6 built-in proteins)")
    p.add_argument("--models", nargs="+",
                   choices=["awsem", "pottsmpnn", "esm1v"],
                   default=["awsem", "pottsmpnn", "esm1v"],
                   help="Which model steps to run (default: all three)")
    p.add_argument("--output_dir", default="benchmark_results",
                   help="Directory for PDBs, CSVs, and output plot (default: benchmark_results/)")
    p.add_argument("--device", default=None,
                   help="pytorch device: cuda, mps, or cpu (auto: cuda → mps → cpu)")
    p.add_argument("--batch_size", type=int, default=32,
                   help="ESM1v batch size (default: 32)")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.csv:
        protein_df = pd.read_csv(args.csv)
        proteins = list(zip(protein_df["uniprot_id"], protein_df["name"]))
    else:
        proteins = DEFAULT_PROTEINS

    models = set(args.models)
    print(f"Benchmarking {len(proteins)} proteins | models: {', '.join(sorted(models))}")
    if "esm1v" in models:
        print("  Note: ESM1v ~30 min/protein on CPU, ~3 min on T4 GPU.")
        print("        Use --models awsem pottsmpnn to skip it on CPU.\n")

    all_rows = []
    for uid, name in proteins:
        rows = benchmark_one(uid, name, args.output_dir, models, args.device, args.batch_size)
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    csv_out = os.path.join(args.output_dir, "benchmark_results.csv")
    df.to_csv(csv_out, index=False)
    print(f"\nResults saved: {csv_out}")

    print_summary(df)
    plot_results(df, args.output_dir)


if __name__ == "__main__":
    main()
