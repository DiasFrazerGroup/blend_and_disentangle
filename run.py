#!/usr/bin/env python3
"""
run.py — Blend and Disentangle pipeline for a single protein or small dataset.

Computes dark energy (de_dark) for all single amino acid substitutions of a
protein, using AWSEM + PottsMPNN (structural) and ESM1v (evolutionary).

Each model runs in its own conda environment. This script orchestrates the steps
using `conda run`, so you only need to activate one environment to start.

Usage (single protein):
    python run.py --pdb AF-P04637-F1-model_v4.pdb --sequence MEEPQSDP...

Usage (small dataset — CSV with columns pdb_file, protein_id, sequence):
    python run.py --input_csv proteins.csv

Output (per protein in --output_dir):
    {protein_id}/awsem.csv          — AWSEM scores
    {protein_id}/pottsmpnn.csv      — PottsMPNN scores
    {protein_id}/esm1v.csv          — ESM1v scores
    {protein_id}/blend.csv          — Blended de_fold
    {protein_id}/dark_energy.csv    — Final: de_fold, psi_evo, de_dark
    {protein_id}/dark_energy_Tsel.json — kbTsel and Tsel_K

Conda environments (create once with: conda env create -f envs/<name>.yml):
    frustratometer_galpern2025  — AWSEM + blend + dark energy
    esm1v_env                   — ESM1v (requires GPU or ~30 min on CPU)
    PottsMPNN                   — PottsMPNN (requires GPU recommended)

Run order: AWSEM → PottsMPNN → ESM1v → blend → dark energy
Each step is skipped if the output file already exists (safe to re-run).
"""

import argparse
import os
import subprocess
import sys

_REPO_ROOT   = os.path.dirname(os.path.abspath(__file__))
_PKG         = os.path.join(_REPO_ROOT, "blend_and_disentangle")

_ENV_AWSEM   = "frustratometer_galpern2025"
_ENV_ESM1V   = "esm1v_env"
_ENV_POTTS   = "PottsMPNN"


def _conda_run(env, script, args_list, label):
    """Run a module script inside a conda environment."""
    cmd = ["conda", "run", "--no-capture-output", "-n", env,
           "python", script] + args_list
    print(f"\n{'='*60}")
    print(f"  [{label}]  env: {env}")
    print(f"  Command: {' '.join(cmd)}")
    print(f"{'='*60}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\nERROR: {label} failed (exit code {result.returncode})")
        sys.exit(result.returncode)


def _skip(path, label):
    if os.path.exists(path):
        print(f"  [skip] {label}: {path} already exists")
        return True
    return False


def run_protein(pdb_file, sequence, protein_id, output_dir,
                chain="A", blend_name="awsem_pottsMPNN",
                device=None, batch_size=32):
    """Run the full pipeline for one protein."""
    out = os.path.join(output_dir, protein_id)
    os.makedirs(out, exist_ok=True)

    awsem_csv   = os.path.join(out, "awsem.csv")
    potts_csv   = os.path.join(out, "pottsmpnn.csv")
    esm1v_csv   = os.path.join(out, "esm1v.csv")
    blend_csv   = os.path.join(out, "blend.csv")
    de_csv      = os.path.join(out, "dark_energy.csv")

    print(f"\n{'#'*60}")
    print(f"  Protein: {protein_id}")
    print(f"  PDB:     {pdb_file}")
    print(f"  Output:  {out}")
    print(f"{'#'*60}")

    # 1. AWSEM
    if not _skip(awsem_csv, "AWSEM"):
        _conda_run(_ENV_AWSEM, os.path.join(_PKG, "awsem.py"),
                   ["--pdb", pdb_file, "--output", awsem_csv, "--chain", chain],
                   "AWSEM")

    # 2. PottsMPNN
    if not _skip(potts_csv, "PottsMPNN"):
        _conda_run(_ENV_POTTS, os.path.join(_PKG, "pottsmpnn.py"),
                   ["--pdb", pdb_file, "--output", potts_csv, "--chain", chain],
                   "PottsMPNN")

    # 3. ESM1v
    if not _skip(esm1v_csv, "ESM1v"):
        esm1v_args = ["--sequence", sequence, "--output", esm1v_csv,
                      "--batch_size", str(batch_size)]
        if device:
            esm1v_args += ["--device", device]
        _conda_run(_ENV_ESM1V, os.path.join(_PKG, "esm1v.py"), esm1v_args, "ESM1v")

    # 4. Blend
    if not _skip(blend_csv, "Blend"):
        _conda_run(_ENV_AWSEM, os.path.join(_PKG, "blend.py"),
                   ["--awsem", awsem_csv, "--model2", potts_csv,
                    "--output", blend_csv, "--blend", blend_name],
                   "Blend")

    # 5. Dark energy
    if not _skip(de_csv, "Dark energy"):
        _conda_run(_ENV_AWSEM, os.path.join(_PKG, "disentangle.py"),
                   ["--blend", blend_csv, "--esm1v", esm1v_csv, "--output", de_csv],
                   "Dark energy")

    print(f"\n  Done: {de_csv}")
    return de_csv


def main():
    p = argparse.ArgumentParser(
        description="Blend and Disentangle: compute dark energy for a protein",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Single protein
    single = p.add_argument_group("Single protein")
    single.add_argument("--pdb",      help="PDB file (AlphaFold or experimental)")
    single.add_argument("--sequence", help="Protein sequence (single-letter AA codes)")
    single.add_argument("--name",     help="Protein identifier (default: PDB filename stem)")
    single.add_argument("--chain",    default="A", help="PDB chain (default: A)")

    # Small dataset
    batch = p.add_argument_group("Small dataset")
    batch.add_argument("--input_csv",
                       help="CSV with columns: protein_id, pdb_file, sequence [, chain]")

    # Shared
    p.add_argument("--output_dir", default="results", help="Output directory (default: results/)")
    p.add_argument("--blend", default="awsem_pottsMPNN",
                   help="Blend configuration (see params.py). Default: awsem_pottsMPNN")
    p.add_argument("--device",     default=None, help="cuda or cpu for ESM1v")
    p.add_argument("--batch_size", type=int, default=32, help="ESM1v mask batch size")

    args = p.parse_args()

    if args.input_csv:
        import pandas as pd
        df = pd.read_csv(args.input_csv)
        required = {"protein_id", "pdb_file", "sequence"}
        missing = required - set(df.columns)
        if missing:
            p.error(f"--input_csv is missing columns: {missing}")

        for _, row in df.iterrows():
            chain = row.get("chain", "A") or "A"
            run_protein(
                pdb_file=row["pdb_file"],
                sequence=row["sequence"],
                protein_id=row["protein_id"],
                output_dir=args.output_dir,
                chain=chain,
                blend_name=args.blend,
                device=args.device,
                batch_size=args.batch_size,
            )

    elif args.pdb and args.sequence:
        name = args.name or os.path.splitext(os.path.basename(args.pdb))[0]
        run_protein(
            pdb_file=args.pdb,
            sequence=args.sequence,
            protein_id=name,
            output_dir=args.output_dir,
            chain=args.chain,
            blend_name=args.blend,
            device=args.device,
            batch_size=args.batch_size,
        )

    else:
        p.error("Provide either --pdb + --sequence (single protein) or --input_csv (dataset).")


if __name__ == "__main__":
    main()
