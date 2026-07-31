#!/usr/bin/env python3
"""
run.py — Blend and Disentangle pipeline for a single protein or small dataset.

Blend AWSEM and IF models to predict folding energy changes (ΔΔG).
Computes dark energy for all single amino acid substitutions of a
protein, using AWSEM-PottsMPNN blend and ESM1v.

Activate the unified environment first:
    conda activate blend_and_disentangle

─── Single protein ────────────────────────────────────────────────────────────
With a local PDB file:
    python run.py --pdb AF-P04637-F1-model_v4.pdb
    python run.py --pdb AF-P04637-F1-model_v4.pdb --name TP53

Download AlphaFold structure automatically (requires internet):
    python run.py --uniprot P04637
    python run.py --uniprot P04637 --name TP53

─── Tune the blend weight λ ───────────────────────────────────────────────────
λ controls the weight on PottsMPNN (0 = pure AWSEM, 1 = pure PottsMPNN).
Default: λ = 0.6674 (paper optimum on megascale benchmark, n=189 proteins).

    python run.py --pdb AF-P04637-F1-model_v4.pdb --lambda 0.5
    python run.py --pdb AF-P04637-F1-model_v4.pdb --lambda 0.0   # AWSEM only
    python run.py --pdb AF-P04637-F1-model_v4.pdb --lambda 1.0   # PottsMPNN only

─── Dataset ───────────────────────────────────────────────────────────────────
CSV with columns: protein_id, pdb_file [, chain]
Or:               protein_id, uniprot_id [, chain]

    python run.py --input_csv proteins.csv
    python run.py --input_csv proteins.csv --output_dir results/ --lambda 0.5

─── Output ────────────────────────────────────────────────────────────────────
For each protein, one directory is created under --output_dir:

    results/TP53/
        awsem.csv                 AWSEM folding energy per mutation
        pottsmpnn.csv             PottsMPNN structural ddG per mutation
        esm1v.csv                 ESM1v masked-marginal score per mutation
        blend.csv                 Blended blend_ddG
        results.csv               Final: de_fold, psi_evo, kbTsel, de_dark
        results_Tsel.json         kbTsel and Tsel_K calibration constants

Each step is skipped if its output file already exists (safe to resume).
"""

import argparse
import os
import sys

import pandas as pd
import requests

from blend_and_disentangle.awsem import run_awsem
from blend_and_disentangle.pottsmpnn import run_pottsmpnn
from blend_and_disentangle.esm1v import run_esm1v
from blend_and_disentangle.blend import blend
from blend_and_disentangle.disentangle import compute_dark_energy


# ── AlphaFold download ────────────────────────────────────────────────────────

def download_alphafold(uniprot_id, out_dir=".", fragment=1):
    """
    Download the latest AlphaFold PDB for a UniProt ID.

    Tries model versions 4, 3, 2 in order; takes the first that exists.
    Returns the local path to the downloaded file.
    """
    os.makedirs(out_dir, exist_ok=True)
    for version in (6, 4, 3, 2):  # try latest first; extend leftward as new DB versions release
        fname = f"AF-{uniprot_id}-F{fragment}-model_v{version}.pdb"
        url = f"https://alphafold.ebi.ac.uk/files/{fname}"
        r = requests.get(url, timeout=30)
        if r.status_code == 200:
            path = os.path.join(out_dir, fname)
            with open(path, "w") as fh:
                fh.write(r.text)
            print(f"  Downloaded: {url} → {path}")
            return path
    raise ValueError(
        f"AlphaFold structure not found for {uniprot_id} "
        f"(tried versions 6, 4, 3, 2 for fragment F{fragment})."
    )


# ── Pipeline ──────────────────────────────────────────────────────────────────

def _skip(path, label):
    """Return True (and print a notice) if `path` already exists, so the caller
    can skip recomputing that step — this is what makes interrupted runs resumable."""
    if os.path.exists(path):
        print(f"  [skip] {label}: {path}")
        return True
    return False


def run_protein(pdb_file, protein_id, output_dir,
                chain="A", blend_name="awsem_pottsMPNN", lambda_val=None,
                device=None, batch_size=32):
    """Run the full pipeline for one protein."""
    import frustratometer

    out = os.path.join(output_dir, protein_id)
    os.makedirs(out, exist_ok=True)

    awsem_csv = os.path.join(out, "awsem.csv")
    potts_csv = os.path.join(out, "pottsmpnn.csv")
    esm1v_csv = os.path.join(out, "esm1v.csv")
    blend_csv = os.path.join(out, "blend.csv")
    de_csv    = os.path.join(out, "results.csv")

    sequence = frustratometer.pdb.get_sequence(pdb_file, chain=chain)

    print(f"\n{'#'*60}")
    print(f"  Protein:  {protein_id}")
    print(f"  PDB:      {pdb_file}")
    print(f"  Sequence: {len(sequence)} aa")
    print(f"  λ:        {lambda_val if lambda_val is not None else '0.6674 (default)'}")
    print(f"  Output:   {out}")
    print(f"{'#'*60}")

    if not _skip(awsem_csv, "AWSEM"):
        run_awsem(pdb_file, awsem_csv, chain=chain)

    if not _skip(potts_csv, "PottsMPNN"):
        run_pottsmpnn(pdb_file, potts_csv, chain=chain, device=device)

    if not _skip(esm1v_csv, "ESM1v"):
        run_esm1v(sequence, esm1v_csv, device=device, batch_size=batch_size)

    if not _skip(blend_csv, "Blend"):
        blend(awsem_csv, potts_csv, blend_csv,
              blend_name=blend_name, lambda_val=lambda_val)

    if not _skip(de_csv, "Dark energy"):
        compute_dark_energy(blend_csv, esm1v_csv, de_csv)

    print(f"\n  Done: {de_csv}")
    return de_csv


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    """Parse command-line arguments and dispatch to run_protein() for either a
    single protein (--pdb/--uniprot) or every row of a dataset CSV (--input_csv)."""
    p = argparse.ArgumentParser(
        description="Blend and Disentangle: compute dark energy for a protein",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Input options (single protein)
    inp = p.add_argument_group("Input (single protein — use one of --pdb or --uniprot)")
    inp.add_argument("--pdb",     help="Path to PDB file (AlphaFold or experimental)")
    inp.add_argument("--uniprot", help="UniProt ID — AlphaFold structure downloaded automatically")
    inp.add_argument("--name",    help="Protein identifier for output directory name "
                                       "(default: stem of --pdb filename or --uniprot ID)")
    inp.add_argument("--chain",   default="A", help="PDB chain (default: A)")

    # Dataset
    p.add_argument("--input_csv",
                   help="CSV with columns: protein_id, pdb_file [or uniprot_id], [chain]")

    # Parameters
    params = p.add_argument_group("Parameters")
    params.add_argument("--lambda", dest="lambda_val", type=float, default=None,
                        metavar="LAMBDA",
                        help="Blend weight on PottsMPNN (0=pure AWSEM, 1=pure PottsMPNN; "
                             "default: 0.6674, paper-optimised on megascale benchmark)")
    params.add_argument("--blend", default="awsem_pottsMPNN",
                        help="Blend preset from params.py (default: awsem_pottsMPNN). "
                             "--lambda overrides the preset's lambda if both are given.")
    params.add_argument("--device",     default=None,
                        help="PyTorch device: cuda, mps, or cpu "
                             "(auto: cuda → mps → cpu)")
    params.add_argument("--batch_size", type=int, default=32,
                        help="ESM1v mask batch size (default: 32)")

    # Output
    p.add_argument("--output_dir", default="results",
                   help="Root output directory (default: results/)")
    p.add_argument("--pdb_dir", default="pdbs",
                   help="Directory to save downloaded AlphaFold PDB files "
                        "(default: pdbs/; only used with --uniprot or uniprot_id CSV column)")

    args = p.parse_args()

    shared = dict(
        blend_name  = args.blend,
        lambda_val  = args.lambda_val,
        device      = args.device,
        batch_size  = args.batch_size,
    )

    if args.input_csv:
        df = pd.read_csv(args.input_csv)
        if "protein_id" not in df.columns:
            p.error("--input_csv must have a 'protein_id' column.")
        if "pdb_file" not in df.columns and "uniprot_id" not in df.columns:
            p.error("--input_csv must have either a 'pdb_file' or 'uniprot_id' column.")

        for _, row in df.iterrows():
            pdb_file = row.get("pdb_file", None)
            if pd.isna(pdb_file) or not pdb_file:
                pdb_file = download_alphafold(row["uniprot_id"], out_dir=args.pdb_dir)
            run_protein(
                pdb_file   = pdb_file,
                protein_id = row["protein_id"],
                output_dir = args.output_dir,
                chain      = row.get("chain", "A") or "A",
                **shared,
            )

    elif args.pdb or args.uniprot:
        if args.uniprot and not args.pdb:
            args.pdb = download_alphafold(args.uniprot, out_dir=args.pdb_dir)
        if not os.path.exists(args.pdb):
            p.error(f"PDB file not found: {args.pdb}")

        name = args.name or (
            args.uniprot if args.uniprot
            else os.path.splitext(os.path.basename(args.pdb))[0]
        )
        run_protein(
            pdb_file   = args.pdb,
            protein_id = name,
            output_dir = args.output_dir,
            chain      = args.chain,
            **shared,
        )

    else:
        p.error("Provide --pdb, --uniprot, or --input_csv.")


if __name__ == "__main__":
    main()
