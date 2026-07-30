#!/usr/bin/env python3
"""
AWSEM scoring for a single protein structure.

Uses the frustratometer package (galpern2025 branch) to compute per-mutation
folding energy costs from a PDB file. No external binaries required.

Output CSV columns: position, wt_aa, mut_aa, AWSEM
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

try:
    import frustratometer
    from frustratometer import Structure, AWSEM
except ImportError:
    print("ERROR: frustratometer not found. Install the package dependencies:")
    print("  pip install -e .        (from the repository root)")
    sys.exit(1)

from blend_and_disentangle.params import (
    AWSEM_RESCALING,
    AWSEM_K_ELECTROSTATICS,
    AWSEM_MIN_SEQ_SEP_RHO,
    AWSEM_MIN_SEQ_SEP_CONTACT,
)

_AA = "ACDEFGHIKLMNPQRSTVWY"

# No rescaling on the raw matrix — scale is applied in the blend step (SCALE_AWSEM = 0.07782).
# See params.py for the full calibration chain.
DEFAULT_RESCALING = AWSEM_RESCALING


def run_awsem(pdb_file, output_csv, chain="A", rescaling=DEFAULT_RESCALING,
              model_name="AWSEM"):
    """
    Score all single-amino-acid substitutions for a protein structure with AWSEM.

    Args:
        pdb_file:    Path to PDB file (AlphaFold or experimental).
        output_csv:  Output CSV path.
        chain:       PDB chain identifier (default "A").
        rescaling:   Scale factor applied to the AWSEM fluctuation matrix.
        model_name:  Column name in output CSV.

    Returns:
        DataFrame with columns [position, wt_aa, mut_aa, {model_name}].
    """
    if not os.path.exists(pdb_file):
        raise FileNotFoundError(f"PDB file not found: {pdb_file}")

    seq = frustratometer.pdb.get_sequence(pdb_file, chain=chain)
    print(f"  Sequence ({len(seq)} aa): {seq[:60]}{'...' if len(seq) > 60 else ''}")

    structure = Structure(pdb_file, chain=chain, repair_pdb=False)
    model = AWSEM(
        structure,
        k_electrostatics=AWSEM_K_ELECTROSTATICS,
        min_sequence_separation_rho=AWSEM_MIN_SEQ_SEP_RHO,
        min_sequence_separation_contact=AWSEM_MIN_SEQ_SEP_CONTACT,
    )

    print("  Computing AWSEM fluctuation matrix...")
    fold_matrix = model.decoy_fluctuation()[:, 1:] * rescaling
    print(f"  Matrix shape: {fold_matrix.shape}")

    pdb_seqix = structure.structure.select("name CA").getResnums()
    df = _make_table(fold_matrix, seq, pdb_seqix, model_name)

    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"  Saved {len(df)} mutations -> {output_csv}")
    return df


def _make_table(fold_matrix, seq, positions, col):
    """Reshape the (L, 20) AWSEM energy-change matrix into a long-format
    per-mutation table, one row per single substitution (wild type excluded).
    `positions` are the PDB residue numbers of the CA atoms."""
    records = []
    for i in range(len(seq)):
        wt = seq[i]
        for j, mut in enumerate(_AA):
            if wt != mut:
                records.append({
                    "position": int(positions[i]),
                    "wt_aa":    wt,
                    "mut_aa":   mut,
                    col:        float(fold_matrix[i, j]),
                })
    return pd.DataFrame(records)


def main():
    """Command-line entry point: score one PDB file with AWSEM and write a CSV."""
    p = argparse.ArgumentParser(description="Run AWSEM on a single PDB file")
    p.add_argument("--pdb",       required=True, help="Input PDB file")
    p.add_argument("--output",    required=True, help="Output CSV file")
    p.add_argument("--chain",     default="A",   help="PDB chain (default: A)")
    p.add_argument("--rescaling", type=float, default=DEFAULT_RESCALING,
                   help=f"AWSEM rescaling factor (default: {DEFAULT_RESCALING})")
    args = p.parse_args()

    print(f"AWSEM scoring: {args.pdb}")
    run_awsem(args.pdb, args.output, chain=args.chain, rescaling=args.rescaling)


if __name__ == "__main__":
    main()
