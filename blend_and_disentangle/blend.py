#!/usr/bin/env python3
"""
Blend AWSEM and PottsMPNN scores into a single structural energy estimate (blend_ddG).

Blend formula:
  blend_ddG = scale_awsem * weight_awsem * AWSEM
            + scale_model2 * weight_model2 * model2_score

Scale factors bring each model's raw scores into kcal/mol-comparable units
(1 / avg_std over human subset). Weights are the optimal Pearson-correlation
lambdas from the megascale benchmark (natural proteins, n=189).

Default blend: AWSEM + PottsMPNN
  blend_ddG = 0.07782 * 0.3326 * AWSEM + 0.29326 * 0.6674 * PottsMPNN_ddG

The dark energy step (disentangle.py) then applies DE_FOLD_SCALE = 0.9777 to
blend_ddG to produce de_fold (see params.py for all validated parameters).

Only mutations present in both model CSVs are retained (inner join on
position, wt_aa, mut_aa).

Output CSV columns: position, wt_aa, mut_aa, blend_ddG
"""

import argparse
import os

import pandas as pd

from blend_and_disentangle.params import BLENDS, DEFAULT_BLEND

_KEYS  = ["position", "wt_aa", "mut_aa"]
_DTYPE = {"position": int, "wt_aa": str, "mut_aa": str}


def blend(awsem_csv, model2_csv, output_csv, blend_name=DEFAULT_BLEND,
          awsem_col="AWSEM", model2_col=None, lambda_val=None):
    """
    Blend AWSEM and a second structural model into blend_ddG.

    Args:
        awsem_csv:   CSV from awsem.py (columns: position, wt_aa, mut_aa, AWSEM).
        model2_csv:  CSV from pottsmpnn.py or another structural model.
        output_csv:  Output CSV path.
        blend_name:  Key into params.BLENDS (default: "awsem_pottsMPNN").
        awsem_col:   Score column name in AWSEM CSV (default: "AWSEM").
        model2_col:  Score column name in model2 CSV (default: from params.BLENDS).
        lambda_val:  Override blend weight on model2 (0=pure AWSEM, 1=pure model2).
                     Overrides the lambda stored in BLENDS[blend_name].

    Returns:
        DataFrame with columns [position, wt_aa, mut_aa, blend_ddG].
    """
    spec = BLENDS[blend_name]
    if model2_col is None:
        model2_col = spec["model2_col"]

    scale_awsem  = spec["scale_awsem"]
    scale_m2     = spec["scale_model2"]

    if lambda_val is not None:
        if not 0.0 <= lambda_val <= 1.0:
            raise ValueError(f"lambda must be in [0, 1], got {lambda_val}")
        weight_m2    = lambda_val
        weight_awsem = 1.0 - lambda_val
    else:
        weight_awsem = spec["weight_awsem"]
        weight_m2    = spec["weight_model2"]

    print(f"  Blend: {blend_name}  (λ={weight_m2:.4f})")
    print(f"    Formula: blend_ddG = {scale_awsem}×{weight_awsem:.4f}×AWSEM "
          f"+ {scale_m2}×{weight_m2:.4f}×{model2_col}")

    df_awsem = pd.read_csv(awsem_csv,  dtype=_DTYPE)
    df_m2    = pd.read_csv(model2_csv, dtype=_DTYPE)

    # Normalise positions to 1-based (guard against PDB ATOM residue numbering)
    for df, name in [(df_awsem, "AWSEM"), (df_m2, spec["model2"])]:
        pos_min = int(df["position"].min())
        if pos_min != 1:
            print(f"  [{name}] position min={pos_min}, normalising to 1-based")
            df["position"] = df["position"] - (pos_min - 1)

    merged = df_awsem[_KEYS + [awsem_col]].merge(
        df_m2[_KEYS + [model2_col]], on=_KEYS, how="inner"
    )

    n_common = len(merged)
    if n_common < min(len(df_awsem), len(df_m2)):
        print(f"  Warning: inner join kept {n_common} / "
              f"{min(len(df_awsem), len(df_m2))} mutations")

    merged["blend_ddG"] = (
        scale_awsem * weight_awsem * merged[awsem_col]
        + scale_m2  * weight_m2   * merged[model2_col]
    )

    df_out = merged[_KEYS + ["blend_ddG"]].sort_values(_KEYS).reset_index(drop=True)

    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    df_out.to_csv(output_csv, index=False)
    print(f"  Saved {len(df_out)} blended mutations -> {output_csv}")
    print(f"  blend_ddG: mean={df_out['blend_ddG'].mean():.4f}  "
          f"std={df_out['blend_ddG'].std():.4f}")
    return df_out


def main():
    """Command-line entry point: blend an AWSEM CSV and a second-model CSV into blend_ddG."""
    blend_choices = list(BLENDS.keys())
    p = argparse.ArgumentParser(
        description="Blend AWSEM and a structural model into blend_ddG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Available blend names:\n" + "\n".join(
            f"  {k}: {v['description']}" for k, v in BLENDS.items()
        ),
    )
    p.add_argument("--awsem",    required=True, help="AWSEM CSV (from awsem.py)")
    p.add_argument("--model2",   required=True, help="Second model CSV (e.g. from pottsmpnn.py)")
    p.add_argument("--output",   required=True, help="Output blend CSV")
    p.add_argument("--blend",    default=DEFAULT_BLEND, choices=blend_choices,
                   help=f"Blend configuration from params.py (default: {DEFAULT_BLEND})")
    p.add_argument("--model2_col", default=None,
                   help="Score column in model2 CSV (default: from params.BLENDS)")
    args = p.parse_args()

    blend(args.awsem, args.model2, args.output,
          blend_name=args.blend, model2_col=args.model2_col)


if __name__ == "__main__":
    main()
