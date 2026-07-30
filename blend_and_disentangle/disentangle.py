#!/usr/bin/env python3
"""
Compute dark energy: disentangle folding energy from evolutionary energy.

Theory (Galpern et al., manuscript in preparation):
  de_fold  = folding energy change (from blended structure models)
  psi_evo  = evolutionary score (from ESM1v, sign-flipped)

  kbTsel              = std(de_fold) / std(psi_evo)   [calibration constant]
  Tsel                = kbTsel / kb                    [selection temperature, K]
  evolutionary energy = kbTsel * psi_evo                [evolutionary energy change]
  de_dark             = kbTsel * psi_evo - de_fold      [dark energy change]

Interpretation:
  de_dark > 0: evolutionary energy exceeds folding energy (dark energy regime)
  de_dark < 0: folding energy exceeds evolutionary energy

Output CSV columns: position, wt_aa, mut_aa, de_fold, psi_evo, kbTsel, de_dark
Output JSON:        kbTsel, Tsel_K, std_de_fold, std_psi_evo, n_mutations
"""

import argparse
import json
import os

import pandas as pd

from blend_and_disentangle.params import DE_FOLD_SCALE, PSI_EVO_SCALE, KB

_KEYS  = ["position", "wt_aa", "mut_aa"]
_DTYPE = {"position": int, "wt_aa": str, "mut_aa": str}
_KB    = KB  # 0.001985875 kcal/(mol·K)


def compute_dark_energy(blend_csv, esm1v_csv, output_csv,
                        scale_de_fold=DE_FOLD_SCALE, scale_psi_evo=PSI_EVO_SCALE,
                        de_fold_col="blend_ddG", esm1v_col="ESM1v_masked"):
    """
    Compute dark energy for a single protein.

    Args:
        blend_csv:     CSV from blend.py (columns: position, wt_aa, mut_aa, de_fold).
        esm1v_csv:     CSV from esm1v.py (columns: position, wt_aa, mut_aa, ESM1v_masked).
        output_csv:    Output CSV path.
        scale_de_fold: Scale applied to blend_ddG to produce de_fold
                       (default DE_FOLD_SCALE=0.9777 = avg std(Exp_ddG), megascale n=189).
        scale_psi_evo: Scale applied to ESM1v column (default -1.0, sign flip for psi_evo).
        de_fold_col:   Column name for folding energy in blend CSV (default: blend_ddG).
        esm1v_col:     Column name for evolutionary score in ESM1v CSV.

    Returns:
        (df_out, tsel_info) where df_out has dark energy columns and
        tsel_info is a dict with kbTsel, Tsel_K, etc.
    """
    df_fold = pd.read_csv(blend_csv,  dtype=_DTYPE)
    df_evo  = pd.read_csv(esm1v_csv,  dtype=_DTYPE)

    df = df_fold[_KEYS + [de_fold_col]].merge(
        df_evo[_KEYS + [esm1v_col]], on=_KEYS, how="inner"
    )

    n_fold = len(df_fold)
    n_evo  = len(df_evo)
    n_join = len(df)
    if n_join < min(n_fold, n_evo):
        print(f"  Warning: inner join reduced {n_fold} + {n_evo} -> {n_join} mutations")

    if n_join == 0:
        raise ValueError("No mutations in common between de_fold and ESM1v sources.")

    df["de_fold"] = scale_de_fold * df[de_fold_col]
    df["psi_evo"] = scale_psi_evo * df[esm1v_col]

    std_fold = float(df["de_fold"].std(ddof=1))
    std_evo  = float(df["psi_evo"].std(ddof=1))

    if std_evo == 0.0:
        raise ValueError("std(psi_evo) == 0; cannot calibrate kbTsel. "
                         "Check that ESM1v produced non-constant scores.")

    kbTsel = std_fold / std_evo
    Tsel   = kbTsel / _KB

    df["kbTsel"]  = kbTsel
    df["de_dark"] = kbTsel * df["psi_evo"] - df["de_fold"]

    print(f"  kbTsel = {kbTsel:.4f} kcal/mol  |  Tsel = {Tsel:.1f} K")
    print(f"  de_dark: mean={df['de_dark'].mean():.4f}  "
          f"std={df['de_dark'].std():.4f}  "
          f"range=[{df['de_dark'].min():.4f}, {df['de_dark'].max():.4f}]")

    out_cols = _KEYS + ["de_fold", "psi_evo", "kbTsel", "de_dark"]
    df_out = df[out_cols].sort_values(_KEYS).reset_index(drop=True)

    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    df_out.to_csv(output_csv, index=False)
    print(f"  Saved {len(df_out)} mutations -> {output_csv}")

    tsel_info = {
        "kbTsel":       kbTsel,
        "Tsel_K":       Tsel,
        "n_mutations":  n_join,
        "std_de_fold":  std_fold,
        "std_psi_evo":  std_evo,
        "kb":           _KB,
    }

    from pathlib import Path as _Path
    json_out = str(_Path(output_csv).with_suffix("") ) + "_Tsel.json"
    with open(json_out, "w") as fh:
        json.dump(tsel_info, fh, indent=2)
    print(f"  Saved kbTsel info -> {json_out}")

    return df_out, tsel_info


def main():
    """Command-line entry point: compute dark energy from a blend CSV and an ESM1v CSV."""
    p = argparse.ArgumentParser(description="Compute dark energy from blend + ESM1v")
    p.add_argument("--blend",  required=True, help="Blend CSV (from blend.py)")
    p.add_argument("--esm1v",  required=True, help="ESM1v CSV (from esm1v.py)")
    p.add_argument("--output", required=True, help="Output dark energy CSV")
    args = p.parse_args()

    compute_dark_energy(args.blend, args.esm1v, args.output)


if __name__ == "__main__":
    main()
