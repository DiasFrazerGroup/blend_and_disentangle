#!/usr/bin/env python3
"""
PottsMPNN scoring for a single protein structure.

Runs a deep mutational scan (all single amino acid substitutions) using PottsMPNN
and outputs per-mutation ddG predictions.

Model weights: external_models/PottsMPNN/vanilla_model_weights/pottsmpnn_20.pt
Source code:   external_models/PottsMPNN/ (committed in this repository)

Output CSV columns: position, wt_aa, mut_aa, PottsMPNN_ddG
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

_AA = list("ACDEFGHIKLMNPQRSTVWY")

# Default model config matching Galpern et al. (manuscript in preparation)
_MODEL_CONFIG = {
    "vocab":      21,
    "hidden_dim": 128,
    "potts_dim":  400,
    "num_layers": 3,
    "num_edges":  48,
}

_INFERENCE_CONFIG = {
    "ddG":        True,
    "mean_norm":  False,
    "max_tokens": 20000,
    "skip_gaps":  True,
    "filter":     False,
    "noise":      0.0,
}


def _get_pottsmpnn_dir():
    """Resolve external_models/PottsMPNN/ relative to this file."""
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(here)
    return os.path.join(repo_root, "external_models", "PottsMPNN")


def load_model(pottsmpnn_dir=None, device=None):
    """
    Load PottsMPNN model from the committed model weights.

    Args:
        pottsmpnn_dir: Path to external_models/PottsMPNN/ (auto-detected if None).
        device:        "cuda", "mps", or "cpu" (auto: cuda → mps → cpu).

    Returns:
        (model, cfg_obj, device) tuple.
    """
    import torch
    from omegaconf import OmegaConf
    from blend_and_disentangle.device import resolve_device

    device = resolve_device(device)
    if pottsmpnn_dir is None:
        pottsmpnn_dir = _get_pottsmpnn_dir()

    if pottsmpnn_dir not in sys.path:
        sys.path.insert(0, pottsmpnn_dir)

    from potts_mpnn_utils import PottsMPNN

    weights_path = os.path.join(pottsmpnn_dir, "vanilla_model_weights", "pottsmpnn_20.pt")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"PottsMPNN weights not found: {weights_path}\n"
            f"Expected at external_models/PottsMPNN/vanilla_model_weights/pottsmpnn_20.pt"
        )

    print(f"  Loading PottsMPNN from {weights_path} on {device}...")
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)

    mc = _MODEL_CONFIG
    ic = _INFERENCE_CONFIG
    model = PottsMPNN(
        ca_only=False,
        num_letters=mc["vocab"],
        vocab=mc["vocab"],
        node_features=mc["hidden_dim"],
        edge_features=mc["hidden_dim"],
        hidden_dim=mc["hidden_dim"],
        potts_dim=mc["potts_dim"],
        num_encoder_layers=mc["num_layers"],
        num_decoder_layers=mc["num_layers"],
        k_neighbors=mc["num_edges"],
        augment_eps=ic["noise"],
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.eval()
    model = model.to(device)
    for p in model.parameters():
        p.requires_grad = False

    cfg_obj = OmegaConf.create({
        "dev": device,
        "model":     {"vocab": mc["vocab"]},
        "inference": ic,
    })

    return model, cfg_obj, device


def score_protein(pdb_file, model, cfg_obj, pottsmpnn_dir, chain="A"):
    """
    Score all single amino acid substitutions for one protein.

    Args:
        pdb_file:      Path to PDB file.
        model:         Loaded PottsMPNN model.
        cfg_obj:       OmegaConf config object from load_model().
        pottsmpnn_dir: Path to external_models/PottsMPNN/.
        chain:         PDB chain identifier.

    Returns:
        DataFrame with columns [position, wt_aa, mut_aa, PottsMPNN_ddG].
    """
    from potts_mpnn_utils import parse_PDB
    from run_utils import score_seqs

    ic = _INFERENCE_CONFIG
    pdb_data = parse_PDB(pdb_file, input_chain_list=[chain], skip_gaps=ic["skip_gaps"])
    wt_seq = pdb_data[0]["seq"]
    print(f"  Sequence ({len(wt_seq)} aa): {wt_seq[:60]}{'...' if len(wt_seq) > 60 else ''}")

    positions, wt_aas, mut_aas, mut_seqs = _generate_dms(wt_seq)
    print(f"  Generated {len(mut_seqs)} single mutants")

    nrgs = np.full(len(mut_seqs), np.nan)
    scores, _, _ = score_seqs(model, cfg_obj, pdb_data, nrgs, np.array(mut_seqs))
    scores = scores.squeeze(0).cpu().numpy()

    return pd.DataFrame({
        "position":      positions,
        "wt_aa":         wt_aas,
        "mut_aa":        mut_aas,
        "PottsMPNN_ddG": scores,
    })


def _generate_dms(wt_seq):
    """Enumerate the full single-mutant deep mutational scan of a sequence.

    For every position and every alternative amino acid, build the full mutant
    sequence. Gap/unknown residues ("-", "X") are skipped. Returns parallel lists
    (position [1-based], wt_aa, mut_aa, mutant_sequence)."""
    positions, wt_aas, mut_aas, mut_seqs = [], [], [], []
    for i, wt in enumerate(wt_seq):
        if wt in ("-", "X"):
            continue
        for mut in _AA:
            if mut != wt:
                positions.append(i + 1)
                wt_aas.append(wt)
                mut_aas.append(mut)
                mut_seqs.append(wt_seq[:i] + mut + wt_seq[i + 1:])
    return positions, wt_aas, mut_aas, mut_seqs


def run_pottsmpnn(pdb_file, output_csv, chain="A", pottsmpnn_dir=None, device=None):
    """
    Score all single-amino-acid substitutions for a protein structure with PottsMPNN.

    Args:
        pdb_file:      Path to PDB file.
        output_csv:    Output CSV path.
        chain:         PDB chain identifier (default "A").
        pottsmpnn_dir: Path to external_models/PottsMPNN/ (auto-detected if None).
        device:        "cuda", "mps", or "cpu" (auto: cuda → mps → cpu).

    Returns:
        DataFrame with columns [position, wt_aa, mut_aa, PottsMPNN_ddG].
    """
    if not os.path.exists(pdb_file):
        raise FileNotFoundError(f"PDB file not found: {pdb_file}")

    if pottsmpnn_dir is None:
        pottsmpnn_dir = _get_pottsmpnn_dir()

    model, cfg_obj, device = load_model(pottsmpnn_dir, device)
    df = score_protein(pdb_file, model, cfg_obj, pottsmpnn_dir, chain=chain)

    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"  Saved {len(df)} mutations -> {output_csv}")
    return df


def main():
    """Command-line entry point: score one PDB file with PottsMPNN and write a CSV."""
    p = argparse.ArgumentParser(description="Run PottsMPNN on a single PDB file")
    p.add_argument("--pdb",    required=True, help="Input PDB file")
    p.add_argument("--output", required=True, help="Output CSV file")
    p.add_argument("--chain",  default="A",   help="PDB chain (default: A)")
    p.add_argument("--pottsmpnn_dir", default=None,
                   help="Path to external_models/PottsMPNN/ (auto-detected)")
    p.add_argument("--device", default=None,
                   help="cuda, mps, or cpu (auto: cuda → mps → cpu)")
    args = p.parse_args()

    print(f"PottsMPNN scoring: {args.pdb}")
    run_pottsmpnn(args.pdb, args.output, chain=args.chain,
                  pottsmpnn_dir=args.pottsmpnn_dir, device=args.device)


if __name__ == "__main__":
    main()
