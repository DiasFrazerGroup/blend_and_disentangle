#!/usr/bin/env python3
"""
ESM1v scoring for a single protein sequence.

Computes per-mutation evolutionary scores (psi_evo) using masked marginal
log-likelihoods from ESM1v (facebook/esm1v_t33_650M_UR90S_1).

Score formula (masked marginals):
  ESM1v_masked(i, m) = logits_masked[i, m] - logits_masked[i, wt]

This equals log p(x_i=m | x_masked) - log p(x_i=wt | x_masked).

Output CSV columns: position, wt_aa, mut_aa, ESM1v_masked

Reference: Meier et al. 2021 — "Language models enable zero-shot prediction
of the effects of mutations on protein function"
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

try:
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer
except ImportError:
    print("ERROR: torch / transformers not found. Install the package dependencies:")
    print("  pip install -e .        (from the repository root)")
    sys.exit(1)

MODEL_ID = "facebook/esm1v_t33_650M_UR90S_1"
STANDARD_AAS = "ACDEFGHIKLMNPQRSTVWY"


# =============================================================================
# Model loading
# =============================================================================

def load_model(model_id=MODEL_ID, device=None):
    """Load ESM1v from HuggingFace. Downloads weights on first call (~2.5 GB)."""
    from blend_and_disentangle.device import resolve_device

    device = resolve_device(device)
    print(f"  Loading {model_id} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForMaskedLM.from_pretrained(model_id).to(device)
    model.eval()
    return model, tokenizer, device


# =============================================================================
# Masked logits (recommended for variant effect prediction)
# =============================================================================

def _masked_logits_batch(seqs, positions, add_start, add_end,
                         model, tokenizer, device, batch_size):
    """Mask one position per sequence and return the model output logits at that
    masked position, processing the sequences in batches.

    Each input is a (sequence, position) pair: `positions[k]` is masked in `seqs[k]`.
    `add_start`/`add_end` flag whether to prepend the CLS token / append the EOS
    token (used by the windowing scheme for long proteins, where interior windows
    omit them). Returns an (n_inputs, vocab) array of per-position logits.
    """
    n = len(seqs)
    vocab = tokenizer.vocab_size
    logits_out = np.zeros((n, vocab), dtype=np.float32)

    mask_id = tokenizer.mask_token_id
    cls_id  = tokenizer.cls_token_id
    pad_id  = tokenizer.pad_token_id
    eos_id  = tokenizer.eos_token_id

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        b_seqs = seqs[start:end]
        b_pos  = positions[start:end]
        b_s    = add_start[start:end]
        b_e    = add_end[start:end]

        id_tensors, lengths = [], []
        for s, a_s, a_e in zip(b_seqs, b_s, b_e):
            raw = tokenizer(s, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
            ids = (([cls_id] if a_s else []) + raw.tolist() + ([eos_id] if a_e else []))
            t = torch.tensor(ids, dtype=torch.long, device=device)
            id_tensors.append(t)
            lengths.append(t.size(0))

        max_len = max(lengths)
        input_ids  = torch.full((len(b_seqs), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask  = torch.zeros((len(b_seqs), max_len), dtype=torch.long, device=device)
        for i, (t, ln) in enumerate(zip(id_tensors, lengths)):
            input_ids[i, :ln] = t
            attn_mask[i, :ln] = 1

        for offset, (pos, a_s) in enumerate(zip(b_pos, b_s)):
            input_ids[offset, pos + (1 if a_s else 0)] = mask_id

        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attn_mask)

        for offset, (pos, a_s) in enumerate(zip(b_pos, b_s)):
            logits_out[start + offset] = out.logits[offset, pos + (1 if a_s else 0)].cpu().numpy()

    return logits_out


def compute_masked_logits(seq, model, tokenizer, device, batch_size=32, max_len=1022):
    """Compute per-residue masked logits. Handles long proteins via centered windows."""
    L = len(seq)

    if L <= max_len:
        return _masked_logits_batch(
            [seq] * L, list(range(L)),
            [True] * L, [True] * L,
            model, tokenizer, device, batch_size,
        )

    # Centered window per position for long sequences
    half = max_len // 2
    seqs, positions, add_s, add_e = [], [], [], []
    for pos in range(L):
        w0 = max(0, pos - half)
        w1 = min(L, w0 + max_len)
        w0 = max(0, w1 - max_len)
        seqs.append(seq[w0:w1])
        positions.append(pos - w0)
        add_s.append(w0 == 0)
        add_e.append(w1 == L)

    return _masked_logits_batch(seqs, positions, add_s, add_e,
                                model, tokenizer, device, batch_size)


# =============================================================================
# Variant table
# =============================================================================

def _aa_token_ids(tokenizer):
    """Map each of the 20 standard amino-acid letters to its ESM1v vocabulary
    token id, so logits can be indexed by residue type."""
    return {aa: tokenizer.encode(aa, add_special_tokens=False)[0] for aa in STANDARD_AAS}


def build_variant_table(sequence, logits, tokenizer, col="ESM1v_masked"):
    """Build per-variant scores: score(i, m) = logits[i, token(m)] - logits[i, token(wt)]."""
    aa_ids = _aa_token_ids(tokenizer)
    rows = []
    for i, wt in enumerate(sequence):
        wt_id = aa_ids.get(wt)
        for mt in STANDARD_AAS:
            if mt == wt:
                continue
            score = float(logits[i, aa_ids[mt]] - logits[i, wt_id]) if wt_id is not None else 0.0
            rows.append({"position": i + 1, "wt_aa": wt, "mut_aa": mt, col: round(score, 6)})
    return pd.DataFrame(rows)


# =============================================================================
# Main entry point
# =============================================================================

def run_esm1v(sequence, output_csv, model_id=MODEL_ID, device=None, batch_size=32):
    """
    Score all single-amino-acid substitutions for a protein sequence with ESM1v.

    Args:
        sequence:    Protein sequence string (single-letter AA codes).
        output_csv:  Output CSV path.
        model_id:    HuggingFace model ID (default: ESM1v ensemble member 1).
        device:      "cuda", "mps", or "cpu" (auto: cuda → mps → cpu).
        batch_size:  Masked positions per forward pass.

    Returns:
        DataFrame with columns [position, wt_aa, mut_aa, ESM1v_masked].
    """
    model, tokenizer, device = load_model(model_id, device)

    print(f"  Sequence ({len(sequence)} aa): {sequence[:60]}{'...' if len(sequence) > 60 else ''}")
    print(f"  Computing masked logits (batch_size={batch_size})...")
    logits = compute_masked_logits(sequence, model, tokenizer, device, batch_size=batch_size)

    df = build_variant_table(sequence, logits, tokenizer)

    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"  Saved {len(df)} mutations -> {output_csv}")
    return df


def main():
    """Command-line entry point: score a sequence (or first FASTA record) with ESM1v."""
    p = argparse.ArgumentParser(description="Run ESM1v on a protein sequence")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--sequence", help="Protein sequence string")
    g.add_argument("--fasta",    help="FASTA file (first record used)")
    p.add_argument("--output",     required=True, help="Output CSV file")
    p.add_argument("--model_id",   default=MODEL_ID, help="HuggingFace model ID")
    p.add_argument("--device",     default=None,
                   help="cuda, mps, or cpu (auto: cuda → mps → cpu)")
    p.add_argument("--batch_size", type=int, default=32)
    args = p.parse_args()

    if args.fasta:
        from Bio import SeqIO
        seq = str(next(SeqIO.parse(args.fasta, "fasta")).seq)
    else:
        seq = args.sequence

    print(f"ESM1v scoring: {len(seq)} aa")
    run_esm1v(seq, args.output, model_id=args.model_id, device=args.device,
              batch_size=args.batch_size)


if __name__ == "__main__":
    main()
