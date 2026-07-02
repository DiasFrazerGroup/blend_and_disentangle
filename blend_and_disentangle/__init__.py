"""
blend_and_disentangle — Blend physics-based and inverse-folding models to
predict ΔΔG; disentangle structural stability from evolutionary pressure.

Modules:
    awsem        — AWSEM scoring from PDB structure (frustratometer)
    esm1v        — ESM1v masked-logit scoring from sequence (HuggingFace)
    pottsmpnn    — PottsMPNN ddG scoring from PDB structure
    blend        — Blend AWSEM + PottsMPNN into blend_ddG (ΔΔG)
    disentangle  — Compute dark energy (de_dark = kbTsel * psi_evo - de_fold)
"""
