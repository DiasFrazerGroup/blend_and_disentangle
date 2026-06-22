"""
blend_and_disentangle — core package for Galpern et al. 2025.

Modules:
    awsem        — AWSEM scoring from PDB structure (frustratometer)
    esm1v        — ESM1v masked-logit scoring from sequence (HuggingFace)
    pottsmpnn    — PottsMPNN ddG scoring from PDB structure
    blend        — Blend AWSEM + PottsMPNN into de_fold
    disentangle  — Compute dark energy (de_dark = kbTsel * psi_evo - de_fold)
"""
