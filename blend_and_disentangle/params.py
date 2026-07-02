"""
Validated numerical parameters for the Blend and Disentangle pipeline.

All values are derived from the megascale benchmark (natural proteins scope,
n=189, Pearson correlation optimization) as reported in Galpern et al.
(manuscript in preparation).

BLEND FORMULA
-------------
  blend_ddG = scale_awsem * weight_awsem * AWSEM
            + scale_model2 * weight_model2 * model2_score

  de_fold = DE_FOLD_SCALE * blend_ddG

DARK ENERGY
-----------
  de_fold  = folding energy change (from blended structure models)
  psi_evo  = PSI_EVO_SCALE * ESM1v_masked   # evolutionary score (sign flip)

  kbTsel              = std(de_fold) / std(psi_evo)
  Tsel                = kbTsel / KB
  evolutionary energy = kbTsel * psi_evo    # evolutionary energy change
  de_dark             = kbTsel * psi_evo - de_fold   # dark energy change
"""

# ─────────────────────────────────────────────────────────────────────────────
# Physical calibration scales  (1 / avg_std over human subset per model)
# These bring each model's raw scores into kcal/mol-comparable units.
# ─────────────────────────────────────────────────────────────────────────────

# AWSEM: 1 / avg_std(AWSEM scores over human subset) = 1 / 12.8504
SCALE_AWSEM = 0.07782

# PottsMPNN: 1 / avg_std(PottsMPNN_ddG over human subset) = 1 / 3.4098
SCALE_POTTSMPNN = 0.29326

# ESM-IF (raw logits, sign flipped in blend)
SCALE_ESMIF_RAW = -0.21925

# ESM-IF (ddG-corrected, sign flipped in blend)
SCALE_ESMIF_DDG = -0.21329

# ProteinMPNN (raw, sign flipped in blend)
SCALE_PROTEINMPNN_RAW = -0.51201

# ProteinMPNN (ddG, sign flipped in blend)
SCALE_PROTEINMPNN_DDG = -0.46049


# ─────────────────────────────────────────────────────────────────────────────
# Optimal blend weights (lambda)
# Optimised by Pearson correlation on natural proteins (megascale, n=189).
# Lambda is the weight on model2; weight_awsem = 1 - lambda.
#
# blend_ddG = scale_awsem * (1-lambda) * AWSEM + scale_model2 * lambda * model2
# ─────────────────────────────────────────────────────────────────────────────

BLENDS = {
    # name: (lambda, weight_awsem, scale_awsem, weight_model2, scale_model2, model2_col)
    "awsem_pottsMPNN": {
        "lambda":          0.6674,
        "weight_awsem":    0.3326,  # 1 - lambda
        "scale_awsem":     SCALE_AWSEM,
        "weight_model2":   0.6674,
        "scale_model2":    SCALE_POTTSMPNN,
        "model2":          "pottsMPNN",
        "model2_col":      "PottsMPNN_ddG",
        "description":     "AWSEM + PottsMPNN (primary blend in paper)",
    },
    "awsem_esmif_ddg": {
        "lambda":          0.6642,
        "weight_awsem":    0.3358,
        "scale_awsem":     SCALE_AWSEM,
        "weight_model2":   0.6642,
        "scale_model2":    SCALE_ESMIF_DDG,
        "model2":          "esmif",
        "model2_col":      "ESMif_corrected",
        "description":     "AWSEM + ESM-IF (ddG-corrected)",
    },
    "awsem_esmif_raw": {
        "lambda":          0.6078,
        "weight_awsem":    0.3922,
        "scale_awsem":     SCALE_AWSEM,
        "weight_model2":   0.6078,
        "scale_model2":    SCALE_ESMIF_RAW,
        "model2":          "esmif",
        "model2_col":      "ESMif",
        "description":     "AWSEM + ESM-IF (raw)",
    },
    "awsem_proteinmpnn_ddg": {
        "lambda":          0.6711,
        "weight_awsem":    0.3289,
        "scale_awsem":     SCALE_AWSEM,
        "weight_model2":   0.6711,
        "scale_model2":    SCALE_PROTEINMPNN_DDG,
        "model2":          "proteinmpnn",
        "model2_col":      "ProteinMPNN_ddG",
        "description":     "AWSEM + ProteinMPNN (ddG)",
    },
    "awsem_proteinmpnn_raw": {
        "lambda":          0.5856,
        "weight_awsem":    0.4144,
        "scale_awsem":     SCALE_AWSEM,
        "weight_model2":   0.5856,
        "scale_model2":    SCALE_PROTEINMPNN_RAW,
        "model2":          "proteinmpnn",
        "model2_col":      "ProteinMPNN",
        "description":     "AWSEM + ProteinMPNN (raw)",
    },
}

# Default blend used in the paper (AWSEM + PottsMPNN)
DEFAULT_BLEND = "awsem_pottsMPNN"


# ─────────────────────────────────────────────────────────────────────────────
# Dark energy parameters
# ─────────────────────────────────────────────────────────────────────────────

# Scale applied to blend_ddG to produce de_fold.
# = avg std(Exp_ddG) over natural proteins (megascale benchmark, n=189).
# Converts blend units to experimental kcal/mol scale.
DE_FOLD_SCALE = 0.9777

# Sign flip: higher ESM1v score = more evolutionarily favoured = lower cost
PSI_EVO_SCALE = -1.0

# Boltzmann constant [kcal / mol / K]
KB = 0.001985875


# ─────────────────────────────────────────────────────────────────────────────
# AWSEM model parameters
# ─────────────────────────────────────────────────────────────────────────────

# No per-matrix rescaling — scale is applied in the blend step via SCALE_AWSEM.
AWSEM_RESCALING          = 1.0
AWSEM_K_ELECTROSTATICS   = 0.0
AWSEM_MIN_SEQ_SEP_RHO    = 3
AWSEM_MIN_SEQ_SEP_CONTACT = 2
