# Stage II — SPIN (Scale-crossed Paste INjection)

FSDA (Stage I) adds nighttime *appearance* diversity, but rare classes stay rare:
the detector still sees too few small nighttime bicycles. SPIN closes this gap with
a training-data-only injection pipeline — no detector changes, zero extra inference
cost.

## Pipeline (one injected sample)

1. **Rare-class day pool** — daytime boxes of the scarce classes
   (bicycle / bus / truck), source height 20–64 px.
2. **2× crop-canvas generation** — a layout-conditioned diffusion model generates
   the pasted object on a 2×-scaled crop canvas, in a night context consistent
   with the FSDA host (coordinate-token conditioning; GeoDiffusion codebase
   provides the tokenizer).
3. **Class harmonization** — the generated crop is re-toned to the host's night
   statistics (μσ alignment plus a per-class luminance delta δr(c) measured from
   the FSDA night domain; `supp_spin_class_stats.py` computes δr — no per-run
   tuning).
4. **Feathered paste-back (1:1)** — the harmonized object is pasted back into the
   *original* host image at its true scale with feathered blending
   (r = 12 px); labels are mirrored.

The `2× gen → 1:1 paste` asymmetry is the point: generation happens where the
model can actually resolve the object, supervision happens where the detector
must detect it.

## Files

| File | Role |
|---|---|
| `supp_r3v3_plan2_fix.py` | the definitive B2 recipe: 2× crop-canvas generation + class harmonization + feathered paste-back |
| `supp_r3v3_paste2kb_gen.py` | single-class batch generator (bicycle 2k, the faithful batch of the paper) |
| `supp_spin_mcls_gen.py` | multiclass batch generator (bus 1k / truck 1k, dosed by class scarcity) |
| `supp_spin_class_stats.py` | per-class δr domain statistics from the FSDA night renders |
| `server_k7fxspin_assemble.py` | training-set assembly: 7k day + 7k FSDA + 4k SPIN (18k) |

These are the **exact scripts used for the paper's experiments**, kept unedited
(Chinese docstrings record design/accident provenance). Path constants default to
the experiment server layout (`/home/...`) and must be adapted. Generation needs:
BDD daytime images + labels, FSDA night hosts (`generation/`), the
GeoDiffusion codebase (coordinate tokenizer), the layout-conditioned checkpoint,
and a detector checkpoint for optional QC probing.

## Results (BDD100K night test, seed 42, same protocol as the main README)

| Arm | mAP50 | bicycle AP50 | bicycle small-object AP |
|---|---|---|---|
| FSDA only (7k day + 7k FSDA) | 0.4664 | — | 0.0405 |
| **RIDE (18k, + SPIN 4k)** | **0.4789** | **+5.18** | **0.0816** |

Three-seed replication of the bicycle gain: +5.18 / +4.12 / +1.82 pp (3/3
positive). Ablations show the gain collapses without the 2× generation step
(w/o 2× falls back to the FSDA baseline) and without the 1:1 paste-back
(independent-image training loses 3.0 pp) — see the paper.