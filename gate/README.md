# Deployment gate

Running the RIDE engine on a new night domain costs calibration images and render
time. The deployment gate decides — **before any training** — whether it is worth
it, using three cheap signals measured from ~400 unlabeled calibration images and
a zero-shot pass of the baseline detector:

| Signal | Meaning | Failure mode it blocks |
|---|---|---|
| **q** | label-space overlap between the target domain and the training classes | firing on domains whose objects the detector was never taught |
| **h** | headroom: baseline miss rate of the candidate rare classes | firing on classes the baseline already detects (no headroom, no gain) |
| **s** | scarcity of the candidate classes in the existing night budget | firing on classes that are already abundant |

Rule of thumb: fire on a class only if all three signals pass; otherwise decline.

## Files

| File | Role |
|---|---|
| `gate_probe.py` | the three-signal probe and the fire/decline rule (v2) |
| `once_census.py` | ONCE-1.0 night census: class counts for the s signal |
| `once_build.py` | builds the prospective ONCE training arms (A/B/C) |
| `once_eval.py` | frozen evaluation of the prospective arms |
| `once_seal.py` | pre-registered, zero-freedom seal of the fire decision (written before training started) |
| `gate_seeds_verdict.py` | multi-seed verdict aggregation |

## Validation

- **Retrospective**, five external domains (BDD / ExDark / NightCity / ACDC /
  NOD): 8 fire/decline calls — 7 correct, 1 conservative decline, zero wrong
  fires; each signal is individually load-bearing (each has a real failure case
  it blocks).
- **Prospective**, pre-registered on ONCE-night (a domain never touched during
  method development): the gate fired on `truck ×1000` and declined
  person/bus/bicycle/car. Outcome: truck AP50 doubled (+7.54 pp), pooled +4.12,
  and all three declined classes were correct declines.

These are the exact scripts used for the paper's experiments; path constants
default to the experiment server layout and must be adapted.