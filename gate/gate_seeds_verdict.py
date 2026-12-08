"""gate_seeds_verdict.py — 门控多种子机械对判 (PREREG_GATE_SEEDS 2026-11-30, 零自由度)

ONCE (fire):  主判据 mean dTruck(C-B) > 0;  次判据 3/3 同号 + pooled mean >= -1.5
NOD  (decline): 主判据 mean dPooled(C-B) <= +0.5; 次判据 mean dBicycle <= +0.5
"""
import json
import statistics as st
from pathlib import Path

O = Path('/dev/shm/e5/once')
NZ = Path('/dev/shm/e5/fsda_supp/r3v3/nod_zeroshot')
CLS = ['person', 'bicycle', 'car', 'bus', 'truck']


def jload(p):
    return json.loads(Path(p).read_text())


def once_arm(seed, arm):
    p = O / ('eval2/once%s_nightval.json' % arm) if seed == 42 \
        else O / ('eval3/once%s_s%d.json' % (arm, seed))
    return jload(p)


def nod_arm(seed, arm):
    return jload(NZ / ('nod_nod%s_s%d.json' % (arm, seed)))


print('==== ONCE (fire 方向, 3 seeds; 判决=fire truck x1000, 封存 11-29 21:04) ====')
rows = []
for s in (42, 43, 44):
    A, B, C = (once_arm(s, a) for a in 'ABC')
    d_tr = C['per_class_AP50']['truck'] - B['per_class_AP50']['truck']
    d_po = C['AP50'] - B['AP50']
    ba = B['AP50'] - A['AP50']
    rows.append((s, d_tr, d_po, ba))
    print('s%d  A=%.4f B=%.4f C=%.4f | dTruck(C-B)=%+.4f dPooled(C-B)=%+.4f dPooled(B-A)=%+.4f'
          % (s, A['AP50'], B['AP50'], C['AP50'], d_tr, d_po, ba))
m_tr = st.mean(r[1] for r in rows)
sd_tr = st.stdev(r[1] for r in rows)
m_po = st.mean(r[2] for r in rows)
n_pos = sum(1 for r in rows if r[1] > 0)
m_ba = st.mean(r[3] for r in rows)
print('mean dTruck=%+.4f±%.4f  n_pos=%d/3  mean dPooled(C-B)=%+.4f  mean dPooled(B-A)=%+.4f'
      % (m_tr, sd_tr, n_pos, m_po, m_ba))
print('主判据 mean dTruck>0: %s' % ('PASS' if m_tr > 0 else 'FAIL'))
print('次判据 3/3 同号: %s | pooled>=-1.5: %s'
      % ('PASS' if n_pos == 3 else 'MISS', 'PASS' if m_po >= -1.5 else 'FAIL'))

print()
print('==== NOD (decline 方向, 3 seeds; 门控 decline-all, 反门控臂重测) ====')
rows = []
for s in (42, 43, 44):
    B, C = nod_arm(s, 'B'), nod_arm(s, 'C')
    d_po = C['AP50'] - B['AP50']
    d_bi = C['per_class_AP50']['bicycle'] - B['per_class_AP50']['bicycle']
    d_ca = C['per_class_AP50']['car'] - B['per_class_AP50']['car']
    rows.append((s, d_po, d_bi, d_ca))
    print('s%d  B=%.4f C=%.4f | dPooled(C-B)=%+.4f dBicycle=%+.4f dCar=%+.4f'
          % (s, B['AP50'], C['AP50'], d_po, d_bi, d_ca))
m_po = st.mean(r[1] for r in rows)
sd_po = st.stdev(r[1] for r in rows)
m_bi = st.mean(r[2] for r in rows)
m_ca = st.mean(r[3] for r in rows)
n_neg = sum(1 for r in rows if r[1] <= 0.005)
print('mean dPooled=%+.4f±%.4f  mean dBicycle=%+.4f  mean dCar=%+.4f  n(<=+0.5)=%d/3'
      % (m_po, sd_po, m_bi, m_ca, n_neg))
print('主判据 mean dPooled<=+0.5: %s' % ('PASS (decline 正确, 伤害被拦)' if m_po <= 0.5 else 'FAIL'))
print('次判据 mean dBicycle<=+0.5: %s' % ('PASS' if m_bi <= 0.5 else 'MISS'))