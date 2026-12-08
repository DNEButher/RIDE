"""once_seal.py — 门控判决机械封存 (PREREG_ONCE v2 规则的零自由度实现)

输入: eval2/h_onceA_fx.json (h), spin_probe_once/gen_summary.json (q), PREREG 冻结 s
输出: GATE_SEALED_once.json {mode, fired, spec, m, epochs_C}
规则逐字: fire c ⟺ q_c>=0.5 ∧ h_c<=0.5 ∧ f_c<=16%; 剂量 1000/500/300 稀缺序;
decline 全部 -> 反事实 = argmax q 候选 × 1000。
"""
import json
import sys
from datetime import datetime
from pathlib import Path

D = Path('/dev/shm/e5/once')
CLS = ['person', 'bicycle', 'car', 'bus', 'truck']
S = {'person': 4574, 'bicycle': 13966, 'car': 40593, 'bus': 1063, 'truck': 2608}
S_TOTAL = 62804
CANDS = ['bus', 'truck', 'person']          # s 已过 (PREREG 冻结)
S_DECLINED = ['bicycle', 'car']              # f>16% (cyclist 22.24% / car 64.6%)
F_THR, Q_THR, H_THR = 0.16, 0.5, 0.5
DOSE = [1000, 500, 300]

assert (D / 'spin_probe_once' / 'GEN_DONE').exists(), 'probe GEN_DONE missing'
hj = json.loads((D / 'eval2' / 'h_onceA_fx.json').read_text())
h = hj['per_class_AP50']
for c in CANDS:
    assert c in h, f'h missing {c}'
# 合取规则推论: h>0.5 的类不可能 fire, 其 q 与任何决策路径无关 -> 只对 h 过阈类取 q
# (h 时间戳 11-28T14:47:33 先于一切 q; 探针 spec 4:truck:100,0:person:100)
NEED_Q = [c for c in CANDS if float(h[c]) <= H_THR]
q = {}
for k, v in json.loads((D / 'spin_probe_once' / 'gen_summary.json').read_text()).items():
    if isinstance(v, dict) and 'verify_rate' in v:
        q[k] = round(float(v['verify_rate']), 4)
for c in NEED_Q:
    assert c in q, f'q missing {c} (got {list(q)})'

fired = []
for c in NEED_Q:
    if q[c] >= Q_THR:
        fired.append(c)
fired.sort(key=lambda c: S[c])              # 稀缺升序

if fired:
    mode = 'fire'
    spec = ','.join(f'{CLS.index(c)}:{c}:{DOSE[i]}' for i, c in enumerate(fired))
else:
    mode = 'counterfactual'
    best = max(NEED_Q, key=lambda c: q[c])
    spec = f'{CLS.index(best)}:{best}:1000'
m = sum(int(x.split(':')[2]) for x in spec.split(','))
ep = int(200 * 4961 / (2 * 4961 + m))
out = {
    'ts': datetime.now().isoformat(timespec='seconds'),
    'sealed_by': 'once_seal.py — mechanical application of PREREG_ONCE v2 (zero discretion)',
    'rule': 'fire c <=> q_c>=0.5 AND h_c<=0.5 AND f_c<=0.16; dose 1000/500/300 scarcity-asc; '
            'decline-all -> counterfactual argmax-q x1000',
    'inputs': {'q': {c: q[c] for c in NEED_Q},
               'h': {c: round(float(h[c]), 4) for c in CANDS},
               'f': {c: round(S[c] / S_TOTAL, 4) for c in CLS},
               'note': 'q 只探 h 过阈类 (合取规则推论); bus h=.6445>0.5 -> h 判 decline, q 未探'},
    's_declined': S_DECLINED,
    'mode': mode, 'fired': fired, 'spec': spec, 'm': m, 'epochs_C': ep,
}
(D / 'GATE_SEALED_once.json').write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
print('SEALED', flush=True)