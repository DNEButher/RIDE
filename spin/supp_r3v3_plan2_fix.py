"""supp_r3v3_plan2_fix.py — Plan 2 后处理复测探针 (~10 min GPU)

前情 (plan2_probe): 贴回 verify A .70 / B .90, HF .80/.93 全过; 仅挂
  ③ luma (合成框 +0.05 偏亮 vs fx 真框 −0.056 偏暗, 方向相反)
  ④ 接缝 (边界环带差 4.7-7× 图内参考)
两者均为贴回后处理问题。本探针加两臂后处理:
  A2/B2 = 灰度统计对齐宿主 fx 图 (μσ affine) + 高斯羽化 r=12 贴回
判据 (③ 校准修正: 以 fx 真框偏移为参考, dist = |arm_med − ref_med| ≤ 0.05):
  ① HF ∈ [.7,1.5]  ② verify A 系 ≥.30 / B 系 ≥.50  ③ dist(luma) ≤ .05
  ④ 接缝描述性
Go: A2 或 B2 三门全过 (后处理修活) ; A/B 原臂同跑作内部对照。
修复: rows 记录几何 (w,h,cx,cy,rel,x0,y0,px,py) — 上版漏记。
"""
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, '/home/njupt004/e5/GeoDiffusion')
from utils.generation_utils import tokenize_coordinates, dataset2classes  # noqa: E402
from diffusers import (AutoencoderKL, DDPMScheduler,  # noqa: E402
                       UNet2DConditionModel)
from transformers import CLIPTextModel, CLIPTokenizer  # noqa: E402

BASE = '/dev/shm/e5/fsda_supp/r3v2/geo_tw_512'
CK = Path('/dev/shm/e5/fsda_supp/r3v2/s3_ckpt21/ep6')
S2_BOX = Path('/dev/shm/e5/fsda_supp/r3v2/s2_diff/per_box.csv')
FX_IMG = Path('/dev/shm/e5/k7x1fx/images/train')
LBL_DAY = Path('/home/njupt004/e5/labels_day')
DET = '/home/njupt004/e5/runs/ft_k7x1fx/weights/best.pt'
OUT = Path('/dev/shm/e5/fsda_supp/r3v3/plan2_fix_v2')
CLASS2TEXT = dataset2classes['nuimages']['class2text']
TEMPLATE = ('A {timeofday} {weather} driving scene image of {camera} camera '
            'with {bbox}')
W, H = 768, 432
W0, H0 = 1280, 720
CW, CH = 384, 216
N = 60
LUMA_DIST_GATE = 0.05
VA, VB = 0.30, 0.50
FEATHER_R = 12


def iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    it = iw * ih
    return it / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - it)


def nbox_to_xy(b):
    cx, cy, w, h = b
    return (cx - w/2, cy - h/2, cx + w/2, cy + h/2)


def load_fx_boxes():
    by = {}
    with open(S2_BOX) as f:
        for row in csv.reader(f):
            if row[0] == 'stem':
                continue
            by.setdefault(row[0], []).append(
                (int(row[1]), *[float(v) for v in row[2:6]]))
    return by


def gray(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def hf_energy(arr01):
    g = gray(arr01)
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1]
           + g[1:-1, :-2] + g[1:-1, 2:])
    return float(np.mean(lap ** 2))


def crop_norm(arr, cx, cy, w, h):
    hh, ww = arr.shape[:2]
    bw, bh = max(int(w * ww), 8), max(int(h * hh), 8)
    x0 = max(min(int((cx - w / 2) * ww), max(ww - bw, 0)), 0)
    y0 = max(min(int((cy - h / 2) * hh), max(hh - bh, 0)), 0)
    return arr[y0:y0 + bh, x0:x0 + bw]


def rect_edge(g, x0, y0, x1, y1):
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, g.shape[1] - 1), min(y1, g.shape[0] - 1)
    return np.concatenate([g[y0, x0:x1+1], g[y1, x0:x1+1],
                           g[y0:y1+1, x0], g[y0:y1+1, x1]])


def seam_gap(g, rx, ry, rw, rh, rng):
    x1, y1 = int(rx + rw) - 1, int(ry + rh) - 1
    if x1 - int(rx) < 8 or y1 - int(ry) < 8:
        return None, None
    outer = rect_edge(g, int(rx) - 3, int(ry) - 3, x1 + 3, y1 + 3)
    inner = rect_edge(g, int(rx) + 2, int(ry) + 2, x1 - 2, y1 - 2)
    gap = abs(float(outer.mean()) - float(inner.mean()))
    refs = []
    for _ in range(5):
        ox = rng.randrange(10, g.shape[1] - int(rw) - 10)
        oy = rng.randrange(10, g.shape[0] - int(rh) - 10)
        o = rect_edge(g, ox - 3, oy - 3, ox + int(rw) + 2, oy + int(rh) + 2)
        n = rect_edge(g, ox + 2, oy + 2, ox + int(rw) - 3, oy + int(rh) - 3)
        refs.append(abs(float(o.mean()) - float(n.mean())))
    return gap, float(np.median(refs))


def harmonize(patch01, host01, off=0.0):
    """crop 灰度 μσ 对齐宿主 fx 图 + 域偏移 off (fx 真框区域统计 δr)。"""
    g, hg = gray(patch01), gray(host01)
    s = float(hg.std() / max(g.std(), 1e-6))
    return np.clip((patch01 - g.mean()) * s + hg.mean() + off, 0.0, 1.0)


def feather_mask(pw, ph, r=FEATHER_R):
    m = Image.new('L', (pw, ph), 0)
    ImageDraw.Draw(m).rectangle([r, r, pw - r, ph - r], fill=255)
    return np.asarray(m.filter(ImageFilter.GaussianBlur(r)), np.float32) / 255.0


def paste01(fx01, patch01, px, py, alpha=None):
    ph, pw = patch01.shape[:2]
    out = fx01.copy()
    reg = out[py:py + ph, px:px + pw]
    if alpha is None:
        out[py:py + ph, px:px + pw] = patch01
    else:
        out[py:py + ph, px:px + pw] = patch01 * alpha + reg * (1 - alpha)
    return out


def selftest():
    rng = random.Random(0)
    assert iou(nbox_to_xy((.5, .5, .2, .2)), (.4, .4, .6, .6)) > 0.99
    a = np.zeros((100, 80, 3), np.float32)
    assert crop_norm(a, .01, .01, .1, .1).shape[0] >= 8
    rng2 = np.random.RandomState(0)
    assert hf_energy(rng2.rand(64, 64, 3).astype(np.float32)) > 10 * \
        hf_energy(np.full((64, 64, 3), .5, np.float32))
    # harmonize: 均值对齐 + 域偏移
    host = np.full((50, 60, 3), 0.2, np.float32)
    patch = np.full((20, 30, 3), 0.6, np.float32)
    assert abs(float(gray(harmonize(patch, host)).mean()) - 0.2) < 1e-4
    assert abs(float(gray(harmonize(patch, host, off=-0.05)).mean())
               - 0.15) < 1e-4
    # feather: 中心 ~1 边角 ~0 (中心-角点强对比)
    fm = feather_mask(64, 48, r=8)
    assert fm[24, 32] > 0.9 and fm.max() <= 1.0 and \
        fm[24, 32] - fm[0, 0] > 0.5
    # paste01 形状
    base = np.zeros((100, 100, 3), np.float32)
    out = paste01(base, np.ones((20, 30, 3), np.float32), 5, 5,
                  alpha=np.ones((20, 30, 1), np.float32))
    assert out.shape == base.shape and out[10, 10, 0] == 1.0
    print('[selftest] OK')


def main():
    from ultralytics import YOLO
    det = YOLO(DET)
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(17)

    def bike_preds(pil, iw, ih):
        p = OUT / '_tmp.jpg'
        pil.save(p)
        b = det.predict(str(p), imgsz=1280, conf=0.25, verbose=False)[0].boxes
        out = []
        if b is not None and len(b):
            for cl, (x0, y0, x1, y1) in zip(
                    b.cls.cpu().numpy().astype(int), b.xyxy.cpu().numpy()):
                if cl == 1:
                    out.append((x0 / iw, y0 / ih, x1 / iw, y1 / ih))
        return out

    fx_by = load_fx_boxes()
    zero = sorted(s for s in fx_by if not any(b[0] == 1 for b in fx_by[s]))
    stems = rng.sample(zero, min(N, len(zero)))

    ref_hf, ref_luma, ref_region = [], [], []
    for s in zero[:100]:
        im = Image.open(FX_IMG / f'{s}.png').convert('RGB').resize(
            (W, H), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        gimg = float(gray(arr).mean())
        for cls, cx, cy, w, h in fx_by[s]:
            if h * H0 <= 64:
                cr = crop_norm(arr, cx, cy, w, h)
                if cr.shape[0] >= 3 and cr.shape[1] >= 3:
                    ref_hf.append(hf_energy(cr))
                    ref_luma.append(float(gray(cr).mean()) - gimg)
                    # 真框周围区域 (128×72) 的 相对亮度 — harmonize 域目标
                    reg = crop_norm(arr, cx, cy, 128 / W, 72 / H)
                    ref_region.append(float(gray(reg).mean()) - gimg)
    ref_hf_med = float(np.median(ref_hf))
    ref_luma_med = float(np.median(ref_luma))
    ref_region_med = float(np.median(ref_region))
    print(f'[ref] hf_med={ref_hf_med:.6f} n={len(ref_hf)} '
          f'luma_med={ref_luma_med:+.4f} region_med={ref_region_med:+.4f}',
          flush=True)

    pool = []
    for p in sorted(LBL_DAY.glob('*.txt')):
        for line in p.read_text().strip().splitlines():
            q = line.split()
            if int(float(q[0])) == 1:
                cx, cy, w, h = map(float, q[1:5])
                if 20 <= h * H0 <= 64:
                    pool.append((cx, cy, w, h))
        if len(pool) >= 2000:
            break

    tok = CLIPTokenizer.from_pretrained(CK / 'tokenizer')
    txt = CLIPTextModel.from_pretrained(CK / 'text_encoder',
                                        torch_dtype=torch.float16)
    vae = AutoencoderKL.from_pretrained(BASE, subfolder='vae',
                                        torch_dtype=torch.float16)
    unet = UNet2DConditionModel.from_pretrained(CK / 'unet',
                                                torch_dtype=torch.float16)
    sch = DDPMScheduler.from_pretrained(BASE, subfolder='scheduler')
    for m in (txt, vae, unet):
        m.to('cuda')
    uncond = tok('', padding='max_length', max_length=77,
                 return_tensors='pt').input_ids.to('cuda')
    uncond_e = txt(uncond)[0].half()
    sch.set_timesteps(50)

    rows = []
    for i, stem in enumerate(stems):
        _, _, w, h = pool[rng.randrange(len(pool))]
        cx = cy = None
        for _ in range(20):
            cx, cy = rng.uniform(.15, .85), rng.uniform(.50, .88)
            if all(iou(nbox_to_xy((cx, cy, w, h)), nbox_to_xy(b[1:5])) < .2
                   for b in fx_by[stem]):
                break
        x0 = min(max(int(cx * W0 - CW / 2), 0), W0 - CW)
        y0 = min(max(int(cy * H0 - CH / 2), 0), H0 - CH)
        rel = ((cx * W0 - x0) / CW, (cy * H0 - y0) / CH,
               w * W0 / CW, h * H0 / CH)
        toks = (tokenize_coordinates(rel[0] - rel[2] / 2, rel[1] - rel[3] / 2,
                                     [512, 512]) + ' '
                + tokenize_coordinates(rel[0] + rel[2] / 2,
                                       rel[1] + rel[3] / 2, [512, 512]))
        prompt = TEMPLATE.format(timeofday='night', weather='sunny',
                                 camera='front',
                                 bbox=' '.join([CLASS2TEXT['bicycle'], toks]))
        g = torch.Generator('cuda').manual_seed(5000 + i)
        with torch.no_grad():
            lat = torch.randn((1, 4, H // 8, W // 8), generator=g,
                              device='cuda', dtype=torch.float16)
            pi = tok(prompt, padding='max_length', max_length=77,
                     return_tensors='pt', truncation=True).input_ids.to('cuda')
            emb = txt(pi)[0].half()
            for t in sch.timesteps:
                pr = unet(torch.cat([lat] * 2), t,
                          encoder_hidden_states=torch.cat([uncond_e, emb])
                          )['sample']
                u, c = pr.chunk(2)
                lat = sch.step(u + 5.0 * (c - u), t, lat,
                               return_dict=False)[0]
            y = vae.decode(lat / 0.18215).sample[0].float().clamp(-1, 1)
        gen = Image.fromarray(
            ((y.permute(1, 2, 0).cpu().numpy() * 0.5 + 0.5) * 255
             ).astype(np.uint8))
        gen.save(OUT / f'gen_{i:03d}.jpg')

        fx = Image.open(FX_IMG / f'{stem}.png').convert('RGB')
        fx01 = np.asarray(fx, dtype=np.float32) / 255.0
        px = min(max(int(cx * W0 - W / 2), 0), W0 - W)
        py = min(max(int(cy * H0 - H / 2), 0), H0 - H)
        pa = np.asarray(gen.resize((CW, CH), Image.BILINEAR),
                        dtype=np.float32) / 255.0
        pb = np.asarray(gen, dtype=np.float32) / 255.0
        fa = feather_mask(CW, CH)[..., None]
        fb = feather_mask(W, H)[..., None]

        canvases = {
            'A': paste01(fx01, pa, x0, y0),
            'B': paste01(fx01, pb, px, py),
            'A2': paste01(fx01, harmonize(pa, fx01, ref_region_med),
                          x0, y0, fa),
            'B2': paste01(fx01, harmonize(pb, fx01, ref_region_med),
                          px, py, fb),
        }
        rec = {'i': i, 'stem': stem, 'w': w, 'h': h, 'cx': round(cx, 4),
               'cy': round(cy, 4), 'rel': [round(v, 4) for v in rel],
               'x0': x0, 'y0': y0, 'px': px, 'py': py}
        for arm, cv01 in canvases.items():
            p = OUT / f'paste{arm}_{i:03d}.jpg'
            Image.fromarray((cv01 * 255).astype(np.uint8)).save(p)
            if arm[0] == 'A':
                bx = ((x0 + rel[0] * CW) / W0, (y0 + rel[1] * CH) / H0,
                      rel[2] * CW / W0, rel[3] * CH / H0)
                rect = (x0 * W / W0, y0 * H / H0, CW * W / W0, CH * H / H0)
            else:
                bx = ((px + rel[0] * W) / W0, (py + rel[1] * H) / H0,
                      rel[2] * W / W0, rel[3] * H / H0)
                rect = (px * W / W0, py * H / H0, W * W / W0, H * H / W0)
            v = int(any(iou(nbox_to_xy(bx), q) >= .5
                        for q in bike_preds(Image.fromarray(
                            (cv01 * 255).astype(np.uint8)), W0, H0)))
            arr = np.asarray(Image.fromarray((cv01 * 255).astype(np.uint8)
                                             ).resize((W, H), Image.BILINEAR),
                             dtype=np.float32) / 255.0
            cr = crop_norm(arr, *bx)
            hf = hf_energy(cr) if cr.shape[0] >= 3 and cr.shape[1] >= 3 else None
            lum = float(gray(cr).mean()) - float(gray(arr).mean())
            seam, seam_ref = seam_gap(gray(arr), *rect, rng)
            rec[arm] = {'verify': v, 'hf': hf, 'luma': round(lum, 4),
                        'seam': None if seam is None else round(seam, 4),
                        'seam_ref': (None if seam_ref is None
                                     else round(seam_ref, 4))}
        rows.append(rec)
        print(f"[{i+1}/{len(stems)}] " + ' '.join(
            f"{a}={rec[a]['verify']}/{rec[a]['hf']:.4f}"
            for a in ('A', 'B', 'A2', 'B2')), flush=True)

    def arm_sum(arm, gate_v):
        vs = [r[arm]['verify'] for r in rows]
        hfs = [r[arm]['hf'] for r in rows if r[arm]['hf'] is not None]
        lums = [r[arm]['luma'] for r in rows]
        ratio = float(np.median(hfs) / ref_hf_med)
        lmed = float(np.median(lums))
        dist = abs(lmed - ref_luma_med)
        return {'verify': round(float(np.mean(vs)), 4), 'gate_verify': gate_v,
                'verify_pass': bool(np.mean(vs) >= gate_v),
                'hf_med': round(float(np.median(hfs)), 6),
                'hf_ratio': round(ratio, 3),
                'hf_pass': bool(0.7 <= ratio <= 1.5),
                'luma_med': round(lmed, 4), 'luma_dist': round(dist, 4),
                'luma_pass': bool(dist <= LUMA_DIST_GATE),
                'seam_med': round(float(np.median(
                    [r[arm]['seam'] for r in rows
                     if r[arm]['seam'] is not None])), 4),
                'seam_ref_med': round(float(np.median(
                    [r[arm]['seam_ref'] for r in rows
                     if r[arm]['seam_ref'] is not None])), 4)}

    s = {arm: arm_sum(arm, VA if arm[0] == 'A' else VB)
         for arm in ('A', 'B', 'A2', 'B2')}
    summary = {'n': len(rows), 'fx_ref': {
        'hf_med': round(ref_hf_med, 6), 'n_hf': len(ref_hf),
        'luma_med': round(ref_luma_med, 4),
        'region_med': round(ref_region_med, 4)}, 'arms': s}
    for arm in ('A', 'B', 'A2', 'B2'):
        summary[f'go_{arm}'] = bool(s[arm]['verify_pass']
                                    and s[arm]['hf_pass']
                                    and s[arm]['luma_pass'])
    summary['go_raw'] = bool(summary['go_A'] or summary['go_B'])
    summary['go_fixed'] = bool(summary['go_A2'] or summary['go_B2'])
    (OUT / 'summary.json').write_text(json.dumps(
        {'summary': summary, 'rows': rows}, indent=1))
    print(json.dumps(summary, indent=1), flush=True)
    print('[plan2_fix] DONE', flush=True)


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        selftest()
    else:
        main()