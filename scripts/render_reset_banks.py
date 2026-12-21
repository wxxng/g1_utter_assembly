"""Contact sheet of reset states: one row per bank, a few states per row (MuJoCo offscreen).

    MUJOCO_GL=egl python scripts/render_reset_banks.py runs/reset --per 4 --out runs/reset/reset_banks.png
"""
import argparse
import glob
import json
import os
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fad_sim.gen.banks import BANKS, TWO_HAND_BANKS
from fad_sim.gen.two_hand import apply_stance
from fad_sim.gen.scene import Scene

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--per", type=int, default=4)
ap.add_argument("--prefix", default="")
ap.add_argument("--size", type=int, nargs=2, default=(360, 270))
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()

sc = Scene()
m, d = sc.m, sc.d
W, H = a.size
r = mujoco.Renderer(m, H, W)
opt = mujoco.MjvOption()
rng = np.random.default_rng(a.seed)
rows = []
pel = m.body("pelvis").id
pelvis0 = (m.body_pos[pel].copy(), m.body_quat[pel].copy())
for bank in BANKS + TWO_HAND_BANKS:
    f = os.path.join(a.dir, f"{a.prefix}{bank}.npz")
    if not os.path.exists(f):
        continue
    z = np.load(f)
    n = len(z["qpos"])
    idx = rng.choice(n, size=min(a.per, n), replace=False) if n else []
    row = []
    for i in idx:
        meta = json.loads(str(z["meta"][i]))
        apply_stance(m, meta, pelvis0)
        d.qpos[:] = z["qpos"][i]
        mujoco.mj_forward(m, d)
        cam = mujoco.MjvCamera()
        # look at the working leg (or the table centre)
        leg = meta.get("leg", -1)
        tgt = d.xpos[m.body(f"leg{leg}").id] + d.xmat[m.body(f"leg{leg}").id].reshape(3, 3)[:, 2] * 0.2 if leg >= 0 else np.array([0.45, 0, 0.75])
        cam.lookat[:] = 0.5 * tgt + 0.5 * np.array([0.35, 0.0, 0.85])
        cam.distance, cam.azimuth, cam.elevation = 1.25, 200, -35
        r.update_scene(d, cam, opt)
        img = Image.fromarray(r.render())
        dr = ImageDraw.Draw(img)
        txt = bank
        if "depth" in meta:
            txt += f"  d={1000 * meta['depth']:.1f}mm {meta.get('mode', '')}"
        if "phase" in meta and meta.get("stroke_deg") is None:
            txt = f"{bank}  d={1000 * meta['depth']:.1f}mm  lat {meta['lateral_mm']:.1f}mm tilt {meta['tilt_deg']:.1f} deg"
        elif "phase" in meta:
            txt = f"{bank}  d={1000 * meta['depth']:.1f}mm  stroke {meta['stroke_deg']:.0f} deg s={meta['stroke_s']:.2f}"
        if "n_seated" in meta:
            txt += f"  seated={meta['n_seated']} {meta['kind']}"
        dr.text((6, 6), txt, fill=(0, 0, 0))
        row.append(np.asarray(img))
    while len(row) < a.per:
        row.append(np.full((H, W, 3), 255, np.uint8))
    rows.append(np.concatenate(row, 1))
Image.fromarray(np.concatenate(rows, 0)).save(a.out)
print(a.out)
