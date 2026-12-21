"""Standalone viser viewer for reset banks: export a bundle here, view it anywhere with only viser + numpy.

Export (needs the MuJoCo scene and the banks):
    python scripts/viser_bundle.py export runs/reset/v1 --per 300 --out reset_banks_bundle.npz
View (any machine, `pip install viser numpy`):
    python scripts/viser_bundle.py view reset_banks_bundle.npz --port 8080     # then open http://localhost:8080
"""
import argparse
import json
import os
import sys
import time

import numpy as np


def export(a):
    import mujoco
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from fad_sim.gen.banks import BANKS, TWO_HAND_BANKS
    from fad_sim.gen.two_hand import apply_stance
    from fad_sim.gen.scene import Scene
    from viser_reset_banks import label, mesh_of
    sc = Scene()
    m, d = sc.m, sc.d
    out, geoms = {}, []
    for g in range(m.ngeom):
        if m.geom_group[g] > 2 or m.geom_rgba[g][3] == 0 or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        mf = mesh_of(m, g)
        if mf is None:
            continue
        rgba = m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]
        k = len(geoms)
        out[f"v{k}"], out[f"f{k}"] = mf[0].astype(np.float32), mf[1].astype(np.uint32)
        geoms.append(dict(body=int(m.geom_bodyid[g]), pos=m.geom_pos[g].tolist(), quat=m.geom_quat[g].tolist(),
                          rgb=[float(c) for c in rgba[:3]]))
    rng = np.random.default_rng(0)
    banks = {}
    pel = m.body("pelvis").id
    pelvis0 = (m.body_pos[pel].copy(), m.body_quat[pel].copy())
    for b in BANKS + TWO_HAND_BANKS:
        f = os.path.join(a.dir, f"{b}.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f)
        idx = np.sort(rng.choice(len(z["qpos"]), min(a.per, len(z["qpos"])), replace=False))
        poses, labels = [], []
        for i in idx:
            apply_stance(m, json.loads(str(z["meta"][i])), pelvis0)
            d.qpos[:] = z["qpos"][i]
            mujoco.mj_kinematics(m, d)
            poses.append(np.c_[d.xpos, d.xquat].astype(np.float32))
            labels.append(label(b, json.loads(str(z["meta"][i]))) + f" | state {int(i)}")
        out[f"poses_{b}"] = np.array(poses)
        banks[b] = labels
    out["index"] = json.dumps(dict(geoms=geoms, banks=banks, nbody=int(m.nbody)))
    np.savez_compressed(a.out, **out)
    print(a.out, os.path.getsize(a.out))


def view(a):
    import viser
    z = np.load(a.bundle)
    ix = json.loads(str(z["index"]))
    server = viser.ViserServer(host=a.host, port=a.port)
    sc = server.scene
    sc.set_up_direction("+z")
    sc.configure_environment_map(None)            # no HDRI: it washes the light-grey robot out to white
    sc.enable_default_lights(False)
    sc.add_light_ambient("/l/amb", intensity=0.6)
    sc.add_light_hemisphere("/l/hemi", sky_color=(255, 255, 255), ground_color=(90, 80, 70), intensity=0.8)
    sc.add_light_directional("/l/key", intensity=2.2, wxyz=(0.88, 0.28, -0.36, 0.12), cast_shadow=True)
    sc.add_light_directional("/l/fill", intensity=0.7, wxyz=(0.5, -0.5, 0.5, 0.5))
    server.initial_camera.position = (1.35, -1.05, 1.55)
    server.initial_camera.look_at = (0.35, 0.05, 0.8)
    frames = {b: sc.add_frame(f"/b{b}", show_axes=False) for b in range(1, ix["nbody"])}
    for k, g in enumerate(ix["geoms"]):
        rgb = np.clip(np.array(g["rgb"]) * 0.85, 0, 1)           # a little darker than MuJoCo's colours
        parent = f"/b{g['body']}" if g["body"] > 0 else "/world"
        sc.add_mesh_simple(f"{parent}/g{k}", vertices=z[f"v{k}"], faces=z[f"f{k}"], color=tuple(rgb),
                           position=tuple(g["pos"]), wxyz=tuple(g["quat"]), flat_shading=False)
    sc.add_grid("/floor", width=3, height=3, cell_size=0.25, position=(0.3, 0, 0.001))
    banks = list(ix["banks"])
    dd = server.gui.add_dropdown("bank", tuple(banks))
    sl = server.gui.add_slider("state", 0, len(ix["banks"][banks[0]]) - 1, 1, 0)
    nxt = server.gui.add_button("random state")
    play = server.gui.add_checkbox("autoplay (2 s)", False)
    info = server.gui.add_markdown("")

    def show(_=None):
        b = dd.value
        n = len(ix["banks"][b])
        sl.max = n - 1
        i = min(int(sl.value), n - 1)
        P = z[f"poses_{b}"][i]
        with server.atomic():
            for bid, fr in frames.items():
                fr.position = tuple(P[bid, :3])
                fr.wxyz = tuple(P[bid, 3:])
        info.content = ix["banks"][b][i]

    dd.on_update(show)
    sl.on_update(show)
    nxt.on_click(lambda _: setattr(sl, "value", int(np.random.randint(len(ix["banks"][dd.value])))))
    show()
    print(f"open http://localhost:{a.port}")
    while True:
        time.sleep(2.0)
        if play.value:
            sl.value = (int(sl.value) + 1) % len(ix["banks"][dd.value])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("dir")
    e.add_argument("--per", type=int, default=300)
    e.add_argument("--out", required=True)
    v = sub.add_parser("view")
    v.add_argument("bundle")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()
    export(a) if a.cmd == "export" else view(a)
