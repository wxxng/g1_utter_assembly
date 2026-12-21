"""Show reset bank states in viser (live server, or a .viser recording for a static page).

Visual geoms of the MuJoCo scene (robot, UTTER, work table) are added once under one frame per body; a state
only moves the body frames.

Live (pick the bank and state in the GUI):
    python scripts/viser_reset_banks.py runs/reset/v1 --port 8080
Recording (each bank: --per states, --hold seconds each), playable in viser's static client:
    python scripts/viser_reset_banks.py runs/reset/v1 --record runs/reset/v1/reset_banks.viser --per 6
    viser-build-client --output-dir site/ ; open site/index.html?playbackPath=../reset_banks.viser
"""
import argparse
import json
import os
import sys
import time

import mujoco
import numpy as np
import viser

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fad_sim.gen.banks import BANKS
from fad_sim.gen.scene import Scene


def mesh_of(m, g):
    t = m.geom_type[g]
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        i = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
        f = m.mesh_face[m.mesh_faceadr[i]:m.mesh_faceadr[i] + m.mesh_facenum[i]]
        return v.copy(), f.copy()
    import trimesh
    s = m.geom_size[g]
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        tm = trimesh.creation.box(extents=2 * s)
    elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        tm = trimesh.creation.cylinder(radius=s[0], height=2 * s[1], sections=24)
    elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
        tm = trimesh.creation.icosphere(radius=s[0], subdivisions=1)
    elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        tm = trimesh.creation.capsule(radius=s[0], height=2 * s[1], count=[12, 12])
    else:
        return None
    return np.asarray(tm.vertices), np.asarray(tm.faces)


def build_scene(server, sc):
    m = sc.m
    server.scene.set_up_direction("+z")
    server.initial_camera.position = (1.35, -1.05, 1.55)     # in front of the robot, right side
    server.initial_camera.look_at = (0.35, 0.05, 0.8)
    frames = {}
    for b in range(1, m.nbody):
        frames[b] = server.scene.add_frame(f"/b{b}", show_axes=False)
    for g in range(m.ngeom):
        if m.geom_group[g] > 2 or m.geom_rgba[g][3] == 0:
            continue
        b = m.geom_bodyid[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        mf = mesh_of(m, g)
        if mf is None:
            continue
        v, f = mf
        rgba = m.geom_rgba[g]
        mat = m.geom_matid[g]
        if mat >= 0:
            rgba = m.mat_rgba[mat]
        name = f"/b{b}/g{g}" if b > 0 else f"/world/g{g}"
        server.scene.add_mesh_simple(name, vertices=v.astype(np.float32), faces=f.astype(np.uint32),
                                     color=tuple(float(c) for c in rgba[:3]), position=tuple(m.geom_pos[g]),
                                     wxyz=tuple(m.geom_quat[g]))
    server.scene.add_grid("/floor", width=3, height=3, cell_size=0.25, position=(0.3, 0, 0))
    return frames


def show_state(sc, frames, qpos):
    m, d = sc.m, sc.d
    d.qpos[:] = qpos
    mujoco.mj_kinematics(m, d)
    for b, fr in frames.items():
        fr.position = tuple(d.xpos[b])
        fr.wxyz = tuple(d.xquat[b])


def label(bank, meta):
    t = bank
    if "depth" in meta:
        t += f" | depth {1000 * meta['depth']:.1f} mm {meta.get('mode', '')}"
    if "n_seated" in meta:
        t += f" | seated {meta['n_seated']} | next leg: {meta['kind']}"
    if meta.get("side"):
        t += f" | {meta['side']} hand"
    if "phase" in meta and meta.get("stroke_deg") is None:
        t += f" | phase {meta['phase']} | lateral {meta['lateral_mm']:.1f} mm, tilt {meta['tilt_deg']:.1f} deg"
    elif "phase" in meta:
        t += (f" | phase {meta['phase']} | stroke {meta['stroke_deg']:.0f} deg, turned {meta['stroke_back_deg']:.0f},"
              f" left {meta['stroke_fwd_deg']:.0f} | hold {meta['hold']['mode']}")
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--record")
    ap.add_argument("--per", type=int, default=6)
    ap.add_argument("--hold", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sc = Scene()
    banks = {b: np.load(os.path.join(a.dir, f"{b}.npz")) for b in BANKS if os.path.exists(os.path.join(a.dir, f"{b}.npz"))}
    server = viser.ViserServer(port=a.port)
    frames = build_scene(server, sc)
    if a.record:
        rng = np.random.default_rng(a.seed)
        show_state(sc, frames, banks[next(iter(banks))]["qpos"][0])
        rec = server.get_scene_serializer()
        txt = None
        for b, z in banks.items():
            for i in rng.choice(len(z["qpos"]), a.per, replace=False):
                show_state(sc, frames, z["qpos"][i])
                if txt is not None:
                    txt.remove()
                txt = server.scene.add_label("/label", label(b, json.loads(str(z["meta"][i]))), position=(0.3, 0.0, 1.45))
                rec.insert_sleep(a.hold)
        open(a.record, "wb").write(rec.serialize())
        print(a.record, os.path.getsize(a.record))
        raise SystemExit
    bank_dd = server.gui.add_dropdown("bank", tuple(banks))
    idx = server.gui.add_slider("state", 0, 9999, 1, 0)
    info = server.gui.add_markdown("")

    def update(_=None):
        z = banks[bank_dd.value]
        i = min(int(idx.value), len(z["qpos"]) - 1)
        show_state(sc, frames, z["qpos"][i])
        info.content = label(bank_dd.value, json.loads(str(z["meta"][i])))

    bank_dd.on_update(update)
    idx.on_update(update)
    update()
    while True:
        time.sleep(1)
