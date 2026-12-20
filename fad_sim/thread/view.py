"""Viser: the convex-piece thread and the SDF source mesh side by side, with a slider that screws the leg in.

  pip install viser trimesh            # not in requirements-newton.txt
  python -m fad_sim.thread.view [--port 8090] [--check]
Ridge ends (the lead, where the threads first meet) are yellow. 1 viewer unit = 10 mm. The slider follows the ideal
helix: nothing is simulated. Not shown: bore wall boxes, SDF voxels. --check prints mesh facts and exits.
"""
from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np
import trimesh

from ..assets.hull import convex_hull
from ..assets.utter import load_params
from . import convex as C
from . import sdf_mesh as S

EMBED = 0.0005                 # how far pieces reach into the core / bore wall (display only)
YELLOW = (250, 205, 40)


def convex_pieces(p, pr, female):
    """Thread pieces as add_convex_threads() places them, one mesh each."""
    ro, rc = (pr["f_root"] + EMBED, pr["f_crest"]) if female else (pr["m_root"] - EMBED, pr["m_crest"])
    poses = C.helix_poses(p["pitch"], S.SEG, pr["a"], 0.0, p["sock_depth"] if female else p["stub_len"],
                          p["pitch"] / 2 if female else 0.0)
    end = 0 if female else len(poses) - 1
    out = []
    for i, (z, th) in enumerate(poses):
        point = (-1 if female else 1) if i == end else 0
        v, f = convex_hull(C.piece_points(p["pitch"], ro, rc, pr["a"], pr["b"], S.SEG, point=point))
        m = trimesh.Trimesh(np.asarray(v), np.asarray(f).reshape(-1, 3), process=False)
        m.apply_transform(trimesh.transformations.rotation_matrix(th, [0, 0, 1]))
        m.apply_translation([0, 0, z])
        out.append(m)
    return out


def build(p, pr):
    """{name: (male, female)} in the part frames."""
    core = trimesh.creation.cylinder(radius=pr["m_root"], height=p["stub_len"], sections=96)
    core.apply_translation([0, 0, p["stub_len"] / 2])
    cat = trimesh.util.concatenate
    sdf = tuple(trimesh.Trimesh(*f(p, pr), process=False) for f in (S.male_thread_mesh, S.female_thread_mesh))
    return {"convex": (cat(convex_pieces(p, pr, False) + [core]), cat(convex_pieces(p, pr, True))), "sdf": sdf}


def lead_faces(m, p, pr, female):
    """Faces on the ridge within half a pitch of its free end."""
    c, pitch = m.triangles_center, p["pitch"]
    r = np.linalg.norm(c[:, :2], axis=1)
    base = pitch * np.arctan2(c[:, 1], c[:, 0]) / (2 * math.pi) + (pitch / 2 if female else 0.0)
    zc = base + np.round((c[:, 2] - base) / pitch) * pitch
    if female:
        return (zc < pitch / 2) & (r < pr["f_root"] - 1e-4) & (c[:, 2] > 2e-5)
    return (zc > p["stub_len"] - pitch / 2) & (r > pr["m_root"] + 1e-4)


def pose_male(m, depth, p):
    """Leg thread with its tip `depth` [m] inside the socket, on the helix that fits between the socket ridges."""
    s, m = depth - p["stub_len"], m.copy()
    m.apply_transform(trimesh.transformations.rotation_matrix(2 * math.pi * s / p["pitch"], [0, 0, 1]))
    m.apply_translation([0, 0, s])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    p = load_params()
    pr = C.profile(p)
    parts = build(p, pr)
    for k, (male, female) in parts.items():
        print(f"{k}: faces male {len(male.faces)} female {len(female.faces)}")
    male, female = parts["sdf"]
    hit = 0
    for d in np.linspace(0.0, p["stub_len"], 12):
        v = pose_male(male, d, p).vertices
        v = v[(v[:, 2] > 1e-4) & (v[:, 2] < p["sock_depth"] - 1e-4)]
        hit += int(female.contains(v).sum()) if len(v) else 0
    print(f"sdf: leg vertices inside the socket mesh along the helix: {hit}")
    if a.check:
        sys.exit(hit > 0)

    import viser
    srv = viser.ViserServer(host="127.0.0.1", port=a.port)
    srv.scene.set_up_direction("+z")
    k_, x = 100.0, {"convex": -2.6, "sdf": 2.6}
    col = {"convex": (120, 150, 220), "sdf": (90, 170, 120)}
    g = srv.gui
    depth = g.add_slider("Screw depth [mm]", -12.0, 1000 * p["stub_len"], 0.1, -8.0)
    cut = g.add_checkbox("Cut socket in half", True)
    wire = g.add_checkbox("Wireframe", False)
    for name, text in (("convex", "Convex pieces (default)"), ("sdf", "SDF source mesh (newton_sdf)")):
        srv.scene.add_label(f"/label_{name}", text, position=(x[name], 0, 3.2))

    def draw(_=None):
        with srv.atomic():
            for name, (m, f) in parts.items():
                for part, me, lead, c in (("male", pose_male(m, depth.value / 1000, p), lead_faces(m, p, pr, False), col[name]),
                                          ("female", f, lead_faces(f, p, pr, True), (150, 160, 170))):
                    keep = me.triangles_center[:, 1] > 0 if part == "female" and cut.value else np.ones(len(me.faces), bool)
                    for tag, sel, rgb in (("body", keep & ~lead, c), ("lead", keep & lead, YELLOW)):
                        srv.scene.add_mesh_simple(f"/{name}/{part}_{tag}", (me.vertices * k_).astype(np.float32),
                                                  me.faces[sel].astype(np.uint32), color=rgb, wireframe=wire.value,
                                                  flat_shading=True, side="double", position=(x[name], 0, 0))

    for h in (depth, cut, wire):
        h.on_update(draw)

    @srv.on_client_connect
    def _(client):
        client.camera.position = (0.0, -10.0, 3.2)
        client.camera.look_at = (0.0, 0.0, -0.1)

    draw()
    print(f"ready: http://localhost:{a.port}", flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
