"""Stills of the furniture assets: loose parts as they start (top upside down, parts on the floor) and assembled.

  MUJOCO_GL=osmesa python scripts/render_furniture.py [--out media/furniture] [--products a,b]

Renders the collision geometry with MuJoCo's renderer (thread pieces, lips and follower links hidden). Assembled
MAMMUT pieces are put together with fad_sim.couple.joint.seat_parts; UTTER legs are placed at their seat.
"""
import argparse, math, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import mujoco                                                               # noqa: E402
import mujoco_warp as mjw                                                   # noqa: E402
import numpy as np                                                          # noqa: E402
import warp as wp                                                           # noqa: E402
from PIL import Image, ImageDraw                                            # noqa: E402

import newton                                                               # noqa: E402
from fad_sim.assets.mammut import FLIP, PRODUCTS as MAMMUT, add_mammut, load_mammut   # noqa: E402
from fad_sim.assets.utter import (add_utter, ensure_mujoco_attributes, load_product, mj_attrs, shape_cfg,   # noqa: E402
                                  socket_local_xforms)
from fad_sim.couple.joint import Coupling, seat_parts                       # noqa: E402
from fad_sim.thread.convex import make_solver                               # noqa: E402

# colours sampled from the IKEA product photos (2026-12-21): white, light green, lilac, white, light blue
COLORS = {"utter_table": (0.93, 0.93, 0.90), "utter_stool": (0.92, 0.92, 0.90), "mammut_stool": (0.60, 0.87, 0.66),
          "mammut_chair": (0.79, 0.76, 0.98), "mammut_table": (0.94, 0.94, 0.92), "mammut_table_round": (0.63, 0.86, 0.92)}
TITLES = {"utter_table": "UTTER table", "utter_stool": "UTTER stool", "mammut_stool": "MAMMUT stool",
          "mammut_chair": "MAMMUT chair", "mammut_table": "MAMMUT table", "mammut_table_round": "MAMMUT round table"}


def build(product, assembled):
    tb = newton.ModelBuilder(); ensure_mujoco_attributes(tb)
    if product.startswith("utter"):
        p = load_product(product)
        top = wp.transform(wp.vec3(0.0, 0.0, p["H"]), wp.quat_identity()) if assembled else None
        legs = None
        if assembled:      # seated: the stub base (leg_len + collar_t from the foot) at the socket mouth
            legs = [top * X * wp.transform(wp.vec3(0.0, 0.0, -(p["leg_len"] + p["collar_t"])), wp.quat_identity())
                    for X in socket_local_xforms(p)]
        h = add_utter(tb, p, ground=False, top_xform=top, leg_xforms=legs)
        size = max(p["L"], p["H"])
    else:
        p = load_mammut(product)
        top = wp.transform(wp.vec3(0.0, 0.0, p["H"] + 0.001), wp.quat_identity()) if assembled else None
        h = add_mammut(tb, p, top_xform=top)
        size = max(p.get("top_x", 2 * p.get("top_r", 0.2)), p["H"] + (0.4 if "backrest" in p else 0.0))
    nbw = tb.body_count
    main = newton.ModelBuilder(); ensure_mujoco_attributes(main)
    main.add_shape_plane(body=-1, width=6.0, length=6.0, cfg=shape_cfg(main), custom_attributes=mj_attrs())
    main.replicate(tb, world_count=1)
    model = main.finalize(device="cpu")
    st = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, st)
    solver = make_solver(model)
    if assembled and not product.startswith("utter"):
        cp = Coupling(model, solver, h.coupling, nbw, 1)
        seat_parts(model, st, cp, h.assembled_seats(0))
    s1 = model.state()
    solver.step(st, s1, model.control(), None, 1e-6)
    return solver, size, p


def render(product, assembled, W=640, H=480):
    solver, size, p = build(product, assembled)
    m = solver.mj_model
    d = mujoco.MjData(m)
    mjw.get_data_into(d, m, solver.mjw_data)
    mujoco.mj_forward(m, d)
    col = COLORS[product]
    for g in range(m.ngeom):
        bname = m.body(m.geom_bodyid[g]).name
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            m.geom_rgba[g] = (0.82, 0.8, 0.76, 1)
        elif "screw" in bname:
            m.geom_rgba[g] = (0.45, 0.45, 0.48, 1)
        elif "cap" in bname:
            m.geom_rgba[g] = (0.35, 0.35, 0.35, 1)
        else:
            m.geom_rgba[g] = (*col, 1)
    m.vis.headlight.ambient[:] = 0.7
    m.vis.headlight.diffuse[:] = 0.4
    m.vis.quality.shadowsize = 0
    r = mujoco.Renderer(m, H, W)
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 0
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (0.0, 0.25, 0.1) if not assembled else (0.0, 0.0, 0.5 * (p["H"] + (0.2 if "backrest" in p else 0)))
    cam.distance = 2.6 * size if assembled else 3.2 * size + 0.4
    cam.azimuth, cam.elevation = 135.0, -28.0
    r.update_scene(d, camera=cam, scene_option=opt)
    img = r.render()
    return Image.fromarray(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "media", "furniture"))
    have = [n for n in COLORS if n.startswith("utter") or os.path.exists(MAMMUT[n])]
    ap.add_argument("--products", default=",".join(have))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for prod in a.products.split(","):
        ims = [render(prod, False), render(prod, True)]
        for im, tag in zip(ims, ("parts", "assembled")):
            im.save(os.path.join(a.out, f"{prod}_{tag}.png"))
        row = Image.new("RGB", (ims[0].width * 2, ims[0].height + 28), (255, 255, 255))
        row.paste(ims[0], (0, 28)); row.paste(ims[1], (ims[0].width, 28))
        ImageDraw.Draw(row).text((8, 8), f"{TITLES[prod]}: parts as they start (left), assembled (right)", fill=(0, 0, 0))
        rows.append(row)
        print("rendered", prod, flush=True)
    sheet = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), (255, 255, 255))
    y = 0
    for r in rows:
        sheet.paste(r, (0, y)); y += r.height
    sheet.save(os.path.join(a.out, "contact_sheet.png"))


if __name__ == "__main__":
    main()
