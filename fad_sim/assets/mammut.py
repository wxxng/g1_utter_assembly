"""IKEA MAMMUT children's furniture as Newton ModelBuilder assets (code-generated from dimensions, no CAD).

Products (params in assets/mammut/*.json; sizes, sources and estimates in docs/furniture.md):

  mammut_stool        round seat, 4 splayed legs pushed into seat sockets until they click (press + click, keyed)
  mammut_chair        rect seat, 4 legs pushed in by hand and hammered home (two-stage press + click, keyed),
                      backrest slid into 3 seat slots until it clicks, press-on foot caps
  mammut_table        rect top, 4 legs, each joined by a double-ended screw: screw into the leg, then leg + screw
                      into the top (two screw couplings), press-on foot caps
  mammut_table_round  round top, 5 legs, otherwise as mammut_table

Frames follow fad_sim/assets/utter.py: the seat/top origin is at the centre of the sitting/table surface, +z its
normal; parts hang below. A leg's origin is on its axis at the foot end (where a foot cap's inside bottom sits),
+z along the leg toward the seat. Every joint is a socket of fad_sim.couple.joint (frame at the mouth, +z into the
socket). Collision geometry is convex: plate boxes/cylinders, skirt and bore rings of boxes, leg hulls, cylinders.
Any leg fits any leg socket, any screw any leg / top socket, any cap any leg.

    builder = newton.ModelBuilder(); ensure_mujoco_attributes(builder)
    h = add_mammut(builder, load_mammut("mammut_chair"))
    ... replicate (nb_world = builder.body_count), finalize, solver = make_solver(model)
    coupling = Coupling(model, solver, h.coupling, nb_world, nworld)
    seat_parts(model, state, coupling, h.assembled_seats(world))     # optional: assembled start state
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import numpy as np
import warp as wp

import newton

from ..couple.joint import LIP_BIT, CouplingBuilder, SocketSpec
from .parts import add_bore_ring, box_inertia, cyl_inertia, hull_mesh, profile_points, tf, zrot
from .utter import ROOT, ensure_mujoco_attributes, mj_attrs, mj_quat_to_wp, shape_cfg

PRODUCTS = {name: os.path.join(ROOT, "assets", "mammut", f"{name}_params.json")
            for name in ("mammut_stool", "mammut_chair", "mammut_table", "mammut_table_round")}
LEG_FRICTION = (0.6, 0.01, 0.002)
SCREW_FRICTION = (0.3, 0.005, 0.0001)
FLIP = mj_quat_to_wp((0, 1, 0, 0))            # 180 deg about x


def load_mammut(name: str, **overrides) -> dict:
    with open(PRODUCTS[name]) as f:
        p = json.load(f)
    p.update(overrides)
    return p


@dataclass
class MammutHandles:
    top: int = -1                                     # seat (stool, chair) or table top
    legs: list = field(default_factory=list)
    caps: list = field(default_factory=list)
    screws: list = field(default_factory=list)
    backrest: int = -1
    sockets: list = field(default_factory=list)       # top sockets for the legs (press) or the screws (screw)
    leg_sockets: list = field(default_factory=list)   # screw sockets in the leg tops (tables)
    cap_sockets: list = field(default_factory=list)   # cap sockets at the leg feet
    back_socket: str = ""
    tips: dict = field(default_factory=dict)          # "leg" | "cap" | "screw_lo" | "screw_hi" | "back" -> tip xform
    sock_xforms: dict = field(default_factory=dict)   # socket name -> xform in its host body
    shapes: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    coupling: object = None                           # fad_sim.couple.joint.CouplingMeta

    def assembled_seats(self, w: int = 0, legs=True, caps=True, backrest=True) -> list:
        """seat_parts() entries that assemble world w: part j into socket j (tip index = part index)."""
        out = []
        n = len(self.legs)
        if legs:
            if self.screws:            # screw into the top first, then the leg moved onto the screw
                for k in range(n):
                    out += [(w, self.sockets[k], k), (w, self.leg_sockets[k], k, "host")]
            else:
                out += [(w, self.sockets[k], k) for k in range(n)]
        if caps:
            out += [(w, self.cap_sockets[k], k) for k in range(len(self.cap_sockets))]
        if backrest and self.back_socket:
            out.append((w, self.back_socket, 0))
        return out


def leg_sites(p: dict):
    """(position on the seat underside plane, leg axis foot -> seat (unit), outward angle) per leg, top frame."""
    out = []
    a = math.radians(p.get("splay_deg", 0.0))
    for k in range(p["n_legs"]):
        if "leg_xy" in p:
            x, y = p["leg_xy"][k]
            phi = math.atan2(y, x)
            r = math.hypot(x, y)
        else:
            phi = math.radians(p.get("leg_phase_deg", 0.0)) + 2 * math.pi * k / p["n_legs"]
            r = p["leg_r"]
        er = np.array([math.cos(phi), math.sin(phi), 0.0])
        u = -math.sin(a) * er + math.cos(a) * np.array([0.0, 0.0, 1.0])
        out.append((r * er + np.array([0.0, 0.0, p["sock_z"]]), u, phi))
    return out


def frame_from_z(origin, z, phi) -> wp.transform:
    """Frame at origin, +z along z, +x toward the outside (radial angle phi) made orthogonal to z."""
    z = np.asarray(z, float) / np.linalg.norm(z)
    x = np.array([math.cos(phi), math.sin(phi), 0.0])
    x = x - z * (x @ z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=1)
    return wp.transform(wp.vec3(*map(float, origin)), wp.quat_from_matrix(wp.mat33(*R.flatten())))


def add_mammut(builder: newton.ModelBuilder, p: dict, *, top_xform: wp.transform | None = None, label_prefix: str = "",
               part_origin=(-0.15, 0.0)) -> MammutHandles:
    """Add one MAMMUT product. Default poses: the seat/top upside down on the floor (as in the instructions), loose parts
    lying in a row on the floor beside it starting at part_origin (x, y offset from the top's edge)."""
    ensure_mujoco_attributes(builder)
    h = MammutHandles(params=p)
    L = lambda s: label_prefix + s
    cfg = shape_cfg(builder)
    lcfg = shape_cfg(builder, friction=LEG_FRICTION)
    scfg = shape_cfg(builder, friction=SCREW_FRICTION)
    cb = CouplingBuilder(builder, label_prefix)
    screw = p["joint"] == "screw"

    def shape(kind, body, label, xform, c, attrs, **kw):
        i = getattr(builder, f"add_shape_{kind}")(body, xform=xform, cfg=c, label=L(label), custom_attributes=attrs, **kw)
        h.shapes[label] = i
        return i

    # ------------------------------------------------------------------ seat / top
    if top_xform is None:
        top_xform = wp.transform(wp.vec3(0.0, 0.0, 0.0005), FLIP)
    t, sk = p["plate_t"], p["skirt_h"]
    round_top = p["top_shape"] == "round"
    if round_top:
        R = p["top_r"]
        I = cyl_inertia(p["mass_top"], R, sk)
        half = (R, R)
    else:
        half = (p["top_x"] / 2, p["top_y"] / 2)
        I = box_inertia(p["mass_top"], p["top_x"], p["top_y"], sk)
    h.top = builder.add_link(xform=top_xform, mass=p["mass_top"], com=wp.vec3(0.0, 0.0, -0.4 * sk),
                             inertia=wp.mat33(*I.flatten()), label=L("top"), lock_inertia=True)
    top_joints = [builder.add_joint_free(h.top, label=L("top_free"))]
    sites = leg_sites(p)
    Lb = p["leg_body_len"]
    if screw:
        S = p["screw"]
        cb_depth = S["hex_t"] + p["seat_gap"]           # counterbore for the hex: seated, the leg top ends seat_gap below the face
        for k, (pos, u, phi) in enumerate(sites):
            X_face = frame_from_z(pos, u, phi)
            X = X_face * tf((0, 0, cb_depth))
            name = f"socket{k}"
            h.sock_xforms[name] = X
            h.sockets.append(name)
            top_joints += cb.add_socket(SocketSpec(name, h.top, top_xform, X, kind="screw", depth=S["len_hi"] - p["seat_gap"],
                                                   pitch=S["pitch"], lip_r=0.6 * S["r_core"], thread_friction=S["thread_friction"]))
    else:
        for k, (pos, u, phi) in enumerate(sites):
            X = frame_from_z(pos, u, phi)
            name = f"socket{k}"
            h.sock_xforms[name] = X
            h.sockets.append(name)
            top_joints += cb.add_socket(SocketSpec(name, h.top, top_xform, X, kind="press", depth=p["peg_len"] - p["seat_gap"],
                                                   press_force=p["press_force"], press_force2=p.get("press_force2"),
                                                   stage_depth=p.get("stage_depth", 1.0), click=True, key_deg=p["key_deg"],
                                                   lip_r=0.5 * p["peg_r"]))
    if "backrest" in p:
        B = p["backrest"]
        X = tf((0.0, B["slot_y"], 0.0), FLIP)          # mouth at the seat surface, +z down into the slot
        h.back_socket = "back"
        h.sock_xforms["back"] = X
        top_joints += cb.add_socket(SocketSpec("back", h.top, top_xform, X, kind="press", depth=B["insert"] - p["seat_gap"],
                                               press_force=B["press_force"], click=True, key_deg=B["key_deg"],
                                               lip_r=0.4 * B["slat_t"]))
    builder.add_articulation(top_joints, label=L("top"))

    # plate (with slots for a backrest), skirt
    if round_top:
        shape("cylinder", h.top, "plate", tf((0, 0, -t / 2)), cfg, mj_attrs(), radius=R, half_height=t / 2)
    elif "backrest" not in p:
        shape("box", h.top, "plate", tf((0, 0, -t / 2)), cfg, mj_attrs(), hx=half[0], hy=half[1], hz=t / 2)
    else:
        B = p["backrest"]
        y0, y1 = B["slot_y"] - B["slot_w"] / 2, B["slot_y"] + B["slot_w"] / 2      # slot band
        hy = half[1]
        shape("box", h.top, "plate_front", tf((0, (y1 + hy) / 2, -t / 2)), cfg, mj_attrs(), hx=half[0], hy=(hy - y1) / 2, hz=t / 2)
        shape("box", h.top, "plate_back", tf((0, (y0 - hy) / 2, -t / 2)), cfg, mj_attrs(), hx=half[0], hy=(y0 + hy) / 2, hz=t / 2)
        edges = [-half[0]]
        for x in B["slat_x"]:
            edges += [x - B["slot_l"] / 2, x + B["slot_l"] / 2]
        edges.append(half[0])
        for n in range(0, len(edges), 2):
            a0, a1 = edges[n], edges[n + 1]
            shape("box", h.top, f"plate_slot{n // 2}", tf(((a0 + a1) / 2, B["slot_y"], -t / 2)), cfg, mj_attrs(),
                  hx=(a1 - a0) / 2, hy=B["slot_w"] / 2, hz=t / 2)
    sh, st = sk - t, p["skirt_t"]
    if round_top:
        nsk = 32
        seg_w = 2 * R * math.tan(math.pi / nsk)
        for j in range(nsk):
            th = 2 * math.pi * j / nsk
            rc = R - st / 2
            shape("box", h.top, f"skirt{j}", tf((rc * math.cos(th), rc * math.sin(th), -t - sh / 2), zrot(th)), cfg, mj_attrs(),
                  hx=st / 2, hy=seg_w / 2, hz=sh / 2)
    else:
        for n, s in enumerate((-1, 1)):
            shape("box", h.top, f"skirt_x{n}", tf((0, s * (half[1] - st / 2), -t - sh / 2)), cfg, mj_attrs(),
                  hx=half[0], hy=st / 2, hz=sh / 2)
            shape("box", h.top, f"skirt_y{n}", tf((s * (half[0] - st / 2), 0, -t - sh / 2)), cfg, mj_attrs(),
                  hx=st / 2, hy=half[1] - st, hz=sh / 2)
    # bosses: bore rings (and a counterbore for the screw hex), a level hull from the bore top up to the plate
    a = math.radians(p.get("splay_deg", 0.0))
    for k, (pos, u, phi) in enumerate(sites):
        X_face = frame_from_z(pos, u, phi)
        if screw:
            S = p["screw"]
            add_bore_ring(builder, h.top, X_face, S["hex_r"] + 0.0008, p["boss_r"], cb_depth, nseg=12, cfg=cfg, attrs=mj_attrs(),
                          label=L(f"cbore{k}"))
            add_bore_ring(builder, h.top, h.sock_xforms[h.sockets[k]], S["r_crest"] + S["clear"], p["boss_r"], S["len_hi"] + 0.004,
                          nseg=12, cfg=cfg, attrs=mj_attrs(), label=L(f"bore{k}"))
            bore_top = pos + u * (cb_depth + S["len_hi"] + 0.004)
            r_end = S["r_crest"]
        else:
            add_bore_ring(builder, h.top, X_face, p["peg_r"] + p["bore_clear"], p["boss_r"], p["peg_len"], nseg=12, cfg=cfg,
                          attrs=mj_attrs(), label=L(f"bore{k}"))
            bore_top = pos + u * p["peg_len"]
            r_end = p["peg_r"]
        z_lo = bore_top[2] + r_end * math.sin(a) + 0.001
        if z_lo < -t - 0.002:
            br = p["boss_r"]
            pts = [np.array([bore_top[0] + dx, bore_top[1] + dy, z]) for dx in (-br, br) for dy in (-br, br) for z in (z_lo, -t)]
            shape("convex_hull", h.top, f"boss{k}", tf((0, 0, 0)), cfg, mj_attrs(), mesh=hull_mesh(pts))

    # ------------------------------------------------------------------ loose parts in a row beside the top
    xr, yr = part_origin
    row = [half[1] + 0.06]

    def next_slot(width):
        y = row[0] + width / 2
        row[0] += width + 0.02
        return y

    lying = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), math.pi / 2)     # part +z along world +x

    # legs
    prof = np.array(p["leg_profile"], float)            # (r, z) from the foot end (z = 0) to the top (z = Lb)
    caps = "cap" in p
    z0 = p["cap"]["stub_len"] if caps else 0.0
    body_prof = prof[prof[:, 1] > z0 + 1e-9]
    body_prof = np.vstack([[[float(np.interp(z0, prof[:, 1], prof[:, 0])), z0]], body_prof])
    top_bore = p["screw"]["len_lo"] + 0.004 if screw else 0.0
    if screw:                                           # the top section of the leg is a bore ring around the screw
        zc = Lb - top_bore
        r_at = float(np.interp(zc, prof[:, 1], prof[:, 0]))
        body_prof = np.vstack([body_prof[body_prof[:, 1] < zc - 1e-9], [[r_at, zc]]])
    body_mesh = hull_mesh(profile_points(body_prof, n=16))
    rmax = float(prof[:, 0].max())
    h.tips["leg"] = tf((0, 0, Lb + p["peg_len"])) if not screw else tf((0, 0, Lb))
    if screw:
        S = p["screw"]
        # leg top socket: mouth at the leg top face, +z down into the leg (x along the leg x)
        X_ls = tf((0, 0, Lb), FLIP)
    if caps:
        C = p["cap"]
        X_cs = tf((0, 0, -C["stub_len"]))              # cap socket: mouth stub_len below the foot end, +z up the leg
    Il = cyl_inertia(p["mass_leg"], rmax * 0.85, Lb)
    for j in range(p["n_legs"]):
        x = wp.transform(wp.vec3(xr - (Lb + 0.02) / 2 - Lb / 2, yr + next_slot(2 * rmax), rmax + 0.001), lying)
        b = builder.add_link(xform=x, mass=p["mass_leg"], com=wp.vec3(0.0, 0.0, 0.45 * Lb), inertia=wp.mat33(*Il.flatten()),
                             label=L(f"leg{j}"), lock_inertia=True)
        joints = [builder.add_joint_free(b, label=L(f"leg{j}_free"))]
        h.legs.append(b)
        if screw:
            name = f"legsock{j}"
            h.sock_xforms[name] = X_ls
            h.leg_sockets.append(name)
            joints += cb.add_socket(SocketSpec(name, b, x, X_ls, kind="screw", depth=S["len_lo"] - p["seat_gap"], pitch=S["pitch"],
                                               lip_r=0.6 * S["r_core"], thread_friction=S["thread_friction"]))
        if caps:
            name = f"capsock{j}"
            h.sock_xforms[name] = X_cs
            h.cap_sockets.append(name)
            joints += cb.add_socket(SocketSpec(name, b, x, X_cs, kind="press", depth=C["stub_len"], press_force=C["press_force"],
                                               click=True, key_deg=None, lip_r=0.4 * C["stub_r"]))
        builder.add_articulation(joints, label=L(f"leg{j}"))
        shape("convex_hull", b, f"leg{j}_body", tf((0, 0, 0)), lcfg, mj_attrs(condim=6), mesh=body_mesh)
        if screw:
            add_bore_ring(builder, b, X_ls, S["r_crest"] + S["clear"], float(prof[-1, 0]), top_bore, nseg=12, cfg=lcfg,
                          attrs=mj_attrs(condim=6), label=L(f"leg{j}_bore"))
        else:
            shape("cylinder", b, f"leg{j}_peg", tf((0, 0, Lb + p["peg_len"] / 2)), cfg,
                  mj_attrs(contype=1 | LIP_BIT, conaffinity=1 | LIP_BIT), radius=p["peg_r"], half_height=p["peg_len"] / 2)
        if caps:
            shape("cylinder", b, f"leg{j}_stub", tf((0, 0, C["stub_len"] / 2)), lcfg, mj_attrs(condim=6),
                  radius=C["stub_r"], half_height=C["stub_len"] / 2)
    # top sockets take any leg (press)
    if not screw:
        for name in h.sockets:
            for b in h.legs:
                cb.add_tip(name, b, h.tips["leg"], "peg")

    # screws (hex centre at the origin, +z toward the long end that goes into the top)
    if screw:
        S = p["screw"]
        hz = S["hex_t"] / 2
        h.tips["screw_hi"] = tf((0, 0, hz + S["len_hi"]))
        h.tips["screw_lo"] = tf((0, 0, -hz - S["len_lo"]), FLIP)
        hexagon = [(S["hex_r"] * math.cos(math.pi / 3 * i + math.pi / 6), S["hex_r"] * math.sin(math.pi / 3 * i + math.pi / 6)) for i in range(6)]
        hex_mesh = hull_mesh([(x, y, z) for x, y in hexagon for z in (-hz, hz)])
        # inertia floor: the real axial inertia (2e-7 kg m^2) makes any hand speed loop at dt 1 ms unstable; the screw is
        # always held by a hand or coupled when it turns (docs/furniture.md)
        Is = np.maximum(cyl_inertia(S["mass"], S["r_crest"], 2 * hz + S["len_hi"] + S["len_lo"]), S["inertia_floor"] * np.eye(3))
        for j in range(p["n_legs"]):
            x = wp.transform(wp.vec3(xr - 0.05, yr + next_slot(2 * S["hex_r"]), S["hex_r"] + 0.001), lying)
            b = builder.add_body(xform=x, mass=S["mass"], inertia=wp.mat33(*Is.flatten()), label=L(f"screw{j}"), lock_inertia=True)
            h.screws.append(b)
            shape("convex_hull", b, f"screw{j}_hex", tf((0, 0, 0)), scfg, mj_attrs(), mesh=hex_mesh)
            tip_attrs = mj_attrs(contype=1 | LIP_BIT, conaffinity=1 | LIP_BIT)
            shape("cylinder", b, f"screw{j}_hi", tf((0, 0, hz + S["len_hi"] / 2)), scfg, tip_attrs, radius=S["r_crest"],
                  half_height=S["len_hi"] / 2)
            shape("cylinder", b, f"screw{j}_lo", tf((0, 0, -hz - S["len_lo"] / 2)), scfg, tip_attrs, radius=S["r_crest"],
                  half_height=S["len_lo"] / 2)
        for name in h.sockets:
            for b in h.screws:
                cb.add_tip(name, b, h.tips["screw_hi"], "hi")
        for name in h.leg_sockets:
            for b in h.screws:
                cb.add_tip(name, b, h.tips["screw_lo"], "lo")

    # foot caps (cup: bottom disc + skirt ring; origin at the inside bottom centre, +z out of the cup)
    if caps:
        C = p["cap"]
        h.tips["cap"] = tf((0, 0, 0))
        Ic = cyl_inertia(C["mass"], C["r_out"], C["h"])
        for j in range(p["n_legs"]):
            x = wp.transform(wp.vec3(xr - 0.05, yr + next_slot(2 * C["r_out"]), C["bottom_t"] + 0.001), wp.quat_identity())
            b = builder.add_body(xform=x, mass=C["mass"], com=wp.vec3(0.0, 0.0, C["h"] / 2 - C["bottom_t"]),
                                 inertia=wp.mat33(*Ic.flatten()), label=L(f"cap{j}"), lock_inertia=True)
            h.caps.append(b)
            shape("cylinder", b, f"cap{j}_bottom", tf((0, 0, -C["bottom_t"] / 2)), lcfg,
                  mj_attrs(condim=6, contype=1 | LIP_BIT, conaffinity=1 | LIP_BIT), radius=C["r_out"], half_height=C["bottom_t"] / 2)
            add_bore_ring(builder, b, tf((0, 0, 0)), C["stub_r"] + C["clear"], C["r_out"], C["h"] - C["bottom_t"], nseg=12,
                          cfg=lcfg, attrs=mj_attrs(condim=6), label=L(f"cap{j}_skirt"))
        for name in h.cap_sockets:
            for b in h.caps:
                cb.add_tip(name, b, h.tips["cap"], "cap")

    # backrest (origin at the bottom centre of the middle slat, +z up the slats; panel on top)
    if "backrest" in p:
        B = p["backrest"]
        h.tips["back"] = tf((0, 0, 0), FLIP)            # +z down, out of the slat end
        Ib = box_inertia(B["mass"], B["panel_x"], B["panel_t"], B["slat_len"] + B["panel_h"])
        flat = wp.quat_from_matrix(wp.mat33(0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0))   # x->y, y->z, z->x: lying flat
        z_low = min(-B["slat_t"] / 2, B.get("panel_dy", 0.0) - B["panel_t"] / 2)
        x = wp.transform(wp.vec3(xr - B["slat_len"], yr + next_slot(B["panel_x"]), -z_low + 0.001), flat)
        b = builder.add_body(xform=x, mass=B["mass"], com=wp.vec3(0.0, 0.0, B["slat_len"] + 0.3 * B["panel_h"]),
                             inertia=wp.mat33(*Ib.flatten()), label=L("backrest"), lock_inertia=True)
        h.backrest = b
        for n, sx in enumerate(B["slat_x"]):
            attrs = mj_attrs(contype=1 | LIP_BIT, conaffinity=1 | LIP_BIT) if sx == 0 else mj_attrs()
            shape("box", b, f"slat{n}", tf((sx, 0, B["slat_len"] / 2)), cfg, attrs, hx=B["slot_l"] / 2 - B["clear"],
                  hy=B["slat_t"] / 2, hz=B["slat_len"] / 2)
        shape("box", b, "panel", tf((0, B.get("panel_dy", 0.0), B["slat_len"] + B["panel_h"] / 2)), cfg, mj_attrs(),
              hx=B["panel_x"] / 2, hy=B["panel_t"] / 2, hz=B["panel_h"] / 2)
        cb.add_tip("back", b, h.tips["back"], "back")
    h.coupling = cb.meta
    return h
