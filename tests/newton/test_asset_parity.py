"""Newton-built UTTER (fad_sim) vs. the upstream MJCF model (g1_utter): compiled MuJoCo models must agree.

Builds both in the convex-thread mode, lets SolverMuJoCo (CPU path, use_mujoco_cpu=True) compile the
Newton model into an MjModel, and compares, after mj_forward at the initial pose:
  - options (timestep, integrator, cone, impratio), counts (bodies, joints, dofs, colliding geoms)
  - per body: mass, world-frame centre of mass, principal inertia
  - per colliding geom, matched by body + world pose: type, size or mesh hull, friction, condim, solref,
    solimp, contype/conaffinity, margin, gap
  - dynamics: one leg screwed in by torque + push (as tests/test_convex_thread.py --engine cpu) on both
    compiled models; depth and turns must track each other.

  python tests/newton/test_asset_parity.py [--seconds 3] [--log bench/results/newton_parity.json]
Needs newton (requirements-newton.txt); runs on CPU.
"""
import argparse, json, math, os, sys, time

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from g1_utter.robot import utter_only_spec                      # noqa: E402  (read-only use of upstream)
from g1_utter.thread_convex import add_convex_threads           # noqa: E402

import newton                                                   # noqa: E402
from fad_sim.thread.convex import DT, build_utter_convex, make_solver   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=3.0, help="length of the dynamic check")
ap.add_argument("--log", default="")
a = ap.parse_args()

# ---- reference: upstream MJCF + convex threads
spec = utter_only_spec(); add_convex_threads(spec); spec.option.timestep = DT
mr = spec.compile(); dr = mujoco.MjData(mr); mujoco.mj_forward(mr, dr)

# ---- Newton: code-generated asset, compiled by SolverMuJoCo
builder, h, info = build_utter_convex()
model = builder.finalize(device="cpu")
solver = make_solver(model, cpu=True)
mn = solver.mj_model
mn.opt.timestep = DT
dn = mujoco.MjData(mn)
dn.qpos[:] = solver.mj_data.qpos
mujoco.mj_forward(mn, dn)

fails, report = [], {}


def site_id(m, name):
    """Site by name; SolverMuJoCo appends "_<shape index>" to Newton site labels."""
    for i in range(m.nsite):
        n = m.site(i).name
        if n == name or (n.startswith(name + "_") and n[len(name) + 1:].isdigit()):
            return i
    raise KeyError(name)




def check(name, ok, detail=""):
    report[name] = dict(ok=bool(ok), detail=detail)
    if not ok:
        fails.append(f"{name}: {detail}")


# same flags as the reference except midphase (see make_solver)
check("opt.disableflags", (mn.opt.disableflags & ~int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)) == mr.opt.disableflags,
      f"ref {mr.opt.disableflags} newton {mn.opt.disableflags}")
# options
for f in ("timestep", "integrator", "cone", "impratio", "noslip_iterations", "iterations", "ls_iterations", "solver"):
    vr, vn = getattr(mr.opt, f), getattr(mn.opt, f)
    check(f"opt.{f}", np.isclose(vr, vn), f"ref {vr} newton {vn}")
for f in ("njnt", "nq", "nv", "neq"):
    check(f, getattr(mr, f) == getattr(mn, f), f"ref {getattr(mr, f)} newton {getattr(mn, f)}")
# the four jointless socket bodies of utter.xml are sites on the Newton top (mass lumped in)
check("nbody", mr.nbody - 4 == mn.nbody, f"ref {mr.nbody} (incl. 4 socket bodies) newton {mn.nbody}")


def composite(m, d, bodies):
    """Mass, world com and world inertia (about the com) of rigidly joined bodies."""
    mass = sum(m.body_mass[b] for b in bodies)
    com = sum(m.body_mass[b] * d.xipos[b] for b in bodies) / mass
    inertia = np.zeros((3, 3))
    for b in bodies:
        R = d.ximat[b].reshape(3, 3); r = d.xipos[b] - com
        inertia += R @ np.diag(m.body_inertia[b]) @ R.T + m.body_mass[b] * (r @ r * np.eye(3) - np.outer(r, r))
    return mass, com, inertia


for b in range(1, mr.nbody):
    name = mr.body(b).name
    if name.startswith("socket"):
        k = int(name[-1])
        sn = site_id(mn, f"socket{k}")
        check(f"socket{k}.frame", np.allclose(dr.xpos[b], dn.site_xpos[sn], atol=1e-6) and
              np.allclose(dr.xmat[b], dn.site_xmat[sn], atol=1e-6), f"{dr.xpos[b]} vs {dn.site_xpos[sn]}")
        continue
    bn = mujoco.mj_name2id(mn, mujoco.mjtObj.mjOBJ_BODY, name)
    if bn < 0:
        check(f"body.{name}", False, "missing in Newton model"); continue
    group = [b] + ([x for x in range(mr.nbody) if mr.body(x).name.startswith("socket")] if name == "top" else [])
    m1, c1, I1 = composite(mr, dr, group)
    m2, c2, I2 = composite(mn, dn, [bn])
    check(f"body.{name}.mass", np.isclose(m1, m2, rtol=1e-6), f"{m1} vs {m2}")
    check(f"body.{name}.com", np.allclose(c1, c2, atol=1e-6), f"{c1} vs {c2}")
    check(f"body.{name}.inertia", np.allclose(I1, I2, rtol=1e-5, atol=1e-9), f"{np.diag(I1)} vs {np.diag(I2)}")
    check(f"body.{name}.jnt", mr.body_jntnum[b] == mn.body_jntnum[bn], f"{mr.body_jntnum[b]} vs {mn.body_jntnum[bn]}")
check("dof_armature", np.allclose(np.sort(mr.dof_armature), np.sort(mn.dof_armature)), "")
check("dof_damping", np.allclose(np.sort(mr.dof_damping), np.sort(mn.dof_damping)), "")
check("dof_frictionloss", np.allclose(np.sort(mr.dof_frictionloss), np.sort(mn.dof_frictionloss)), "")


def colliding(m):
    return [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]


def hull_world(m, d, g):
    mid = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    return v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]


def key(m, d, g):
    return (m.body(m.geom_bodyid[g]).name, int(m.geom_type[g]))


gr, gn = colliding(mr), colliding(mn)
check("n_colliding_geoms", len(gr) == len(gn), f"ref {len(gr)} newton {len(gn)}")
pool = {}
for g in gn:
    pool.setdefault(key(mn, dn, g), []).append(g)
matched, worst_pos = 0, 0.0
for g in gr:
    cands = pool.get(key(mr, dr, g), [])
    if not cands:
        check(f"geom{g}", False, f"no Newton geom on {key(mr, dr, g)}"); continue
    if mr.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        # mesh frames are recentred by the compiler: compare the hull vertices in the world frame
        vr = hull_world(mr, dr, g)
        dist = [np.linalg.norm(dn.geom_xpos[c] - dr.geom_xpos[g]) for c in cands]
    else:
        dist = [np.linalg.norm(dn.geom_xpos[c] - dr.geom_xpos[g]) for c in cands]
    c = cands[int(np.argmin(dist))]
    worst_pos = max(worst_pos, float(min(dist)))
    pool[key(mr, dr, g)].remove(c)
    tag = f"geom[{mr.geom(g).name or g}]"
    if min(dist) > 1e-5:
        check(tag + ".pos", False, f"nearest Newton geom {min(dist) * 1000:.3f} mm away"); continue
    if mr.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        vn = hull_world(mn, dn, c)
        # same point set (order free): every vertex of each hull is a vertex of the other
        dmax = max(np.min(np.linalg.norm(vr[:, None] - vn[None], axis=-1), axis=1).max(),
                   np.min(np.linalg.norm(vn[:, None] - vr[None], axis=-1), axis=1).max())
        if dmax > 2e-6:
            check(tag + ".hull", False, f"hull vertices differ by {dmax * 1000:.4f} mm")
    elif mr.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE:
        nsz = {mujoco.mjtGeom.mjGEOM_CYLINDER: 2, mujoco.mjtGeom.mjGEOM_SPHERE: 1, mujoco.mjtGeom.mjGEOM_CAPSULE: 2}.get(int(mr.geom_type[g]), 3)
        if not np.allclose(mr.geom_size[g][:nsz], mn.geom_size[c][:nsz], atol=1e-7):
            check(tag + ".size", False, f"{mr.geom_size[g]} vs {mn.geom_size[c]}")
        Rr, Rn = dr.geom_xmat[g].reshape(3, 3), dn.geom_xmat[c].reshape(3, 3)
        if not np.allclose(Rr, Rn, atol=1e-5):
            check(tag + ".rot", False, "orientation differs")
    for f, tol in (("geom_friction", 1e-6), ("geom_condim", 0), ("geom_solref", 1e-7), ("geom_solimp", 1e-7),
                   ("geom_contype", 0), ("geom_conaffinity", 0), ("geom_margin", 1e-9), ("geom_gap", 1e-9),
                   ("geom_priority", 0), ("geom_solmix", 1e-7)):
        vr_, vn_ = getattr(mr, f)[g], getattr(mn, f)[c]
        if not np.allclose(vr_, vn_, atol=tol, rtol=1e-6):
            check(f"{tag}.{f}", False, f"{vr_} vs {vn_}")
    matched += 1
check("geoms_matched", matched == len(gr), f"{matched}/{len(gr)}")
report["worst_geom_pos_m"] = worst_pos
report["pieces"] = info["pieces"]


# ---- dynamics: screw leg (k+1)%4 into socket k by torque + push on both compiled models
def screw(m, d, k=0, j=1, yaw=0.0, seconds=3.0):
    mujoco.mj_resetData(m, d)
    d.qpos[:] = q0[m]
    mujoco.mj_forward(m, d)
    l = m.body(f"leg{j}").id
    tip = site_id(m, f"leg{j}_tip")
    if m is mr:
        s = m.body(f"socket{k}").id; frame = lambda: (d.xpos[s], d.xmat[s].reshape(3, 3))
    else:
        s = site_id(m, f"socket{k}"); frame = lambda: (d.site_xpos[s], d.site_xmat[s].reshape(3, 3))
    adr = m.jnt_qposadr[m.body_jntadr[l]]
    P = h.params
    ps, Rs = (x.copy() for x in frame())
    qs = np.zeros(4); mujoco.mju_mat2Quat(qs, Rs.flatten())
    ql = np.zeros(4); mujoco.mju_mulQuat(ql, qs, np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]))
    d.qpos[adr:adr + 3] = ps + Rs[:, 2] * (-0.0015 - (P["leg_len"] + P["collar_t"] + P["stub_len"]))
    d.qpos[adr + 3:adr + 7] = ql
    mujoco.mj_forward(m, d)
    out, ang, tau, spin = [], 0.0, 0.0, 0.0
    for i in range(int(seconds / m.opt.timestep)):
        zs = frame()[1][:, 2]
        if i % 5 == 0:
            v = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, l, v, 0)
            spin = v[:3] @ zs
            tau = np.clip(0.12 + 0.004 * (2 * math.pi - spin), -0.3, 0.3)
        d.xfrc_applied[l] = np.r_[2 * zs, tau * zs]
        mujoco.mj_step(m, d); ang += spin * m.opt.timestep
        if i % 100 == 99:
            out.append((d.time, ang / 2 / math.pi, float((d.site_xpos[tip] - frame()[0]) @ zs)))
    return np.array(out)


q0 = {mr: dr.qpos.copy(), mn: dn.qpos.copy()}
t0 = time.time()
Hr = screw(mr, dr, seconds=a.seconds)
Hn = screw(mn, dn, seconds=a.seconds)
seat = h.params["stub_len"]
dd = np.abs(Hr[:, 2] - Hn[:, 2]).max()
report["dynamics"] = dict(seconds=a.seconds, ref_final_depth_mm=1000 * Hr[-1, 2], newton_final_depth_mm=1000 * Hn[-1, 2],
                          ref_turns=Hr[-1, 1], newton_turns=Hn[-1, 1], max_depth_diff_mm=1000 * dd,
                          wall_s=round(time.time() - t0, 1))
# contact solving is not bit-identical (geom order differs), so compare outcomes, not every step
check("dyn.depth_track", dd < 0.0015, f"max depth difference {1000 * dd:.3f} mm")
check("dyn.same_outcome", (Hr[-1, 2] > seat - 0.0015) == (Hn[-1, 2] > seat - 0.0015),
      f"seated ref {Hr[-1, 2] > seat - 0.0015} newton {Hn[-1, 2] > seat - 0.0015}")

ok = not fails
report["pass"] = ok
for f in fails[:40]:
    print("FAIL", f)
if len(fails) > 40:
    print(f"... {len(fails) - 40} more")
print(json.dumps({k: v for k, v in report.items() if not isinstance(v, dict) or "ok" not in v}, default=float))
print(f"parity: {len(report) - len(fails)} checks ok, {len(fails)} failed | pass {ok}")
if a.log:
    os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
    json.dump(report, open(a.log, "w"), indent=1, default=float)
sys.stdout.flush(); os._exit(0 if ok else 1)
