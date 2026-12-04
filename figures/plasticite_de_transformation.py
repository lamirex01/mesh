"""Figure pédagogique : plasticité de transformation (effet TRIP), de l'atome au macroscopique."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import Polygon, FancyArrowPatch, Rectangle
from scipy.spatial import Voronoi

OUT = sys.argv[1]

AUS, AUS_L, AUS_D = "#7FA7CF", "#E3EDF7", "#2F5D8C"
MAR, MAR_L, MAR_D = "#D1495B", "#F2B8C0", "#8F2335"
INK, GREY, GOLD, GOLD_D = "#22303C", "#8A949E", "#E0A526", "#8A6208"
CAP = "#41505E"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": INK,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
})

fig = plt.figure(figsize=(16, 11), facecolor="white")
gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1], left=0.03, right=0.975, top=0.875,
                      bottom=0.075, wspace=0.06, hspace=0.17)
axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
axC, axD = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

fig.text(0.5, 0.958, "Plasticité de transformation (effet TRIP)", ha="center", fontsize=23, fontweight="bold")
fig.text(0.5, 0.920, "Transformation martensitique γ → α′ sous contrainte : de la maille cristalline à la déformation macroscopique",
         ha="center", fontsize=12.5, color=GREY)


def tag(ax, letter, title):
    ax.text(0.0, 1.045, letter, transform=ax.transAxes, fontsize=14, fontweight="bold", color="white",
            ha="center", va="center", bbox=dict(boxstyle="circle,pad=0.28", fc=INK, ec="none"))
    ax.text(0.035, 1.045, title, transform=ax.transAxes, fontsize=13.5, fontweight="bold", va="center")


def lens(c, ang_deg, L, W, n=60):
    a = np.deg2rad(ang_deg)
    d, nr = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    t = np.linspace(0, 1, n)
    u, w = (t - .5) * L, W / 2 * (1 - (2 * t - 1) ** 2)
    top = np.array(c) + u[:, None] * d + w[:, None] * nr
    bot = np.array(c) + u[::-1, None] * d - w[::-1, None] * nr
    return np.vstack([top, bot])


def arrow(ax, p0, p1, color, lw=2.4, ms=22, z=8, **kw):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, zorder=z, **kw))


# =======================================================================
# (a) Échelle du grain
# =======================================================================
ax = axA
tag(ax, "a", "Échelle du grain  (≈ 10 µm)")
frame = Rectangle((0, 0), 10, 10, transform=ax.transData)
ax.add_patch(Rectangle((0, 0), 10, 10, fc=AUS_L, ec="none"))
gpoly = np.array([(1.7, 2.1), (4.3, 0.9), (7.7, 1.2), (9.0, 4.3), (8.3, 7.9), (4.8, 9.2), (1.6, 7.7), (0.8, 4.6)])
ctr_g = gpoly.mean(axis=0)
for v, jit in zip(gpoly, [0.0, 0.3, -0.2, 0.2, -0.3, 0.1, 0.25, -0.15]):
    dirv = (v - ctr_g) / np.linalg.norm(v - ctr_g)
    dirv = dirv + jit * np.array([-dirv[1], dirv[0]])
    ln_, = ax.plot([v[0], v[0] + 14 * dirv[0]], [v[1], v[1] + 14 * dirv[1]], color=GREY, lw=1.8, zorder=2)
    ln_.set_clip_path(Rectangle((0, 0), 10, 10, transform=ax.transData))
gp = Polygon(gpoly, fc=AUS, ec=GREY, lw=2.0, zorder=3)
ax.add_patch(gp)
gpath = Path(gpoly)
gc = gpoly.mean(axis=0)

fav, unf = 54, -36
dF = np.array([np.cos(np.deg2rad(fav)), np.sin(np.deg2rad(fav))])
nF = np.array([-dF[1], dF[0]])
clip_grain = lambda: Polygon(gpoly, transform=ax.transData)

def chord(c0, d):
    ts = np.linspace(-9, 9, 721)
    pts = c0 + ts[:, None] * d
    ins = gpath.contains_points(pts)
    if not ins.any():
        return None
    t = ts[ins]
    return t.min(), t.max()

offs = np.arange(-4.5, 4.6, 1.15)
gaps = []
for i, off in enumerate(offs):
    c0 = gc + off * nF
    ch = chord(c0, dF)
    if ch is None:
        continue
    t0, t1 = ch
    L = (t1 - t0) * (0.93 if i % 2 else 0.78)
    ctr = c0 + (t0 + t1) / 2 * dF
    pl = Polygon(lens(ctr, fav, L, 0.36), fc=MAR, ec=MAR_D, lw=0.8, zorder=4)
    ax.add_patch(pl); pl.set_clip_path(clip_grain())
    gaps.append((c0 + 0.575 * nF, t0, t1))

# variante défavorable : plaquettes courtes, pâles
dU = np.array([np.cos(np.deg2rad(unf)), np.sin(np.deg2rad(unf))])
for off, sh in [(-2.2, -0.6), (0.4, 0.5), (2.6, -0.2)]:
    ctr = gc + off * np.array([-dU[1], dU[0]]) + sh * dU + 0.2 * dF
    pl = Polygon(lens(ctr, unf, 1.7, 0.24), fc=MAR_L, ec=MAR, lw=0.7, zorder=3)
    ax.add_patch(pl); pl.set_clip_path(clip_grain())

# dislocations dans l'austénite entre les plaquettes
dis = []
for (c0, t0, t1), s in zip(gaps[:-1], np.linspace(.25, .7, len(gaps) - 1)):
    p = c0 + (t0 + (t1 - t0) * s) * dF
    if gpath.contains_point(p, radius=-0.35):
        ax.plot(*p, marker=r"$\perp$", ms=12, color=AUS_D, ls="none", zorder=6)
        dis.append(p)

# contrainte appliquée (dans les limites de l'axe)
for x in (2.2, 5.0, 7.8):
    arrow(ax, (x, 10.25), (x, 11.55), INK, lw=2.6, ms=22)
    arrow(ax, (x, -0.25), (x, -1.55), INK, lw=2.6, ms=22)
ax.text(8.9, 10.95, "σ", fontsize=21, fontstyle="italic", fontweight="bold", va="center")
ax.text(8.9, -0.95, "σ", fontsize=21, fontstyle="italic", fontweight="bold", va="center")

def callout(txt, xy, xyt, color, bold=True, fs=10.8):
    ax.annotate(txt, xy=xy, xytext=xyt, fontsize=fs, color=color, fontweight="bold" if bold else "normal",
                va="center", ha="left", arrowprops=dict(arrowstyle="-", color=color, lw=1.3,
                                                       shrinkA=2, shrinkB=0), zorder=9)

mid_pl = gc + offs[4] * nF + 0.6 * dF
callout("plaquettes de martensite α′\n(variante favorable à σ)", gc + 1.15 * nF + 0.8 * dF, (11.0, 8.2), MAR)
callout("variante défavorable à σ\n(peu formée)", gc + 0.4 * np.array([-dU[1], dU[0]]) + 0.5 * dU + 0.2 * dF, (11.0, 6.0), "#B05A66", bold=False, fs=10.2)
callout("austénite γ déformée\nplastiquement (dislocations ⊥)", min(dis, key=lambda p: p[1]) if dis else gc, (11.0, 2.3), AUS_D)
ax.text(0.2, 9.6, "joints de grains", fontsize=9.5, color="#566069", fontstyle="italic", va="center", zorder=9)
ax.set_xlim(-0.2, 22.2); ax.set_ylim(-2.2, 12.4); ax.set_aspect("equal"); ax.axis("off")

# =======================================================================
# (b) Échelle atomique
# =======================================================================
ax = axB
tag(ax, "b", "Échelle atomique  (≈ 0,3 nm)")
al = np.deg2rad(22)
tv, nv = np.array([np.cos(al), np.sin(al)]), np.array([-np.sin(al), np.cos(al)])
gsh, edl = 0.30, 0.09
D = gsh * tv + edl * nv
c1, h = -1.6, 4.2
I, J = np.meshgrid(np.arange(-14, 15), np.arange(-11, 12))
P = np.stack([I.ravel(), J.ravel()], 1).astype(float)
s = P @ nv
Pn = P + np.clip(s - c1, 0, h)[:, None] * D
cols = np.where((s > c1) & (s < c1 + h), MAR, AUS)
xl, yl = (-8.6, 8.6), (-6.4, 6.4)
m = (Pn[:, 0] > xl[0] + .35) & (Pn[:, 0] < xl[1] - .35) & (Pn[:, 1] > yl[0] + .35) & (Pn[:, 1] < yl[1] - .35)
ax.add_patch(Rectangle((xl[0], yl[0]), xl[1] - xl[0], yl[1] - yl[0], fc="#F7F9FB", ec=GREY, lw=1.2, zorder=0))
Lh = 16
low = np.array([nv * c1 - tv * Lh, nv * c1 + tv * Lh])
upp = np.array([nv * (c1 + h) - tv * Lh, nv * (c1 + h) + tv * Lh]) + h * D
band = Polygon(np.vstack([low, upp[::-1]]), fc=MAR_L, ec="none", alpha=.55, zorder=1)
ax.add_patch(band)
band.set_clip_path(Rectangle((xl[0], yl[0]), xl[1] - xl[0], yl[1] - yl[0], transform=ax.transData))
for ln in (low, upp):
    l_, = ax.plot(ln[:, 0], ln[:, 1], color=MAR, lw=1.7, ls=(0, (5, 3)), zorder=2)
    l_.set_clip_path(Rectangle((xl[0], yl[0]), xl[1] - xl[0], yl[1] - yl[0], transform=ax.transData))
ax.scatter(Pn[m, 0], Pn[m, 1], s=215, c=cols[m], edgecolors="white", linewidths=1.2, zorder=3)

def Fm(p):
    return p + np.clip(p @ nv - c1, 0, h) * D
def cell(x0, y0):
    return Polygon([Fm(np.array([x0, y0]) + q) for q in ([0, 0], [1, 0], [1, 1], [0, 1])], fc="none", lw=2.3, zorder=4)
cA = cell(-6, -5); cA.set_edgecolor(AUS_D); ax.add_patch(cA)
cM = cell(-1, 0); cM.set_edgecolor(MAR_D); ax.add_patch(cM)

lab = dict(zorder=9, fontsize=10.8, fontweight="bold")
bx = lambda ec: dict(boxstyle="round,pad=0.28", fc="white", ec=ec, lw=1.2, alpha=.96)
ax.text(xl[0] + .5, yl[1] - .6, "austénite γ", color=AUS_D, va="center", bbox=bx(AUS), **lab)
ax.text(xl[1] - .5, yl[0] + .6, "austénite γ", color=AUS_D, va="center", ha="right", bbox=bx(AUS), **lab)
ax.text(-5.8, -6.0, "maille γ (CFC)", color=AUS_D, va="center", ha="left", fontsize=10, fontweight="bold", zorder=9, bbox=bx(AUS_D))
ax.text(-5.2, 0.404 * -5.2 - 1.73 + 2.3, "martensite α′", color=MAR_D, va="center", ha="center", bbox=bx(MAR), **lab)

# cisaillement : flèche dans la plaque + étiquette
mid = nv * (c1 + h / 2) + tv * 4.8 + D * h / 2
arrow(ax, mid - tv * 1.7, mid + tv * 1.7, GOLD, lw=3.2, ms=24)
ax.text(2.6, 5.35, "cisaillement\n(déformation de Bain)", color=GOLD_D, ha="center", va="center",
        bbox=bx(GOLD), **lab)
# dilatation
dm = nv * (c1 + h) - tv * 5.2 + D * h
arrow(ax, dm, dm + nv * 1.9, GOLD, lw=3.0, ms=22)
ax.text(dm[0] - 0.3, dm[1] + 3.0, "dilatation\nΔV/V ≈ +4 %", color=GOLD_D, ha="center", va="center", bbox=bx(GOLD), **lab)
# interface
ip = nv * c1 + tv * 4.2
ax.annotate("plan d'accolement\n(interface cohérente)", xy=ip, xytext=(ip[0] + 0.6, ip[1] - 3.2), color=MAR_D, fontsize=10.2,
            fontstyle="italic", fontweight="bold", ha="center", va="center", zorder=9, bbox=bx(MAR),
            arrowprops=dict(arrowstyle="-|>", color=MAR_D, lw=1.3))
ax.set_xlim(xl[0] - .1, xl[1] + .1); ax.set_ylim(yl[0] - .1, yl[1] + .1); ax.set_aspect("equal"); ax.axis("off")

# =======================================================================
# (c) Mécanismes
# =======================================================================
ax = axC
tag(ax, "c", "Deux mécanismes → une déformation irréversible")
ax.set_xlim(0, 23); ax.set_ylim(0, 11.8); ax.axis("off"); ax.set_aspect("equal")
S, Y0 = 5.4, 3.5
X0, X1, GX = 0.6, 8.4, 18.6

def pane(x0):
    ax.add_patch(Rectangle((x0, Y0), S, S, fc=AUS_L, ec=GREY, lw=1.3, ls=(0, (4, 3)), zorder=1))

def put(x0, items):
    clip = Rectangle((x0, Y0), S, S, transform=ax.transData)
    for cx, cy, a, L, w, col in items:
        pl = Polygon(lens((x0 + cx * S, Y0 + cy * S), a, L, w), fc=col, ec=MAR_D, lw=.7, zorder=4)
        ax.add_patch(pl); pl.set_clip_path(clip)

cs = [(.22, .22), (.58, .18), (.84, .3), (.3, .55), (.7, .52), (.16, .82), (.5, .8), (.85, .82)]
angs = [52, -52, 20, 128, -20, 78, -78, 35]
cols4 = ["#D1495B", "#E58A5C", "#B8527D", "#C9473D", "#E39B5B", "#A9496E", "#D86A4A", "#BF4E7F"]
pane(X0)
put(X0, [(cx, cy, a, 2.9, .48, c) for (cx, cy), a, c in zip(cs, angs, cols4)])
ax.text(X0 + S / 2, 10.65, "sans contrainte", ha="center", fontsize=11.5, fontweight="bold")
ax.text(X0 + S / 2, Y0 - .5, "variantes aléatoires :\nles formes se compensent\n⇒ déformation macro ≈ 0", ha="center", va="top",
        fontsize=9.6, color=CAP, linespacing=1.35)

pane(X1)
ex, ey = 0.10, 0.17
w2, h2 = S * (1 - ex * .55), S * (1 + ey)
ax.add_patch(Rectangle((X1 + (S - w2) / 2, Y0 - (h2 - S) / 2), w2, h2, fc="none", ec=MAR, lw=2.8, zorder=5))
put(X1, [(cx, cy, 54 + (-5 if j % 2 else 5), 3.2, .52, MAR) for j, (cx, cy) in enumerate(cs)])
for xx in (X1 + 1.2, X1 + 2.7, X1 + 4.2):
    arrow(ax, (xx, Y0 + S + .55), (xx, Y0 + S + 1.45), INK, lw=2.2, ms=17)
ax.text(X1 + S + .4, Y0 + S + 1.0, "σ", fontsize=16, fontstyle="italic", fontweight="bold", va="center")
ax.text(X1 + S / 2, 10.65, "sous contrainte σ", ha="center", fontsize=11.5, fontweight="bold")
ax.text(X1 + S / 2, Y0 - h2 / 2 + S / 2 - .55 - 0.0, "effet Magee :\nsélection de variantes\n⇒ allongement suivant σ",
        ha="center", va="top", fontsize=9.6, color=CAP, linespacing=1.35)
arrow(ax, (X0 + S + .35, Y0 + S / 2), (X1 - .35, Y0 + S / 2), GREY, lw=2.2, ms=20)
ax.text((X0 + S + X1) / 2, Y0 + S / 2 + .7, "σ", ha="center", fontsize=14, fontstyle="italic", fontweight="bold", color=GREY)

r = 2.35
GY = Y0 + S / 2
ax.add_patch(Rectangle((GX - r, GY - r), 2 * r, 2 * r, fc=AUS, ec=AUS_D, lw=1.4, alpha=.55, zorder=1))
pl = Polygon(lens((GX, GY), 40, 5.4, 1.0), fc=MAR, ec=MAR_D, lw=.8, zorder=4)
ax.add_patch(pl); pl.set_clip_path(Rectangle((GX - r, GY - r), 2 * r, 2 * r, transform=ax.transData))
n40 = np.array([-np.sin(np.deg2rad(40)), np.cos(np.deg2rad(40))]); d40 = np.array([np.cos(np.deg2rad(40)), np.sin(np.deg2rad(40))])
for sg in (1, -1):
    for dd in (-1.0, 0, 1.0):
        b = np.array([GX, GY]) + sg * n40 * 0.95 + dd * d40
        if abs(b[0] - GX) < r - .3 and abs(b[1] - GY) < r - .6:
            arrow(ax, b, b + sg * n40 * .75, AUS_D, lw=1.7, ms=11, z=6)
for dx_, dy_ in [(-1.55, 1.45), (1.5, -1.5), (-1.5, -1.45), (1.55, 1.5), (0.0, 1.85), (0.2, -1.85)]:
    ax.plot(GX + dx_, GY + dy_, marker=r"$\perp$", ms=11, color=AUS_D, ls="none", zorder=7)
ax.text(GX, 10.65, "effet Greenwood–Johnson", ha="center", fontsize=11.5, fontweight="bold")
ax.text(GX, Y0 - .5, "gonflement de la plaquette ⇒\nmicro-plasticité de\nl'austénite, orientée par σ", ha="center", va="top",
        fontsize=9.6, color=CAP, linespacing=1.35)

# =======================================================================
# (d) Conséquence macroscopique
# =======================================================================
ax = axD
tag(ax, "d", "Conséquence : écrouissage et ductilité accrus")
eps = np.linspace(0, 0.8, 4000)
def curve(delta, fc=0.16, fw=0.06):
    f = 1 / (1 + np.exp(-(eps - fc) / fw)); f = (f - f[0]) / (1 - f[0])
    return 330 + 470 * (1 - np.exp(-eps / 0.13)) + delta * f, f
def nominal(sig):
    e, s_ = np.expm1(eps), sig / np.exp(eps)
    return e, s_, int(np.argmax(s_))
def with_neck(e, s_, k, drop):
    t = np.linspace(0, 1, 50)
    return np.r_[e[:k + 1], e[k] + .06 * t], np.r_[s_[:k + 1], s_[k] * (1 - drop * t ** 1.6)]
sig0, _ = curve(0); sig1, f1 = curve(520)
e0, s0, k0 = nominal(sig0); e1, s1, k1 = nominal(sig1)
ea, sa = with_neck(e0, s0, k0, .09); eb, sb = with_neck(e1, s1, k1, .11)
X0p, X1p = e0[k0] * 100, e1[k1] * 100
ax.plot(ea * 100, sa, color=AUS_D, lw=3, label="acier sans transformation (écrouissage seul)")
ax.plot(eb * 100, sb, color=MAR, lw=3, label="acier TRIP (γ → α′)")
ax.plot(X0p, s0[k0], "o", ms=9, mfc="white", mec=AUS_D, mew=2.5, zorder=5)
ax.plot(X1p, s1[k1], "o", ms=9, mfc="white", mec=MAR, mew=2.5, zorder=5)
ax.annotate("début de striction", xy=(X0p, s0[k0]), xytext=(X0p + 9, s0[k0] - 260), fontsize=10, color=AUS_D, ha="center",
            fontweight="bold", arrowprops=dict(arrowstyle="-|>", color=AUS_D, lw=1.2))
ax.annotate("striction retardée", xy=(X1p, s1[k1]), xytext=(X1p + 6, s1[k1] - 260), fontsize=10, color=MAR, ha="center",
            fontweight="bold", arrowprops=dict(arrowstyle="-|>", color=MAR, lw=1.2))
ax.annotate("", xy=(X1p, 150), xytext=(X0p, 150), arrowprops=dict(arrowstyle="<|-|>", color=GOLD, lw=2.6))
ax.text((X0p + X1p) / 2, 185, "gain d'allongement uniforme", ha="center", va="bottom", fontsize=10, color=GOLD_D, fontweight="bold")
ax.set_xlim(0, 50); ax.set_ylim(0, 1500)
ax.set_xlabel("Allongement conventionnel (%)"); ax.set_ylabel("Contrainte conventionnelle (MPa)")
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.grid(alpha=.18)
ax.legend(loc="upper left", frameon=False, fontsize=10.2)
ax2 = ax.twinx()
ax2.plot(eb[:k1 + 1] * 100, f1[:k1 + 1] * 100, color=MAR, lw=2, ls=(0, (4, 3)))
ax2.set_ylim(0, 100); ax2.set_ylabel("Fraction de martensite α′ (%)", color=MAR)
ax2.tick_params(axis="y", colors=MAR); ax2.spines["right"].set_color(MAR); ax2.spines["top"].set_visible(False)
kk = np.searchsorted(eb * 100, 27)
ax2.annotate("fraction de martensite α′\n(pointillés)", xy=(17, f1[np.searchsorted(e1, 0.17)] * 100), xytext=(7.5, 70), fontsize=9.8,
             color=MAR, fontstyle="italic", ha="center", arrowprops=dict(arrowstyle="-|>", color=MAR, lw=1.1))
ax.text(0.99, 0.015, "schéma qualitatif", transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5, color=GREY, fontstyle="italic")

fig.text(0.5, 0.012,
         "Schéma pédagogique : angles, épaisseur des plaquettes, cisaillement et dilatation volontairement exagérés. "
         "Ordres de grandeur : cisaillement de transformation ≈ 0,2 ; ΔV/V ≈ 2–4 %.",
         ha="center", fontsize=9.3, color=GREY)
fig.savefig(OUT + ".png", dpi=170, facecolor="white")
fig.savefig(OUT + ".svg", facecolor="white")
print("ok", X0p, X1p)
