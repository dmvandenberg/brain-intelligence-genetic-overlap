"""
1. Builds one table of the genetic correlations (rg) of every brain phenotype
   with IQ and non-cognitive EA (all_rg_se.tsv) and the jackknife test of
   their difference, delta = rg IQ - rg NonCog EA (all_rg_diff_test.tsv),
   with Benjamini-Hochberg q-values within each phenotype set. The table is
   written as the supplementary table (supp_table_rg.tsv).
2. Draws the figure from that table (significance: q < 0.05):
     a  cortical surface area and thickness (DK atlas): rg IQ and rg NonCog EA
        on the cortex, and rg IQ against rg NonCog EA with a weighted Deming fit
     b  structural and functional connectivity networks (spider charts)
     c  white-matter FA on the JHU atlas: rg IQ, rg NonCog EA and delta

Run in the enigma conda env, from any folder:   python code/plot_rg_figure.py
Inputs (project folder): data/all_rg_se.tsv, data/all_rg_diff_test.tsv,
    atlas_jhu/JHU_space-MNI152NLin6_res-1x1x1.nii.gz
Outputs (project folder): supp_table_rg.tsv, rg_figure.pdf, rg_figure.png,
    rg_figure_fits.tsv; cortex renders in brain_renders/
"""

import os
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.lines import Line2D
from PIL import Image
from scipy import stats
import nibabel as nib
from nilearn import datasets, plotting
import vtk
vtk.vtkRenderWindow().SetOffScreenRendering(1)
from enigmatoolbox.plotting import plot_cortical
from enigmatoolbox.utils.parcellation import parcel_to_surface

# panel a: SA / CT adjusted for total SA / mean thickness, or unadjusted
ADJUSTED = False
OUT = "rg_figure_adjusted" if ADJUSTED else "rg_figure"

# phenotype set (FDR family) and the pattern that picks its trait1 names
SETS = [
    ("Cortical surface area (unadjusted)",
     r"^ENIGMA3_mixed_se_wo_Mean_(?P<region>[a-z]+)_surfavg"),
    ("Cortical surface area (adjusted for total SA)",
     r"^ENIGMA3_mixed_se_wSA_Mean_(?P<region>[a-z]+)_surfavg"),
    ("Cortical thickness (unadjusted)",
     r"^ENIGMA3_mixed_se_wo_Mean_(?P<region>[a-z]+)_thickavg"),
    ("Cortical thickness (adjusted for mean thickness)",
     r"^ENIGMA3_mixed_se_wTHICK_Mean_(?P<region>[a-z]+)_thickavg"),
    ("Total cortical surface area",
     r"^ENIGMA3_mixed_se_Full_(?P<region>SurfArea)_"),
    ("Mean cortical thickness",
     r"^ENIGMA3_mixed_se_Full_(?P<region>Thickness)_"),
    ("Subcortical volume", r"^IDP_T1_FIRST_(?P<region>.+)_volume$"),
    ("Connectivity (structural and functional)",
     r"^Tissinketal_eNeuro2023_(?P<region>[SF]C_.+)_EUR$"),
    ("White-matter FA", r"^(?P<region>[A-Za-z]+)_FA$"),
    ("Brain age", r"^brainage2025\.full\.eur\.(?P<region>\w+)$"),
    ("EEG", r"^(?P<region>(alpha|beta|broad|delta|theta)Cz|alphaOcc|peakOcc"
            r"|pwr_(cz|occ)_\w+)$"),
]
SA_SET = SETS[1][0] if ADJUSTED else SETS[0][0]
CT_SET = SETS[3][0] if ADJUSTED else SETS[2][0]

DK = ["bankssts", "caudalanteriorcingulate", "caudalmiddlefrontal", "cuneus",
      "entorhinal", "fusiform", "inferiorparietal", "inferiortemporal",
      "isthmuscingulate", "lateraloccipital", "lateralorbitofrontal",
      "lingual", "medialorbitofrontal", "middletemporal", "parahippocampal",
      "paracentral", "parsopercularis", "parsorbitalis", "parstriangularis",
      "pericalcarine", "postcentral", "posteriorcingulate", "precentral",
      "precuneus", "rostralanteriorcingulate", "rostralmiddlefrontal",
      "superiorfrontal", "superiorparietal", "superiortemporal",
      "supramarginal", "frontalpole", "temporalpole", "transversetemporal",
      "insula"]   # ENIGMA toolbox order, alphabetical, insula last

# (network, spoke label)
NETWORKS = [("Default", "Default"), ("Dorsal.Attention", "Dorsal att."),
            ("Frontoparietal", "Fronto-\nparietal"), ("Limbic", "Limbic"),
            ("Somatomotor", "Somatomotor"),
            ("Ventral.Attention", "Ventral att."), ("Visual", "Visual"),
            ("global", "Global")]

# ENIGMA-DTI tract -> JHU ICBM-DTI-81 label ids (left and right). IFO has no
# JHU label; Average FA is shown as a swatch under the slices.
JHU = {"GCC": [3], "BCC": [4], "SCC": [5], "FX": [6], "CST": [7, 8],
       "ALIC": [17, 18], "PLIC": [19, 20], "RLIC": [21, 22],
       "SCR": [25, 26], "PCR": [27, 28], "PTR": [29, 30], "SS": [31, 32],
       "EC": [33, 34], "CGC": [35, 36], "CGH": [37, 38], "FXST": [39, 40],
       "SLF": [41, 42], "SFO": [43, 44], "UNC": [45, 46]}
FA_CUTS_Z = [22, -2, -20]   # axial slices (MNI z, mm); together they show
                            # every significant tract

GREY = "#c7c7c7"            # not significant
DELTA_CMAP = LinearSegmentedColormap.from_list(
    "delta", ["#0e6e4b", "#1baf7a", "#f0efec", "#6250d6", "#382c8c"])

matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 7, "text.color": "#222222", "axes.labelcolor": "#222222",
    "pdf.fonttype": 42})


# ─────────────────────────────────────────────
# 1. TABLE
# ─────────────────────────────────────────────
def get_phenotype_set(trait1):
    for name, pattern in SETS:
        m = re.search(pattern, trait1)
        if m:
            return name, m["region"]
    raise ValueError(f"{trait1} matches no phenotype set")


def build_table():
    long = pd.read_csv("data/all_rg_se.tsv", sep="\t")
    rg = long.pivot(index="trait1", columns="p2", values=["rg", "se", "p"])
    diff = pd.read_csv("data/all_rg_diff_test.tsv",
                       sep="\t").set_index("region")
    # the diff file names regions as in the S matrices (p1), where e.g. '+'
    # has become '_'; trait1 keeps the original GWAS name
    key = long.drop_duplicates("trait1").set_index("trait1")["p1"][rg.index]

    t = pd.DataFrame({
        "rg_IQ": rg["rg", "IQ"], "se_IQ": rg["se", "IQ"],
        "p_IQ": rg["p", "IQ"],
        "rg_non-cog_EA": rg["rg", "NonCogEA"],
        "se_non-cog_EA": rg["se", "NonCogEA"],
        "p_non-cog_EA": rg["p", "NonCogEA"],
        "delta": diff["theta"].reindex(key).to_numpy(),
        "delta_se": diff["se_theta_jk"].reindex(key).to_numpy(),
        "p_delta": diff["p_jk"].reindex(key).to_numpy(),
    })
    t[["phenotype_set", "region"]] = [get_phenotype_set(s) for s in t.index]

    for test in ("IQ", "non-cog_EA", "delta"):
        t[f"p_{test}_FDR"] = t.groupby("phenotype_set")[f"p_{test}"].transform(
            stats.false_discovery_control)

    t["set_order"] = t["phenotype_set"].map({s: k for k, (s, _) in
                                             enumerate(SETS)})
    t = t.sort_values(["set_order", "region"]).reset_index()
    return t[["trait1", "phenotype_set", "region",
              "rg_IQ", "se_IQ", "p_IQ", "p_IQ_FDR",
              "rg_non-cog_EA", "se_non-cog_EA", "p_non-cog_EA",
              "p_non-cog_EA_FDR",
              "delta", "delta_se", "p_delta", "p_delta_FDR"]]

# ─────────────────────────────────────────────
# 2. FIGURE PIECES
# ─────────────────────────────────────────────
def nice_limit(values, step=0.05):
    v = np.nanmax(np.abs(np.asarray(values, dtype=float)))
    return np.ceil(v / step - 1e-9) * step


def crop_white(img):
    ys, xs = np.where((np.asarray(img) < 250).any(axis=2))
    return img.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))


def cortex_image(values, lim, name):
    """Right hemisphere, lateral | medial; values per DK region, NaN = grey.
    The DK GWAS are bilateral averages, so both hemispheres get the same."""
    path = f"brain_renders/{name}.png"
    v = values.reindex(DK).to_numpy(dtype=float)
    plot_cortical(array_name=parcel_to_surface(np.tile(v, 2), "aparc_fsa5"),
                  surface_name="fsa5", cmap="RdBu_r", color_range=(-lim, lim),
                  filename=path, zoom=1.2, size=(2400, 600), color_bar=False,
                  screenshot=True, transparent_bg=False,
                  nan_color=(0.78, 0.78, 0.78, 1), interactive=False)
    # the rendered strip is: lh lateral, lh medial, rh medial, rh lateral
    strip = Image.open(path).convert("RGB")
    w = strip.width // 4
    lat, med = [crop_white(strip.crop((k * w, 0, (k + 1) * w, strip.height)))
                for k in (3, 2)]
    out = Image.new("RGB", (lat.width + 30 + med.width,
                            max(lat.height, med.height)), "white")
    out.paste(lat, (0, (out.height - lat.height) // 2))
    out.paste(med, (lat.width + 30, (out.height - med.height) // 2))
    return out


def colorbar(fig, ax, cmap, lim, label, ns_left=False):
    cb = fig.colorbar(plt.cm.ScalarMappable(Normalize(-lim, lim), cmap),
                      cax=ax, orientation="horizontal")
    cb.set_ticks([-lim, 0, lim])
    cb.set_ticklabels([f"{-lim:.2f}", "0", f"{lim:.2f}"])
    cb.ax.tick_params(labelsize=6, length=2, pad=1.5)
    cb.outline.set_linewidth(0.4)
    cb.set_label(label, fontsize=6.5, labelpad=2)
    # grey swatch for "n.s.": left of the bar, or under its right end
    if ns_left:
        rect, txt, ha = (-0.13, 0, 0.08, 1), (-0.16, 0.5), "right"
    else:
        rect, txt, ha = (1.04, -3.4, 0.08, 1.2), (1.15, -2.8), "left"
    ax.add_patch(plt.Rectangle(rect[:2], *rect[2:], transform=ax.transAxes,
                               facecolor=GREY, edgecolor="none", clip_on=False))
    ax.text(*txt, "n.s.", transform=ax.transAxes, fontsize=6, va="center",
            ha=ha, color="#666666")


def york(x, y, sx, sy):
    """Weighted Deming fit: intercept, slope."""
    wx, wy = 1 / sx**2, 1 / sy**2
    b = np.polyfit(x, y, 1)[0]
    for _ in range(200):
        W = wx * wy / (wx + b**2 * wy)
        xbar, ybar = W @ x / W.sum(), W @ y / W.sum()
        U, V = x - xbar, y - ybar
        beta = W * (U / wy + b * V / wx)
        b_new = np.sum(W * beta * V) / np.sum(W * beta * U)
        done = abs(b_new - b) < 1e-12
        b = b_new
        if done:
            break
    return ybar - b * xbar, b


def deming_fit(df):
    """rg IQ (y) on rg NonCog EA (x), weighted by the SEs of both; 95% CI of
    the slope from a delete-one-region jackknife (as R's deming package)."""
    x, y = df["rg_non-cog_EA"].to_numpy(), df["rg_IQ"].to_numpy()
    sx, sy = df["se_non-cog_EA"].to_numpy(), df["se_IQ"].to_numpy()
    a, b = york(x, y, sx, sy)
    n = len(x)
    slopes = np.array([york(x[k], y[k], sx[k], sy[k])[1]
                       for k in ~np.eye(n, dtype=bool)])
    se = np.sqrt((n - 1) / n * np.sum((slopes - slopes.mean())**2))
    t = stats.t.ppf(0.975, n - 1)
    return dict(n=n, slope=b, se_slope_jk=se, ci_lo=b - t * se,
                ci_hi=b + t * se, intercept=a)


def draw_scatter(ax, df, fit, lim, legend):
    ax.axhline(0, color="#cccccc", lw=0.4, zorder=0)
    ax.axvline(0, color="#cccccc", lw=0.4, zorder=0)
    ax.errorbar(df["rg_non-cog_EA"], df["rg_IQ"], xerr=df["se_non-cog_EA"],
                yerr=df["se_IQ"], fmt="o", ms=2.2, color="#222222",
                ecolor="#aaaaaa", elinewidth=0.35, capsize=0, zorder=3)
    xs = np.array([-lim, lim])
    ax.plot(xs, xs, color="#222222", lw=0.7, zorder=2, label="identity")
    ax.plot(xs, fit["intercept"] + fit["slope"] * xs, color="#2b4fd8",
            lw=0.9, ls=(0, (3.5, 2)), zorder=2, label="Deming fit")
    ax.text(0.04, 0.96, f"slope {fit['slope']:.2f}\n"
            f"[{fit['ci_lo']:.2f}, {fit['ci_hi']:.2f}]",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.8,
            linespacing=1.1)
    if legend:
        ax.legend(loc="lower right", fontsize=5.3, frameon=False,
                  handlelength=1.8, borderpad=0.2, labelspacing=0.2)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([-lim, 0, lim], [f"{-lim:g}", "0", f"{lim:g}"])
    ax.set_yticks([-lim, 0, lim], [f"{-lim:g}", "0", f"{lim:g}"])
    ax.tick_params(labelsize=5.3, length=1.5, pad=1, width=0.4,
                   color="#999999")
    ax.set_xlabel("rg NonCog EA", fontsize=6, labelpad=1)
    ax.set_ylabel("rg IQ", fontsize=6, labelpad=0)
    for s in ax.spines.values():
        s.set_linewidth(0.4)
        s.set_color("#999999")


def draw_spider(ax, df, max_abs, title):
    """rg IQ (violet, circles) and rg NonCog EA (green, squares) per network;
    radius 0.5 = rg 0, 0 / 1 = -max_abs / +max_abs; filled = q < 0.05."""
    n = len(NETWORKS)
    angles = np.pi / 2 - np.linspace(0, 2 * np.pi, n, endpoint=False)
    circle = np.linspace(0, 2 * np.pi, 300)
    df = df.reindex([k for k, _ in NETWORKS])

    for f in (0.25, 0.75, 1.0):
        ax.plot(f * np.cos(circle), f * np.sin(circle), color="#e2e2e2",
                lw=0.5, zorder=0)
    ax.plot(0.5 * np.cos(circle), 0.5 * np.sin(circle), color="#9a9a9a",
            lw=0.7, ls=(0, (3, 2)), zorder=1)
    for a in angles:
        ax.plot([0, np.cos(a)], [0, np.sin(a)], color="#e2e2e2", lw=0.5,
                zorder=0)
    a_lab = np.pi / 2 - np.pi / n   # ring values between the first two spokes
    for f, rv in zip((0.25, 0.5, 0.75, 1.0),
                     (-max_abs / 2, 0, max_abs / 2, max_abs)):
        ax.text(f * np.cos(a_lab), f * np.sin(a_lab),
                f"{rv:+.2f}" if rv else "0", fontsize=5, color="#8a8a8a",
                ha="center", va="center", zorder=1)

    for trait, color, ls, marker in (
            ("IQ", "#6250d6", "-", "o"),
            ("non-cog_EA", "#1baf7a", (0, (4, 2)), "s")):
        r = np.clip(df[f"rg_{trait}"] / max_abs * 0.5 + 0.5, 0, 1).to_numpy()
        xs, ys = r * np.cos(angles), r * np.sin(angles)
        ax.fill(xs, ys, color=color, alpha=0.08, lw=0, zorder=2)
        ax.plot(np.r_[xs, xs[0]], np.r_[ys, ys[0]], color=color, lw=1.4,
                ls=ls, zorder=3, solid_joinstyle="round")
        sig = (df[f"p_{trait}_FDR"] < .05).to_numpy()
        ax.scatter(xs, ys, s=16, marker=marker, zorder=4, linewidths=0.9,
                   facecolors=np.where(sig, color, "white"), edgecolors=color)

    for (key, label), a in zip(NETWORKS, angles):
        sig = df.loc[key, "p_delta_FDR"] < .05
        lx, ly = 1.1 * np.cos(a), 1.1 * np.sin(a)
        ax.text(lx, ly, label + (" *" if sig else ""), fontsize=6,
                ha="center" if abs(lx) < 0.15 else ("left" if lx > 0
                                                    else "right"),
                va="center" if abs(ly) < 0.3 else ("bottom" if ly > 0
                                                  else "top"),
                fontweight="bold" if sig else "normal")
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=7.5, pad=2)


def paint_jhu(atlas, values):
    """Image in which every voxel of a tract's JHU label(s) has its value."""
    lab = np.asarray(atlas.dataobj).astype(int)
    out = np.zeros(lab.shape)
    for tract, v in values.items():
        if np.isfinite(v):
            out[np.isin(lab, JHU[tract])] = v
    return nib.Nifti1Image(out, atlas.affine)


def draw_fa(fig, gs_cell, fa, rg_lim, d_lim):
    """Columns rg IQ | rg NonCog EA | delta, rows axial slices; n.s. tracts
    grey. Average FA, which has no tract, is a swatch under each column."""
    atlas = nib.load("atlas_jhu/JHU_space-MNI152NLin6_res-1x1x1.nii.gz")
    template = datasets.load_mni152_template(resolution=1)
    # fix every slice to the brain's extent (nilearn crops to coloured voxels)
    ijk = np.argwhere(np.asarray(template.dataobj) > 0)
    (x0, y0, _), (x1, y1, _) = np.sort(nib.affines.apply_affine(
        template.affine, [ijk.min(axis=0), ijk.max(axis=0)]), axis=0)

    sub = gs_cell.subgridspec(len(FA_CUTS_Z) + 3, 3,
                              height_ratios=[1] * len(FA_CUTS_Z)
                              + [0.16, 0.25, 0.09], hspace=0.04, wspace=0.03)
    cols = [("rg IQ", "rg_IQ", "p_IQ_FDR", "RdBu_r", rg_lim),
            ("rg NonCog EA", "rg_non-cog_EA", "p_non-cog_EA_FDR", "RdBu_r",
             rg_lim),
            ("Δrg", "delta", "p_delta_FDR", DELTA_CMAP, d_lim)]
    tracts = fa.index.isin(list(JHU))
    for c, (title, col, qcol, cmap, lim) in enumerate(cols):
        sig = fa[qcol] < .05
        # Average FA swatch: colour on the map's scale, grey when n.s.
        ax = fig.add_subplot(sub[len(FA_CUTS_Z), c])
        ax.set_axis_off()
        v = fa.loc["Average", col]
        ax.add_patch(plt.Rectangle(
            (0.08, 0.15), 0.12, 0.7, edgecolor="#9a9a9a", lw=0.4,
            facecolor=plt.get_cmap(cmap)(Normalize(-lim, lim)(v))
            if sig["Average"] else GREY))
        txt = "0.00" if abs(v) < 0.005 else f"{v:+.2f}"   # no "-0.00"
        ax.text(0.25, 0.5, f"Average FA  {txt}", fontsize=6, va="center",
                color="#222222" if sig["Average"] else "#666666")

        img = paint_jhu(atlas, fa.loc[tracts & sig, col])
        ns_img = paint_jhu(atlas, pd.Series(1.0, fa.index[tracts & ~sig]))
        for r, z in enumerate(FA_CUTS_Z):
            ax = fig.add_subplot(sub[r, c])
            display = plotting.plot_stat_map(
                img, bg_img=template, axes=ax, display_mode="z",
                cut_coords=[z], cmap=cmap, vmax=lim, symmetric_cbar=True,
                colorbar=False, black_bg=False, draw_cross=False,
                annotate=False, dim=-0.3)
            display.add_overlay(ns_img, cmap=ListedColormap([GREY]),
                                threshold=0.5)
            for cut_ax in display.axes.values():
                cut_ax.ax.set_xlim(x0, x1)
                cut_ax.ax.set_ylim(y0, y1)
            if r == 0:
                ax.set_title(title, fontsize=7, pad=3)

    # delta colour bar under the delta column
    ax = fig.add_subplot(sub[-1, 2])
    pos = ax.get_position()
    ax.set_position([pos.x0 + pos.width * 0.1, pos.y0, pos.width * 0.8,
                     pos.height])
    colorbar(fig, ax, DELTA_CMAP, d_lim, "Δrg = rg IQ − rg NonCog EA",
             ns_left=True)


# ─────────────────────────────────────────────
# 3. MAIN
# ─────────────────────────────────────────────
def main():
    # paths below are relative to the project folder (the parent of code/)
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    t = build_table()
    t.to_csv("supp_table_rg.tsv", sep="\t", index=False, float_format="%.4g")
    print(f"Saved: supp_table_rg.tsv ({len(t)} phenotypes)\n")

    def get(name):
        return t[t["phenotype_set"] == name].set_index("region")
    sa, ct = get(SA_SET), get(CT_SET)
    cn = get("Connectivity (structural and functional)")
    fa = get("White-matter FA")

    rg_lim = nice_limit(pd.concat([sa, ct])[["rg_IQ", "rg_non-cog_EA"]])
    d_lim = nice_limit(fa["delta"])
    sc_lim = nice_limit(pd.concat(
        [(df[f"rg_{s}"].abs() + df[f"se_{s}"]) for df in (sa, ct)
         for s in ("IQ", "non-cog_EA")]), 0.1)

    fig = plt.figure(figsize=(7.2, 9.0))   # fits an A4 page
    gs = fig.add_gridspec(3, 1, height_ratios=[1.05, 1.05, 2.45], hspace=0.22,
                          left=0.045, right=0.98, top=0.95, bottom=0.06)

    # a: one row per measure: rg IQ map | rg NonCog EA map | scatter
    os.makedirs("brain_renders", exist_ok=True)
    fits, scatter_axes = [], []
    for k, (df, name, label) in enumerate(
            [(sa, "sa", "Cortical\nsurface area"),
             (ct, "ct", "Cortical\nthickness")]):
        last = k == 1
        sub = gs[k].subgridspec(2 if last else 1, 3, hspace=0.25, wspace=0.06,
                                height_ratios=[1, 0.07 / 1.05] if last
                                else None)
        axes = []
        for c, trait in enumerate(("IQ", "non-cog_EA")):
            vals = df[f"rg_{trait}"].where(df[f"p_{trait}_FDR"] < .05)
            ax = fig.add_subplot(sub[0, c])
            ax.imshow(np.asarray(cortex_image(vals, rg_lim, f"{name}_{c}")),
                      interpolation="lanczos")
            ax.set_axis_off()
            axes.append(ax)
        fit = deming_fit(df)
        fits.append(dict(measure=label.replace("\n", " "), **fit))
        print(f"{name}: Deming slope {fit['slope']:.2f} "
              f"[{fit['ci_lo']:.2f}, {fit['ci_hi']:.2f}]")
        ax = fig.add_subplot(sub[0, 2])
        draw_scatter(ax, df, fit, sc_lim, legend=(k == 0))
        axes.append(ax)
        scatter_axes.append(ax)
        if k == 0:
            for ax, txt in zip(axes, ["rg with IQ", "rg with Non-cognitive EA",
                                      "rg with IQ vs NonCog EA"]):
                ax.set_title(txt, fontsize=7.5, pad=14)
        bb = axes[0].get_position()
        fig.text(0.024, (bb.y0 + bb.y1) / 2, label, rotation=90,
                 fontsize=7.5, ha="center", va="center")
        if last:   # rg colour bar shared by a and c
            ax = fig.add_subplot(sub[1, 0:2])
            pos = ax.get_position()
            ax.set_position([pos.x0 + pos.width * 0.3, pos.y0,
                             pos.width * 0.4, pos.height])
            colorbar(fig, ax, "RdBu_r", rg_lim, "rg  (a, c)")
    # both scatter plots square and the same size
    fw, fh = fig.get_size_inches()
    boxes = [ax.get_position() for ax in scatter_axes]
    side = 0.9 * min(min(b.width * fw, b.height * fh) for b in boxes)
    for ax, b in zip(scatter_axes, boxes):
        ax.set_position([b.x0 + (b.width - side / fw) / 2,
                         b.y0 + (b.height - side / fh) / 2,
                         side / fw, side / fh])
    fig.text(0.012, 0.975, "a", fontsize=9, fontweight="bold", va="bottom")

    # b: spider charts, structural above functional; c: FA slices
    bottom = gs[2].subgridspec(2, 2, height_ratios=[0.05, 1],
                               width_ratios=[0.85, 1.15], wspace=0.12,
                               hspace=0.0)
    spiders = bottom[1, 0].subgridspec(2, 1, hspace=0.12)
    max_abs = nice_limit(cn[["rg_IQ", "rg_non-cog_EA"]], 0.1)
    for r, (conn, title) in enumerate((("SC", "Structural"),
                                       ("FC", "Functional"))):
        df = cn[cn.index.str.startswith(conn + "_")]
        draw_spider(fig.add_subplot(spiders[r]),
                    df.rename(index=lambda s: s[3:]), max_abs, title)
    draw_fa(fig, bottom[1, 1], fa, rg_lim, d_lim)

    y_head = bottom[0, 0].get_position(fig).y1
    for x, letter, title in (
            (0.012, "b", "Connectivity networks"),
            (bottom[0, 1].get_position(fig).x0 - 0.02, "c",
             "White-matter FA  ·  colour scales as in a")):
        fig.text(x, y_head, letter, fontsize=9, fontweight="bold",
                 va="bottom")
        fig.text(x + 0.023, y_head, title, fontsize=7.5, va="bottom")

    handles = [
        Line2D([], [], color="#6250d6", lw=1.4, marker="o", ms=4, label="IQ"),
        Line2D([], [], color="#1baf7a", lw=1.4, ls=(0, (4, 2)), marker="s",
               ms=4, label="Non-cognitive EA"),
        Line2D([], [], ls="none", marker="o", ms=4, color="#666666",
               label="rg q < 0.05"),
        Line2D([], [], ls="none", marker="o", ms=4, color="#666666",
               markerfacecolor="white", label="rg n.s.")]
    if (cn["p_delta_FDR"] < .05).any():
        handles.append(Line2D([], [], ls="none", marker="$*$", ms=6,
                              color="#222222", label="Δrg q < 0.05"))
    pos_b = bottom[1, 0].get_position(fig)
    fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=6,
               frameon=False, handlelength=2.2, columnspacing=1.2,
               bbox_to_anchor=((pos_b.x0 + pos_b.x1) / 2, pos_b.y0 + 0.004))

    fig.savefig(f"{OUT}.pdf", dpi=600)
    fig.savefig(f"{OUT}.png", dpi=600)
    pd.DataFrame(fits).to_csv(f"{OUT}_fits.tsv", sep="\t", index=False)
    print(f"Saved: {OUT}.pdf, {OUT}.png, {OUT}_fits.tsv")


if __name__ == "__main__":
    main()
