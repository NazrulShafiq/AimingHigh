#!/usr/bin/env python3
"""Generate the MSCA figures for the introduction, empirical section, intro draft and slides.

    python3 msca_figures.py                    # every figure
    python3 msca_figures.py msca_gf_share      # just that one

Writes to output/:
  msca_gf_share.tex     the share of eligible applicants to the MSCA fellowships who applied to
                        the Global (GF) rather than the European (EF) Fellowship, for the SOC,
                        ENV and CHE panels, 2016-2025.
  msca_noise_share.tex  the share of eligible applicants choosing the GF, pooled over 2016-2020,
                        against reviewer disagreement (1 - Gwet's AC, 0-5 grade, IF 2014-2018
                        reviewer scores), for all eight panels, with the least-squares fit
                        across them.
  msca_award_shares.tex for SOC, ENV and CHE, side by side, 2016-2025: the field's share of
                        the GF awards, of the eligible GF and EF applicants, and of the EF
                        awards, each over all eight panels (awards: the initial main list).
                        Only the picture: the document that inputs it supplies the figure
                        environment, the caption and the label.
  msca_noise_awards.tex the panel's share of the GF awards relative to its share of the eligible
                        GF and EF applicants, pooled over 2016-2020, against reviewer
                        disagreement as in msca_noise_share.tex, for all eight panels, with the
                        least-squares fit and the line of proportional shares. Only the picture.
  msca_noise_pair.tex   msca_noise_awards.tex for the GF (a) and for the EF (b) as two panels of one
                        picture: the full-page figure of the paper's empirical section.
  msca_upper_tail.tex   cumulative shares of GF awards, eligible applicants and EF awards in
                        fields at or above each reviewer disagreement cutoff, pooled 2016-2020.
  msca_award_shares_slide.tex  msca_award_shares.tex for SOC and CHE, sized for a 16:9 slide, legend
                        in terms of the top and regular programs: the Empirical Fact #2 slide.
  msca_award_snapshot_slide.tex, msca_award_snapshot_soc_slide.tex  the same shares for 2025 only,
                        as grouped bars, with and without the CHE bars: the Empirical Fact #1 slides.
  msca_field_distributions_slide.tex  the three 2025 shares for all eight panels, ordered by
                        reviewer disagreement, for the slide introducing the distributions.
  msca_gf_share_slide.tex  msca_gf_share.tex as only the picture, sized for a slide, with the
                        field names at the line ends: the Empirical Fact #2 slide.
  msca_noise_share_slide.tex, msca_noise_awards_slide.tex  the two noise figures as only the
                        picture, sized for a slide: the Suggestive Evidence #1 and #2 slides.
  msca_noise_awards_ef_slide.tex  msca_noise_awards_slide.tex for the EF awards (EF award share
                        relative to applicant share): the Evidence #3 slide.
  msca_upper_tail_{top,regular,sorting}_slide.tex  two of the three curves of msca_upper_tail.tex at
                        a time, on the same axes, sized for a slide: GF awards and applicants (slide
                        16), applicants and EF awards (slide 17), GF and EF awards (slide 18).
  msca_cdf_all_slide.tex  the three distributions as CDFs (shares in fields at or below each
                        disagreement), pooled over 2016-2025, for the 15-minute presentation.
  msca_cdf_{2016,...,2025}_slide.tex  the same three CDFs for each call, in its appendix.
  msca_noise_ranking_slide.tex  table: the eight panels ranked by reviewer disagreement, with its
                        standard error and the number of proposals scored, for the appendix.
  msca_descriptives_slide.tex  table: eligible GF and EF applications, awards, each program's success
                        rate and the GF share of applications, by panel and in all, pooled 2016-2025.

Inputs: the clean tables in 1_data/output (see msca_common.py).
"""

import sys

import numpy as np
from scipy import stats

from msca_common import (OUTDIR, PANELS, YEARS, agreement, awards, counts, grades,
                         place_labels_clear, reviewer_scores)

# panel code, legend name, colour (categorical slots 1-3), marker
SERIES = [
    ("SOC", "Social sciences \\& humanities", "2A78D6", "*"),
    ("ENV", "Environment \\& geosciences", "EB6834", "square*"),
    ("CHE", "Chemistry", "1BAF7A", "triangle*"),
]
SLIDE_SERIES = [s for s in SERIES if s[0] != "ENV"]   # the fields of the two award-share slides
NOISE_YEARS = list(range(2016, 2021))   # GF/EF window of Figure 2: before the 2021 reform
CI_LEVEL = 90                           # confidence level (%) of the bars of the two noise figures
Z_CI = stats.norm.ppf(0.5 + CI_LEVEL / 200)
# award-share figure: colour follows the program, in categorical slots 7 (violet) and 8 (red), so
# as not to reuse the field colours of SERIES; the pair passes the dataviz palette validator (all
# pairs, light mode). The applicant share, the benchmark between them, is neutral grey, dashed.
PROGRAM_COLOR = {"GF": "6250D6", "EF": "EC4647"}
AWARD_PANEL = (4.2, 4.4, 1.2)           # cm: plot-area width and height, gap between plot areas
SLIDE_PANEL = (5.4, 4.4, 1.4)           # the same, for the two panels on a 16:9 beamer slide
SLIDE_SCATTER = (12.0, 5.2)             # cm: plot area of the two noise figures on a 16:9 slide
SLIDE_TAIL = (12.0, 5.6)                # the same, for the survival functions (taller: close curves)
PAIR_PANEL = (12.9, 6.9)                # the same, for each panel of the paper's full-page pair


def figure_gf_share(c, series=SERIES, slide=False, name="msca_gf_share"):
    """Figure 1 of the paper, with its figure environment and caption; with slide=True, only the
    picture, sized for a 16:9 beamer slide, with the field names rather than codes at the line ends."""
    share = {(y, p): 100 * c[(y, p)][1] / sum(c[(y, p)]) for y in YEARS for p, *_ in series}
    ymax = 5 * (int(max(share.values()) // 5) + 1)
    lines = [
        "% Share of eligible MSCA applicants who applied to the Global rather than the European",
        "% Fellowship, by panel, 2016-2025. GENERATED BY msca_figures.py - edit that file, not this one.",
        "% Eligible proposals (EF/GF): " + "; ".join(
            f"{p} " + " ".join(f"{y}:{c[(y, p)][0]}/{c[(y, p)][1]}" for y in YEARS) for p, *_ in series),
    ]
    if slide:
        lines.append("% Only the picture: no figure environment and no caption.")
    lines += [f"\\definecolor{{msca{p}}}{{HTML}}{{{col}}}" for p, _, col, _ in series]
    if not slide:
        lines += ["\\begin{figure}[htbp]", "\\centering"]
    lines += [
        "\\begin{tikzpicture}",
        "\\begin{axis}[",
        "  width=11.5cm, height=6.5cm," if slide else "  width=13cm, height=7cm,",
        f"  xmin=2015.6, xmax=2025.4, ymin=0, ymax={ymax},",
        "  xtick={" + ",".join(map(str, YEARS)) + "}, xticklabel style={/pgf/number format/1000 sep={}},",
        "  ytick distance=5, yticklabel={\\pgfmathprintnumber{\\tick}\\%},",
        "  axis x line=bottom, axis y line=left, axis line style={gray!70},",
        "  ymajorgrids, grid style={gray!20},",
        "  tick label style={font=\\footnotesize}, label style={font=\\footnotesize},",
        "  ylabel={Applicants choosing the Global Fellowship},",
        "  clip=false,",
        "]",
    ]
    for p, _, _, mark in series:
        pts = " ".join(f"({y},{share[(y, p)]:.2f})" for y in YEARS)
        lines.append(f"\\addplot[color=msca{p}, line width=1.2pt, mark={mark}, mark size=2pt] coordinates {{{pts}}};")
    for p, field, *_ in series:   # direct labels at the right end, in text ink (no legend)
        label = field.replace(" \\& ", "\\\\\\& ") if slide else p      # slide: names, broken at the &
        opts = "font=\\footnotesize, anchor=west" + (", align=left" if slide else "")
        lines.append(f"\\node[{opts}] at (axis cs:2025.15,{share[(2025, p)]:.2f}) {{{label}}};")
    lines += ["\\end{axis}", "\\end{tikzpicture}"]
    if not slide:
        lines += [
        "\\caption{\\footnotesize Share of eligible applicants to the Marie Sk\\l{}odowska-Curie Actions postdoctoral",
        "fellowships who applied to the Global rather than the European Fellowship, by panel, 2016--2025.",
        "SOC: social sciences and humanities; ENV: environment and geosciences; CHE: chemistry. Both EF and GF were introduced in 2014. However, 2016 "
        "is the earliest year where there is public data on application counts for each scientific field. In 2014 and 2015, "
        "field-specific application counts across all fields are not publicly available.}",
        "\\label{fig:msca_gf_share}",
        "\\end{figure}",
    ]
    (OUTDIR / f"{name}.tex").write_text("\n".join(lines + [""]))
    print(f"  wrote output/{name}.tex")
    for p, *_ in series:
        print(f"  {p}: " + "  ".join(f"{y} {share[(y, p)]:.1f}%" for y in YEARS))


def figure_noise_share(c, slide=False, name="msca_noise_share"):
    """Figure 3 of the draft, with its figure environment and caption; with slide=True, only the
    picture, with a plot area of SLIDE_SCATTER."""
    R = reviewer_scores()
    ac = {p: agreement(grades(R[p][0])) for p in PANELS}
    d = {p: 1 - ac[p]["gwet"] for p in PANELS}                    # disagreement
    dse = {p: ac[p]["gwet_se"] for p in PANELS}
    G = {p: sum(c[(y, p)][1] for y in NOISE_YEARS) for p in PANELS}
    N = {p: sum(sum(c[(y, p)]) for y in NOISE_YEARS) for p in PANELS}
    s = {p: 100 * G[p] / N[p] for p in PANELS}                     # pooled = applicant-weighted average share
    sse = {p: 100 * np.sqrt(G[p] / N[p] * (1 - G[p] / N[p]) / N[p]) for p in PANELS}

    fits = {}                    # "all" is drawn; the other two are reported in the log
    for key, fs in (("all", PANELS), ("nophy", [p for p in PANELS if p != "PHY"]),
                    ("nosoc", [p for p in PANELS if p != "SOC"])):
        f = stats.linregress([d[p] for p in fs], [s[p] for p in fs])
        fits[key] = (f.intercept, f.slope, f.rvalue ** 2, f.pvalue)

    lo = min(d[p] - Z_CI * dse[p] for p in PANELS); hi = max(d[p] + Z_CI * dse[p] for p in PANELS)
    xlo, xhi = lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo)
    ylo, yhi = 0, 5 * int(np.ceil((max(s.values()) + 2) / 5))       # headroom above the top point
    w_cm, h_cm = SLIDE_SCATTER if slide else (12.9, 6.9)             # plot-area size (draft: measured)
    norm = {p: ((d[p] - xlo) / (xhi - xlo), (s[p] - ylo) / (yhi - ylo)) for p in PANELS}
    a, b, r2, _ = fits["all"]
    seg = [((x - xlo) / (xhi - xlo), (a + b * x - ylo) / (yhi - ylo)) for x in (xlo, xhi)]
    lab = place_labels_clear(norm, {p: Z_CI * dse[p] / (xhi - xlo) for p in PANELS},
                             {p: Z_CI * sse[p] / (yhi - ylo) for p in PANELS}, seg, None, w_cm, h_cm,
                             {p: p for p in PANELS})
    lab = {p: (xlo + u * (xhi - xlo), ylo + v * (yhi - ylo)) for p, (u, v) in lab.items()}   # data units

    lines = [
        "% Share of eligible applicants choosing the GF (pooled 2016-2020) against reviewer disagreement",
        "% (1 - Gwet's AC, 0-5 grade, power-1/4 weights, IF 2014-2018 reviewer scores), by MSCA panel; all eight panels.",
        "% GENERATED BY msca_figures.py - edit that file, not this one.",
        "% " + "; ".join(f"{p}: 1-AC {d[p]:.3f} (SE {dse[p]:.4f}), GF {G[p]} of {N[p]} = {s[p]:.2f}%" for p in PANELS),
        "% fits (share on disagreement): " + "; ".join(
            f"{k}: slope {fb:.1f} pp per unit, R2 {fr2:.2f}, p {pv:.3f}" for k, (_, fb, fr2, pv) in fits.items()),
        "\\definecolor{msca1}{HTML}{2A78D6}",
    ]
    if slide:
        lines.append("% Only the picture: no figure environment and no caption.")
    else:
        lines += ["\\begin{figure}[htbp]", "\\centering"]
    lines += [
        "\\begin{tikzpicture}",
        "\\begin{axis}[",
        f"  scale only axis, width={w_cm}cm, height={h_cm}cm," if slide else
        "  width=14.5cm, height=8.5cm,",                      # a little wider: room for the middle cluster
        f"  xmin={xlo:.4f}, xmax={xhi:.4f}, ymin={ylo}, ymax={yhi},",
        "  xtick distance=0.02, minor x tick num=1,",          # minor ticks every 0.01 to read the middle cluster
        "  xticklabel style={/pgf/number format/.cd, fixed, fixed zerofill, precision=2},",
        "  ytick distance=5, yticklabel={\\pgfmathprintnumber{\\tick}\\%},",
        "  axis x line=bottom, axis y line=left, axis line style={gray!70},",
        "  ymajorgrids, grid style={gray!20},",
        "  tick label style={font=\\footnotesize}, label style={font=\\footnotesize},",
        "  xlabel={Reviewer disagreement: $1-{}$Gwet's AC},",
        "  ylabel={Share of total applicants who choose GF},",
        "  clip=false,",
        "]",
        f"\\addplot[gray!70!black, line width=1pt, dashed, domain={xlo:.4f}:{xhi:.4f}, samples=2] "
        f"{{{a:.5f}+{b:.5f}*x}};",
    ]
    rows = " \\\\ ".join(f"{d[p]:.5f} {s[p]:.4f} {Z_CI * dse[p]:.5f} {Z_CI * sse[p]:.4f}" for p in PANELS)
    # white rings round the marks and lighter, thinner bars keep the middle cluster apart
    lines += [
        "\\addplot[only marks, mark=*, mark size=2.6pt, color=msca1, forget plot,",
        "  mark options={fill=msca1, draw=white, line width=0.6pt},",
        "  error bars/.cd, x dir=both, x explicit, y dir=both, y explicit,",
        "  error bar style={color=msca1!60, line width=0.6pt}]",
        "  table[row sep=\\\\, x=d, y=s, x error=dx, y error=ds]",
        f"  {{d s dx ds \\\\ {rows} \\\\}};",
    ]
    # labels centred where place_labels_clear found room clear of the intervals, marks and fit
    lines += [f"\\node[font=\\footnotesize, anchor=center] at (axis cs:{lab[p][0]:.5f},{lab[p][1]:.4f}) {{{p}}};"
              for p in PANELS]
    lines += ["\\end{axis}", "\\end{tikzpicture}"]
    if not slide:
        lines += [
        "\\caption{\\footnotesize Share of eligible applicants who applied to the Global rather than the European",
        "Fellowship, pooled over 2016--2020, against reviewer disagreement, by MSCA panel. Disagreement is one minus",
        "Gwet's AC, computed from the three reviewer scores of each submission in 2014--2018,",
        f"grouped into the six grades of the 0--5 scale used to evaluate application proposals in the GF/EF program. Bars are {CI_LEVEL} percent",
        "confidence intervals.",
        "CHE: chemistry; ECO: economics; ENG: information science and engineering; ENV: environment and geosciences;",
        "LIF: life sciences; MAT: mathematics; PHY: physics; SOC: social sciences and humanities.}",
        "\\label{fig:msca_noise_share}",
        "\\end{figure}",
        ]
    (OUTDIR / f"{name}.tex").write_text("\n".join(lines + [""]))
    print(f"  wrote output/{name}.tex")
    print("  Gwet's AC (all panels): " + "  ".join(
        f"{p} {ac[p]['gwet']:.3f} ({ac[p]['gwet_se']:.3f})" for p in PANELS))
    print("  GF share 2016-20: " + "  ".join(f"{p} {s[p]:.1f}%" for p in PANELS))
    sd = np.std([d[p] for p in PANELS], ddof=1)
    for k, (_, fb, fr2, pv) in fits.items():
        print(f"  fit {k}: slope {fb:.1f}, R2 {fr2:.2f}, p {pv:.3f}, {fb * sd:.1f} pp per SD of disagreement")


def disagreement():
    """({panel: 1 - Gwet's AC}, {panel: its standard error}): reviewer disagreement on the 0-5
    grade of the IF 2014-2018 reviewer scores, as in figure_noise_share."""
    R = reviewer_scores()
    ac = {p: agreement(grades(R[p][0])) for p in PANELS}
    return {p: 1 - ac[p]["gwet"] for p in PANELS}, {p: ac[p]["gwet_se"] for p in PANELS}


def figure_noise_awards(c, slide=False, name="msca_noise_awards", program="GF", size=SLIDE_SCATTER,
                        pinned=None):
    """The draft's noise-awards figure, only the picture; slide=True: a plot area of size (cm).
    pinned: see place_labels_clear. Returns the lines; name=None writes no file.
    program="EF": the same for the European Fellowship (EF award share / applicant share)."""
    d, dse = disagreement()
    A, ys = awards(), NOISE_YEARS
    BT, BR = (sum(A[(y, p)][k] for y in ys for p in PANELS) for k in (1, 0))
    N = sum(sum(c[(y, p)]) for y in ys for p in PANELS)
    a = {p: sum(sum(c[(y, p)]) for y in ys) / N for p in PANELS}          # share of applicants
    g = {p: sum(A[(y, p)][1] for y in ys) / BT for p in PANELS}           # share of GF awards
    e = {p: sum(A[(y, p)][0] for y in ys) / BR for p in PANELS}           # share of EF awards
    r = {p: g[p] / a[p] for p in PANELS}
    rse = {p: np.sqrt(g[p] * (1 - g[p]) / BT) / a[p] for p in PANELS}     # binomial, applicants fixed
    re_ = {p: e[p] / a[p] for p in PANELS}
    rese = {p: np.sqrt(e[p] * (1 - e[p]) / BR) / a[p] for p in PANELS}   # binomial, applicants fixed
    yv, yse, fit_key = (r, rse, "gf") if program == "GF" else (re_, rese, "ef")  # what is drawn
    step, prec = (0.2, 1) if program == "GF" else (0.05, 2)                     # y tick step, decimals

    fits = {}                    # "gf" is drawn; the others are reported in the comments and log
    for key, fs, v in (("gf", PANELS, r), ("gf_nosoc", [p for p in PANELS if p != "SOC"], r),
                       ("ef", PANELS, re_)):
        f = stats.linregress([d[p] for p in fs], [v[p] for p in fs])
        fits[key] = (f.intercept, f.slope, f.rvalue ** 2, f.pvalue)

    lo = min(d[p] - Z_CI * dse[p] for p in PANELS); hi = max(d[p] + Z_CI * dse[p] for p in PANELS)
    xlo, xhi = lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo)
    ylo = step * np.floor((min(yv[p] - Z_CI * yse[p] for p in PANELS) - step / 4) / step)
    yhi = step * np.ceil((max(yv[p] + Z_CI * yse[p] for p in PANELS) + step / 4) / step)
    w_cm, h_cm = size if slide else (12.9, 6.9)                      # plot-area size (scale only axis)
    U = lambda x: (x - xlo) / (xhi - xlo); V = lambda y: (y - ylo) / (yhi - ylo)
    ia, ib, _, _ = fits[fit_key]
    seg = [(U(x), V(ia + ib * x)) for x in (xlo, xhi)]
    ref = [(0, V(1)), (1, V(1))]                                     # proportional: ratio 1
    ref_text = "proportional share"
    ref_box = (1 - 0.2 * len(ref_text) / w_cm, V(1), 1, V(1) + 0.4 / h_cm)   # its label, right end
    lab = place_labels_clear({p: (U(d[p]), V(yv[p])) for p in PANELS},
                             {p: Z_CI * dse[p] / (xhi - xlo) for p in PANELS},
                             {p: Z_CI * yse[p] / (yhi - ylo) for p in PANELS}, seg, ref_box, w_cm, h_cm,
                             {p: p for p in PANELS}, extra_lines=[ref], pinned=pinned)
    lab = {p: (xlo + u * (xhi - xlo), ylo + v * (yhi - ylo)) for p, (u, v) in lab.items()}

    yrs = f"{ys[0]}-{ys[-1]}"
    lines = [
        f"% Share of {program} main-list awards relative to share of eligible GF and EF applicants, pooled {yrs},",
        "% against reviewer disagreement (1 - Gwet's AC, 0-5 grade, power-1/4 weights, IF 2014-2018 reviewer",
        f"% scores), by MSCA panel; all eight panels. Bars: {CI_LEVEL}% intervals (y: binomial on the {program} awards).",
        "% GENERATED BY msca_figures.py - edit that file, not this one. Only the picture: the document that",
        "% inputs it supplies the figure environment, the caption and the label.",
        "% " + "; ".join(f"{p}: 1-AC {d[p]:.3f}, GF awards {100 * g[p]:.2f}% / applicants {100 * a[p]:.2f}% = "
                         f"{r[p]:.2f} (SE {rse[p]:.3f}), EF awards ratio {re_[p]:.3f}" for p in PANELS),
        "% fits (ratio on disagreement): " + "; ".join(
            f"{k}: slope {fb:.2f} per unit, R2 {fr2:.2f}, p {pv:.3f}" for k, (_, fb, fr2, pv) in fits.items()),
        f"\\definecolor{{msca{program}}}{{HTML}}{{{PROGRAM_COLOR[program]}}}",
        "\\begin{tikzpicture}",
        "\\begin{axis}[",
        f"  scale only axis, width={w_cm}cm, height={h_cm}cm,",
        f"  xmin={xlo:.4f}, xmax={xhi:.4f}, ymin={ylo:.{prec}f}, ymax={yhi:.{prec}f},",
        "  xtick distance=0.02, minor x tick num=1,",
        "  xticklabel style={/pgf/number format/.cd, fixed, fixed zerofill, precision=2},",
        f"  ytick distance={step:g}, yticklabel style={{/pgf/number format/.cd, fixed, fixed zerofill, precision={prec}}},",
        "  axis x line=bottom, axis y line=left, axis line style={gray!70},",
        "  ymajorgrids, grid style={gray!20},",
        "  tick label style={font=\\footnotesize}, label style={font=\\footnotesize},",
        "  xlabel={Reviewer disagreement: $1-{}$Gwet's AC},",
        f"  ylabel={{{program} award share / applicant share}},",
        "  clip=false,",
        "]",
        f"\\addplot[gray!60, line width=0.6pt, domain={xlo:.4f}:{xhi:.4f}, samples=2] {{1}};",
        f"\\node[font=\\footnotesize, text=black!60, anchor=south east, inner sep=2pt] "
        f"at (axis cs:{xhi:.4f},1) {{{ref_text}}};",
        f"\\addplot[gray!70!black, line width=1pt, dashed, domain={xlo:.4f}:{xhi:.4f}, samples=2] "
        f"{{{ia:.5f}+{ib:.5f}*x}};",
    ]
    rows = " \\\\ ".join(f"{d[p]:.5f} {yv[p]:.4f} {Z_CI * dse[p]:.5f} {Z_CI * yse[p]:.4f}" for p in PANELS)
    mark = "*, mark size=2.6pt" if program == "GF" else "square*, mark size=2.3pt"   # as in the award shares
    lines += [
        f"\\addplot[only marks, mark={mark}, color=msca{program}, forget plot,",
        f"  mark options={{fill=msca{program}, draw=white, line width=0.6pt}},",
        "  error bars/.cd, x dir=both, x explicit, y dir=both, y explicit,",
        f"  error bar style={{color=msca{program}!60, line width=0.6pt}}]",
        "  table[row sep=\\\\, x=d, y=r, x error=dx, y error=dr]",
        f"  {{d r dx dr \\\\ {rows} \\\\}};",
    ]
    lines += [f"\\node[font=\\footnotesize, anchor=center] at (axis cs:{lab[p][0]:.5f},{lab[p][1]:.4f}) {{{p}}};"
              for p in PANELS]
    lines += ["\\end{axis}", "\\end{tikzpicture}", ""]
    if name is None:
        return lines
    (OUTDIR / f"{name}.tex").write_text("\n".join(lines))
    print(f"  wrote output/{name}.tex")
    print(f"  GF awards / applicants, {yrs}: " + "  ".join(f"{p} {r[p]:.2f}" for p in PANELS))
    print(f"  EF awards / applicants, {yrs}: " + "  ".join(f"{p} {re_[p]:.2f}" for p in PANELS))
    for k, (_, fb, fr2, pv) in fits.items():
        print(f"  fit {k}: slope {fb:.2f} per unit of disagreement, R2 {fr2:.2f}, p {pv:.3f}")


# placed by hand: LIF would otherwise land beyond MAT's long interval and seem to be MAT's label
PAIR_PINNED = {"EF": {"LIF": (0.0, 1.0)}}


def figure_noise_pair(c):
    """The noise-awards figure for the top program (a, GF) and the regular program (b, EF) as two
    panels of one picture, stacked over a common x axis: the full-page figure of the paper's
    empirical section. Each y axis has its own scale. Only the picture."""
    axes, comments = [], []
    for prog, title, place in (
            ("GF", "(a) Top program: Global Fellowship", "name=top,"),
            ("EF", "(b) Regular program: European Fellowship",
             "at={(top.south west)}, anchor=north west, yshift=-2.1cm,")):
        ls = figure_noise_awards(c, slide=True, name=None, program=prog, size=PAIR_PANEL,
                                 pinned=PAIR_PINNED.get(prog))
        ax = ls[ls.index("\\begin{axis}["):ls.index("\\end{axis}") + 1]
        if prog == "GF":                                           # one x label, under the lower panel
            ax = [l for l in ax if "xlabel=" not in l]
        ax[1:1] = [f"  {place}", f"  title={{{title}}}, title style={{font=\\footnotesize, yshift=2pt}},"]
        axes.append(ax)
        comments += [f"% Panel {title[:3]}:"] + [l for l in ls if l.startswith("%") and "GENERATED" not in l
                                                 and "inputs it" not in l]
    xlim = [next(l for l in ax if "xmin=" in l).split(", ymin")[0] for ax in axes]
    assert xlim[0] == xlim[1], xlim                                # one x axis for both panels
    lines = ["% GENERATED BY msca_figures.py - edit that file, not this one. Only the picture: the document that",
             "% inputs it supplies the figure environment, the caption and the labels.", *comments,
             *(f"\\definecolor{{msca{k}}}{{HTML}}{{{v}}}" for k, v in PROGRAM_COLOR.items()),
             "\\begin{tikzpicture}", *axes[0], *axes[1], "\\end{tikzpicture}", ""]
    (OUTDIR / "msca_noise_pair.tex").write_text("\n".join(lines))
    print("  wrote output/msca_noise_pair.tex")


def figure_upper_tail(c, name="msca_upper_tail", size=(12.9, 8.35), ytick=10, legend_step=7,
                      show=(0, 1, 2), labels=("GF awards", "Eligible applicants", "EF awards"),
                      xlabel="Reviewer disagreement cutoff $x$", cutoff="at or above the cutoff",
                      q="Q", years=NOISE_YEARS, cdf=False):
    """Empirical survival functions on the common support of panel disagreement scores, or with
    cdf the distribution functions (100 minus the survival function, on every step).

    size: plot area in cm; legend_step: distance between the legend rows, in points of the y axis;
    show: which of the three curves to draw (0 GF awards, 1 applicants, 2 EF awards);
    xlabel, cutoff: what the axis labels call the x axis and the part of it that counts;
    q: what the legend calls the curves, before the superscript of each distribution.
    The legend sits top right for the survival functions, which end low on the right, and top
    left for the distribution functions, which start low on the left."""
    d, _ = disagreement()
    b = awards()
    fields = sorted(PANELS, key=d.get)
    x = np.array([d[p] for p in fields])
    # Pool counts before normalizing. Each column has its own denominator.
    totals = np.array([[sum(b[y, p][1] for y in years),
                        sum(sum(c[y, p]) for y in years),
                        sum(b[y, p][0] for y in years)] for p in fields])
    # Include the field at the cutoff itself. The last row is the empty upper tail.
    tails = 100 * totals[::-1].cumsum(axis=0)[::-1] / totals.sum(axis=0)
    tails = np.vstack((tails, np.zeros(3)))
    # step j (between edges j and j + 1) holds the fields from j up, or with cdf those below j
    steps = 100 - tails if cdf else tails
    xmin, xmax = 0.425, 0.610
    edges = np.r_[xmin, x, xmax]
    series = [
        ("mscaGF", "line width=1.2pt", rf"${q}^T$ {labels[0]}"),
        ("mscaApplicants", "line width=0.85pt,dash pattern=on 2.3pt off 1.35pt", rf"${q}^A$ {labels[1]}"),
        ("mscaEF", "line width=0.9pt", rf"${q}^R$ {labels[2]}"),
    ]
    curves = [(i, *series[i]) for i in show]
    period = f"Pooled {years[0]}-{years[-1]}" if len(years) > 1 else f"Call {years[0]}"
    lines = [
        "% GENERATED BY msca_figures.py - edit that file, not this one. Only the picture.",
        f"% {period}. GF awards, eligible applicants, EF awards: "
        + ", ".join(map(str, totals.sum(axis=0))),
        *(f"% {p} at {v:.6f}: " + ", ".join(f"{z:.4f}%" for z in row)
          for p, v, row in zip(fields, x, steps[1:] if cdf else tails)),
        *(f"\\definecolor{{msca{k}}}{{HTML}}{{{v}}}" for k, v in PROGRAM_COLOR.items()),
        r"\definecolor{mscaApplicants}{HTML}{353B47}",
        r"\begin{tikzpicture}",
        r"\begin{axis}[",
        f"  scale only axis, width={size[0]}cm, height={size[1]}cm,",
        f"  xmin={xmin}, xmax={xmax}, ymin=0, ymax=102,",
        f"  xtick distance=0.02, ytick distance={ytick},",
        r"  xticklabel style={/pgf/number format/.cd, fixed, fixed zerofill, precision=2},",
        r"  yticklabel={\pgfmathprintnumber{\tick}\%},",
        r"  axis x line*=bottom, axis y line*=left, axis line style={gray!65},",
        r"  tick align=outside, tick style={gray!60}, ymajorgrids, grid style={gray!19},",
        r"  tick label style={font=\footnotesize}, label style={font=\footnotesize},",
        f"  xlabel={{{xlabel} ($1-{{}}$Gwet's AC)}},",
        f"  ylabel={{Share in fields {cutoff}}},",
        r"]",
    ]

    def line(x1, y1, x2, y2, style):
        lines.append(rf"\draw[{style}] (axis cs:{x1:.8f},{y1:.7f}) -- (axis cs:{x2:.8f},{y2:.7f});")

    # Draw the common jumps first, then the horizontal steps to keep close curves distinct.
    for j, v in enumerate(x):
        for i, color, _, _ in curves:
            line(v, steps[j, i], v, steps[j + 1, i], color + "!70,line width=.47pt")
    for j, (lo, hi) in enumerate(zip(edges, edges[1:])):
        if j in (0, len(x)):
            line(lo, steps[j, 0], hi, steps[j, 0], "mscaApplicants,line width=.85pt")
        else:
            for i, color, style, _ in curves:
                line(lo, steps[j, i], hi, steps[j, i], f"{color},{style}")

    lx = .428 if cdf else .535                       # left edge of the legend box
    fx = lambda v: f"{v:.3f}".lstrip("0")
    lines.append(rf"\fill[white] (axis cs:{fx(lx)},{90 - (len(curves) - 1) * legend_step}) rectangle (axis cs:{fx(lx + .072)},99);")
    for row, (_, color, style, label) in enumerate(curves):
        h = 94 - legend_step * row
        line(lx + .003, h, lx + .011, h, f"{color},{style}")
        lines.append(rf"\node[font=\footnotesize,anchor=west,inner sep=0pt] at (axis cs:{fx(lx + .014)},{h}) {{{label}}};")
    lines.extend([r"\end{axis}", r"\end{tikzpicture}", ""])
    (OUTDIR / f"{name}.tex").write_text("\n".join(lines))
    print(f"  wrote output/{name}.tex")


# Curves (0 Q^T, 1 Q^A, 2 Q^R) and calls for each slide, all on the same axes.
SLIDE_TAILS = {
    "msca_upper_tail_top_slide": ((0, 1), NOISE_YEARS),
    "msca_upper_tail_regular_slide": ((1, 2), NOISE_YEARS),
    "msca_upper_tail_sorting_slide": ((0, 2), NOISE_YEARS),
    # the 15-minute deck: distribution functions rather than survival functions
    "msca_cdf_all_slide": ((0, 1, 2), YEARS),
    **{f"msca_cdf_{y}_slide": ((0, 1, 2), (y,)) for y in YEARS},
}


def upper_tail_slide(name):
    show, years = SLIDE_TAILS[name]
    cdf = name.startswith("msca_cdf_")
    return lambda c: figure_upper_tail(
        c, name=name, size=SLIDE_TAIL, ytick=20, legend_step=8, show=show, years=years,
        labels=("Top (GF) awards", "Eligible applicants", "Regular (EF) awards"),
        xlabel=r"Reviewer disagreement $\sigma$",
        cutoff=r"at or below $\sigma$" if cdf else r"above $\sigma$", q="Q" if cdf else "1-Q", cdf=cdf)


def axis_top(vmax):
    """(ymax, step): the smallest tick step giving at most five steps from 0 to above vmax."""
    for step in (0.5, 1, 2, 5, 10, 20):
        top = step * np.ceil(vmax / step)
        if top / step <= 5:
            return top, step
    raise ValueError(f"no tick step for {vmax}")


def award_share_table(c, fields):
    """{(year, panel): (GF awards, eligible applicants to GF or EF, EF awards)} for the given
    panels, each as a percent of the total over all eight panels."""
    A = awards()
    share = {}
    for y in YEARS:
        gf, ef = (sum(A[(y, p)][k] for p in PANELS) for k in (1, 0))
        apps = sum(sum(c[(y, p)]) for p in PANELS)
        for p in fields:
            share[(y, p)] = (100 * A[(y, p)][1] / gf, 100 * sum(c[(y, p)]) / apps,
                             100 * A[(y, p)][0] / ef)
    return share


AWARD_LABELS = ("GF award share", "Applicant share", "EF award share")
SLIDE_AWARD_LABELS = ("Top (GF) award share", "Applicant share", "Regular (EF) award share")


def figure_award_shares(c, series=SERIES, panel=AWARD_PANEL, name="msca_award_shares",
                        labels=AWARD_LABELS):
    """One panel per field of series, side by side, each of the given (width, height, gap)."""
    share = award_share_table(c, [p for p, *_ in series])
    w, h, gap = panel
    lines = [
        "% For " + ", ".join(p for p, *_ in series) + ", 2016-2025: the field's share of the GF main-list awards, of the eligible",
        "% GF and EF applicants, and of the EF main-list awards, each over all eight MSCA panels.",
        "% GENERATED BY msca_figures.py - edit that file, not this one. Only the picture: the document",
        "% that inputs it supplies the figure environment, the caption and the label.",
        "% Shares in percent, GF awards / applicants / EF awards:",
    ]
    lines += [f"%   {p} " + " ".join(f"{y}:{'/'.join(f'{v:.1f}' for v in share[(y, p)])}" for y in YEARS)
              for p, *_ in series]
    lines += [f"\\definecolor{{msca{k}}}{{HTML}}{{{v}}}" for k, v in PROGRAM_COLOR.items()]
    lines += [
        "\\begin{tikzpicture}",
        "\\pgfplotsset{mscaawards/.style={",
        f"  scale only axis, width={w}cm, height={h}cm,",
        "  xmin=2015.5, xmax=2025.5, xtick={2016,2019,2022,2025}, minor xtick={2016,...,2025},",
        "  xticklabel style={/pgf/number format/1000 sep={}}, yticklabel={\\pgfmathprintnumber{\\tick}\\%},",
        "  axis x line=bottom, axis y line=left, axis line style={gray!70},",
        "  ymajorgrids, grid style={gray!20},",
        "  tick label style={font=\\footnotesize}, label style={font=\\footnotesize},",
        "  title style={font=\\footnotesize},",
        "}}",
    ]
    marks = {"GF": "*", "EF": "square*"}
    style = {k: (f"msca{k}, line width=1.2pt, mark={marks[k]}, mark size={'2pt' if k == 'GF' else '1.7pt'}, "
                 f"mark options={{fill=msca{k}, draw=white, line width=0.3pt, solid}}") for k in marks}
    style["apps"] = "gray!70!black, line width=0.9pt, dash pattern=on 3pt off 2pt"
    # the legend, centred over the figure: over the middle panel if there is one, else over the
    # gap between the two middle panels (x in the axis coordinates of the panel left of the gap)
    leg_i = len(series) // 2 if len(series) % 2 else len(series) // 2 - 1
    leg_x = "0.5" if len(series) % 2 else f"{1 + gap / (2 * w):.4f}"
    for i, (p, title, *_) in enumerate(series):
        top, step = axis_top(max(max(share[(y, p)]) for y in YEARS))
        opts = [f"mscaawards, name={p}, ymin=0, ymax={top:g}, ytick distance={step:g},",
                f"  title={{{title}}},"]
        if i == 0:
            opts.append("  ylabel={Share of all eight panels},")
        else:
            opts.append(f"  at={{({series[i - 1][0]}.south east)}}, anchor=south west, xshift={gap}cm,")
        if i == leg_i:
            opts.append(f"  legend columns=3, legend style={{draw=none, font=\\footnotesize, at={{({leg_x},1.2)}},"
                        " anchor=south, /tikz/every even column/.append style={column sep=0.5cm}},")
        lines.append("\\begin{axis}[" + "\n".join(opts) + "\n]")
        if i == leg_i:                                 # entries in the order of the inequality
            lines += [f"\\addlegendimage{{{style[k]}}} \\addlegendentry{{{lab}}}"
                      for k, lab in zip(("GF", "apps", "EF"), labels)]
        # the benchmark last, so the dashed line stays visible where it meets the EF line
        for key, k in (("GF", 0), ("EF", 2), ("apps", 1)):
            pts = " ".join(f"({y},{share[(y, p)][k]:.3f})" for y in YEARS)
            lines.append(f"\\addplot[{style[key]}, forget plot] coordinates {{{pts}}};")
        lines.append("\\end{axis}")
    lines += ["\\end{tikzpicture}", ""]
    (OUTDIR / f"{name}.tex").write_text("\n".join(lines))
    print(f"  wrote output/{name}.tex")
    for p, *_ in series:          # how often each ordering of the three shares holds
        above = sum(share[(y, p)][0] > share[(y, p)][1] > share[(y, p)][2] for y in YEARS)
        below = sum(share[(y, p)][0] < share[(y, p)][1] < share[(y, p)][2] for y in YEARS)
        print(f"  {p}: GF > applicants > EF in {above} of {len(YEARS)} years, "
              f"GF < applicants < EF in {below}")


def figure_gf_share_slide(c):
    """Figure 1, picture only, for a slide."""
    figure_gf_share(c, slide=True, name="msca_gf_share_slide")


def figure_noise_share_slide(c):
    """Figure 2 of the paper (Figure 3 of the draft), picture only, for a slide."""
    figure_noise_share(c, slide=True, name="msca_noise_share_slide")


def figure_noise_awards_slide(c):
    """Figure 4 of the draft, sized for a slide."""
    figure_noise_awards(c, slide=True, name="msca_noise_awards_slide")


def figure_noise_awards_ef_slide(c):
    """The noise-awards figure for the European Fellowship, sized for a slide."""
    figure_noise_awards(c, slide=True, name="msca_noise_awards_ef_slide", program="EF")


def figure_award_snapshot_slide(c, year=YEARS[-1], series=SLIDE_SERIES, hidden=(),
                                name="msca_award_snapshot_slide"):
    """One year of msca_award_shares as grouped bars, one group per field of series: its share of
    the top (GF) awards, of all applicants and of the regular (EF) awards, each over all eight
    panels. For a slide (3_slides/source/slides_thesis_15min.tex). The fields in hidden keep their place
    but are not drawn, so that a slide can add them without moving the rest."""
    share = award_share_table(c, [p for p, *_ in series])
    names = {p: "" if p in hidden else label.replace(" \\& ", "\\\\\\& ") for p, label, *_ in series}   # break at the &
    apps_style = "fill=gray!25, draw=gray!60, line width=0.6pt"      # the benchmark, unlike either program
    top = 10 * np.ceil((max(max(share[(year, p)]) for p, *_ in series) + 6) / 10)    # room for the values
    w, h = SLIDE_SCATTER[0], SLIDE_SCATTER[1] - 0.6
    lines = [
        f"% For {', '.join(p for p, *_ in series)}, {year}: the field's share of the GF main-list awards, of the",
        "% eligible GF and EF applicants, and of the EF main-list awards, each over all eight MSCA panels.",
        "% GENERATED BY msca_figures.py - edit that file, not this one. Only the picture.",
        "% " + "; ".join(f"{p} {'/'.join(f'{v:.1f}' for v in share[(year, p)])}" for p, *_ in series),
    ]
    lines += [f"\\definecolor{{msca{k}}}{{HTML}}{{{v}}}" for k, v in PROGRAM_COLOR.items()]
    lines += [
        "\\begin{tikzpicture}",
        "\\begin{axis}[",
        f"  ybar=2pt, bar width=1.15cm, scale only axis, width={w:.1f}cm, height={h:.1f}cm, clip=false,",
        f"  xmin=0.45, xmax={len(series) + 0.55}, xtick={{1,...,{len(series)}}},",   # one group per field
        f"  ymin=0, ymax={top:g}, ytick distance=10, yticklabel={{\\pgfmathprintnumber{{\\tick}}\\%}},",
        "  xticklabels={" + ",".join(f"{{{names[p]}}}" for p, *_ in series) + "},",
        "  xticklabel style={align=center, font=\\small},",
        "  axis x line=bottom, axis y line=left, axis line style={gray!70}, x tick style={draw=none},",
        "  ymajorgrids, grid style={gray!20},",
        "  tick label style={font=\\footnotesize}, label style={font=\\footnotesize},",
        f"  ylabel={{Share of all eight panels, {year}}},",
        "  nodes near coords={\\pgfmathprintnumber[fixed, fixed zerofill, precision=1]{\\pgfplotspointmeta}\\%},",
        "  nodes near coords style={font=\\scriptsize, text=black!80},",
        "]",
    ]
    # top, applicants, regular: the order of the inequality, in the colours of the diagrams
    for k, style in ((0, "fill=mscaGF, draw=none"), (1, apps_style), (2, "fill=mscaEF, draw=none")):
        pts = " ".join(f"({j},{share[(year, p)][k]:.3f})" for j, (p, *_) in enumerate(series, 1) if p not in hidden)
        lines.append(f"\\addplot[{style}] coordinates {{{pts}}};")
    sw = lambda fill: f"\\textcolor{{{fill}}}{{\\rule{{0.32cm}}{{0.2cm}}}}"
    apps_sw = "{\\setlength{\\fboxsep}{0pt}\\setlength{\\fboxrule}{0.6pt}\\fcolorbox{gray!60}{gray!25}{\\rule{0pt}{0.19cm}\\hspace{0.31cm}}}"
    lines += [  # the legend: a row of colour swatches above the plot
        "\\node[font=\\footnotesize, anchor=south] at (rel axis cs:0.5,1.03) "
        f"{{{sw('mscaGF')}~Top (GF) award share\\hspace{{0.6cm}}{apps_sw}~Applicant share"
        f"\\hspace{{0.6cm}}{sw('mscaEF')}~Regular (EF) award share}};",
        "\\end{axis}", "\\end{tikzpicture}", ""]
    (OUTDIR / f"{name}.tex").write_text("\n".join(lines))
    print(f"  wrote output/{name}.tex")


def figure_award_snapshot_soc_slide(c):
    """The slide before msca_award_snapshot_slide: the same figure without the Chemistry bars."""
    figure_award_snapshot_slide(c, hidden=("CHE",), name="msca_award_snapshot_soc_slide")


def figure_field_distributions_slide(c, year=2025):
    """Extend the snapshot to every panel. Each colour is one probability mass function."""
    noise, _ = disagreement()
    panels = sorted(PANELS, key=noise.get)
    labels = {"PHY": "Physics", "CHE": "Chemistry", "LIF": r"Life\\sciences",
              "MAT": "Maths", "ENV": "Environment", "ENG": "Engineering",
              "ECO": "Economics", "SOC": r"Social sciences\\\& humanities"}
    shares = award_share_table(c, panels)
    rows = np.array([shares[year, p] for p in panels])
    assert np.allclose(rows.sum(axis=0), 100)
    ticks = ",".join(rf"{{$\sigma_{{{i}}}$\\{labels[p]}}}" for i, p in enumerate(panels, 1))
    lines = [
        "% GENERATED BY msca_figures.py - edit that file, not this one.",
        f"% {year} shares by field, ranked by reviewer disagreement in 2014-2018.",
        "% " + ", ".join(f"{p} {noise[p]:.5f}" for p in panels),
        r"\begin{tikzpicture}",
        r"\begin{axis}[",
        r"  ybar=1pt, bar width=0.40cm, scale only axis, width=13.2cm, height=3.65cm,",
        r"  xmin=0.5, xmax=8.5, ymin=0, ymax=54, xtick={1,...,8}, ytick distance=10,",
        rf"  xticklabels={{{ticks}}}, xticklabel style={{align=center,font=\scriptsize}},",
        r"  yticklabel={\pgfmathprintnumber{\tick}\%}, yticklabel style={font=\footnotesize},",
        rf"  ylabel={{Share in {year}}}, ylabel style={{font=\footnotesize}},",
        r"  axis x line=bottom, axis y line=left, axis line style={gray!70},",
        r"  x tick style={draw=none}, ymajorgrids, grid style={gray!20},",
        r"  legend style={at={(0.5,1.02)},anchor=south,legend columns=3,draw=none,",
        r"    font=\small,/tikz/every even column/.append style={column sep=10pt}},",
        r"  legend cell align=left, area legend, clip=false,",
        rf"  nodes near coords={{\ifnum\coordindex={panels.index('SOC')}\relax",
        r"    \pgfmathprintnumber[fixed,precision=1]{\pgfplotspointmeta}\%\fi},",
        r"  nodes near coords style={font=\scriptsize\bfseries,rotate=90,anchor=east,inner sep=2pt},",
        r"]",
    ]
    for values, style, legend in zip(rows.T,
            ("fill=topprog,draw=none,text=white", "fill=gray!25,draw=gray!60,text=black",
             "fill=regprog,draw=none,text=white"),
            (r"$Q^T$ Top awards", r"$Q^A$ All applicants", r"$Q^R$ Regular awards")):
        coords = " ".join(f"({i},{v:.6f})" for i, v in enumerate(values, 1))
        lines += [rf"\addplot[{style}] coordinates {{{coords}}};", rf"\addlegendentry{{{legend}}}"]
    lines += [r"\end{axis}", r"\end{tikzpicture}", ""]
    path = OUTDIR / "msca_field_distributions_slide.tex"
    path.write_text("\n".join(lines))
    print(f"  wrote output/{path.name}")


PANEL_NAMES = {"CHE": "Chemistry", "ECO": "Economic sciences",
               "ENG": "Information science \\& engineering", "ENV": "Environment \\& geosciences",
               "LIF": "Life sciences", "MAT": "Mathematics", "PHY": "Physics",
               "SOC": "Social sciences \\& humanities"}


def table_noise_ranking_slide(c):
    """The eight panels ranked by reviewer disagreement sigma_i = 1 - Gwet's AC (disagreement()),
    least noisy first, with its standard error and the number of proposals scored. Only the tabular."""
    noise, se = disagreement()
    R = reviewer_scores()
    panels = sorted(PANELS, key=noise.get)
    lines = [
        "% GENERATED BY msca_figures.py - edit that file, not this one. Only the tabular (booktabs).",
        "% Reviewer disagreement on the 0-5 grade of the IF 2014-2018 reviewer scores, least noisy first.",
        r"\begin{tabular}{clccr}",
        r"\toprule",
        r"Rank & Field & $\sigma_i = 1-\text{Gwet's AC}$ & SE & Proposals scored \\",
        r"\midrule",
    ]
    lines += [f"{i} & {PANEL_NAMES[p]} & {noise[p]:.3f} & {se[p]:.3f} & {len(R[p][0]):,} \\\\"
              for i, p in enumerate(panels, 1)]
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (OUTDIR / "msca_noise_ranking_slide.tex").write_text("\n".join(lines))
    print("  wrote output/msca_noise_ranking_slide.tex")


def table_descriptives_slide(c):
    """Eligible GF and EF applications, awards (the initial main list), the success rate of each
    program and the GF share of applications, by panel and over all eight, pooled over the YEARS
    calls. Panels in the alphabetical order of their names. Only the tabular."""
    a = awards()
    assert set(c) == {(y, p) for y in YEARS for p in PANELS} == set(a), "a call year or panel is missing"
    assert all(a[k][i] <= c[k][i] for k in c for i in (0, 1)), "more awards than eligible applications"
    pooled = {p: [sum(d[(y, p)][i] for y in YEARS) for d, i in ((c, 1), (c, 0), (a, 1), (a, 0))]
              for p in PANELS}
    total = [sum(pooled[p][j] for p in PANELS) for j in range(4)]

    def row(name, gf, ef, gf_aw, ef_aw):
        return (f"{name} & {gf:,} & {ef:,} & {100 * gf / (gf + ef):.1f}\\% & {gf_aw:,} & {ef_aw:,} & "
                f"{100 * gf_aw / gf:.1f}\\% & {100 * ef_aw / ef:.1f}\\% \\\\")

    lines = [
        "% GENERATED BY msca_figures.py - edit that file, not this one. Only the tabular (booktabs).",
        f"% MSCA postdoctoral fellowships, calls {YEARS[0]}-{YEARS[-1]} pooled: eligible proposals and",
        "% proposals on the initial main list (awards), GF (top program) and EF (regular program).",
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        rf" & \multicolumn{{7}}{{c}}{{Calls {YEARS[0]}--{YEARS[-1]}, pooled}} \\",
        r"\cmidrule(l){2-8}",
        r" & \multicolumn{3}{c}{Eligible applications} & \multicolumn{2}{c}{Awards}"
        r" & \multicolumn{2}{c}{Success rate} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
        r"Field & GF & EF & GF share & GF & EF & GF & EF \\",
        r"\midrule",
    ]
    lines += [row(PANEL_NAMES[p], *pooled[p]) for p in sorted(PANELS, key=PANEL_NAMES.get)]
    lines += [r"\midrule", row("All fields", *total), r"\bottomrule", r"\end{tabular}", ""]
    (OUTDIR / "msca_descriptives_slide.tex").write_text("\n".join(lines))
    print("  wrote output/msca_descriptives_slide.tex")


def figure_award_shares_slide(c):
    """The award-share figure for SLIDE_SERIES, sized for a slide (3_slides/source/slides_thesis_15min.tex)."""
    figure_award_shares(c, series=SLIDE_SERIES, panel=SLIDE_PANEL, name="msca_award_shares_slide", labels=SLIDE_AWARD_LABELS)


TARGETS = {"msca_gf_share": figure_gf_share, "msca_noise_share": figure_noise_share,
           "msca_award_shares": figure_award_shares, "msca_noise_awards": figure_noise_awards,
           "msca_noise_pair": figure_noise_pair,
           "msca_upper_tail": figure_upper_tail,
           "msca_award_shares_slide": figure_award_shares_slide,
           "msca_gf_share_slide": figure_gf_share_slide,
           "msca_noise_share_slide": figure_noise_share_slide,
           "msca_noise_awards_slide": figure_noise_awards_slide,
           "msca_noise_awards_ef_slide": figure_noise_awards_ef_slide,
           "msca_award_snapshot_slide": figure_award_snapshot_slide,
           "msca_award_snapshot_soc_slide": figure_award_snapshot_soc_slide,
           "msca_field_distributions_slide": figure_field_distributions_slide,
           "msca_noise_ranking_slide": table_noise_ranking_slide,
           "msca_descriptives_slide": table_descriptives_slide,
           **{name: upper_tail_slide(name) for name in SLIDE_TAILS}}

if __name__ == "__main__":
    names = sys.argv[1:] or list(TARGETS)          # no argument: build every figure
    unknown = [n for n in names if n not in TARGETS]
    if unknown:
        sys.exit(f"unknown target(s) {unknown}; choose from {list(TARGETS)}")
    OUTDIR.mkdir(exist_ok=True)
    c = counts()
    for n in names:
        TARGETS[n](c)
