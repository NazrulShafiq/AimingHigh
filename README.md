# Aiming High Under Noisy Evaluation

*Sorting into Programs Across Fields in Grantmaking.* Code, data and LaTeX sources of the
paper. The repository is organized on the
[GentzkowLabTemplate](https://github.com/gentzkowlab/GentzkowLabTemplate), © 2024 by Matthew
Gentzkow and distributed under the MIT license.

## Organization

Each module reads only the raw data or the `output/` of earlier modules, runs the code in its
`source/`, and writes everything it produces to its own `output/`, logging to
`output/make.log`. Builds are incremental where they are slow: `2.1_theory` rebuilds only the
figures that are new or whose code changed, and `4_paper` lets latexmk rerun only what changed.
The fast modules (`1_data`, `2.2_descriptives`, under a minute each) rebuild from scratch.

| Module | Contents |
| --- | --- |
| `0_raw/` | Raw MSCA workbooks, SSHRC Insight Grants statistics and the Natural Earth world map, never modified (provenance in `0_raw/README.md`). |
| `1_data/` | `build_msca_data.py` cleans the MSCA workbooks into two CSV tables: eligible GF/EF applications and main-list awards by year and panel, and the reviewer scores of each proposal. `build_sshrc_data.py` cleans the SSHRC workbooks into eligible applications and awards by year, stream and committee. |
| `2_analysis/2.1_theory/` | `generate_figures.py` computes every theory figure of the paper from the model, and the slides' tables of parametric distributions with the Ψ property (`dists_psi_slide`) and with unbounded support (`dists_unbounded_slide`), each row checked numerically, their QQ plot of convex, linear and concave Mills ratios (`qq_mills_slide`), and a slide-sized copy of the paper's regular/top QQ figure (`qq_diagonal_slide`, built with `qq_transfer`); `static/` holds the distributions table and two figures without generating code. |
| `2_analysis/2.2_descriptives/` | `msca_figures.py` draws the data figures of the paper (Figures 1 and 2, and the full-page `msca_noise_pair` of its empirical section), the two noise figures also separately for `Intro_draft.tex`, and slide versions of Figures 1 and 2 and of the award figures (the award shares also as a 2025 snapshot, the noise-award figure also for the EF) and of the survival functions of awards and applicants by reviewer disagreement (`msca_upper_tail`; as CDFs, pooled and call by call, for the 15-minute deck: `msca_cdf_*_slide`), the table ranking the fields by reviewer disagreement (`msca_noise_ranking_slide`), and a descriptives table of applications, awards and success rates by field (`msca_descriptives_slide`); `msca_noise_pages.py` checks the robustness of Figure 2 to the measure of reviewer noise; `sshrc_figures.py` draws the figures on success-rate equalization across SSHRC committees; `world_map.py` draws the world map of the funders that run vertically ranked programs (those named in the introduction, plus Chile, South Korea and Norway). |
| `3_slides/` | `source/slides_thesis_15min.tex`, the 15-minute thesis talk (beamer), compiled from VS Code into `3_slides/output/` twice: `slides_thesis_15min.pdf` for the audience and `slides_thesis_15min_notes.pdf` with the speaker notes. Like the paper, it inputs its figures directly from `2_analysis/2.1_theory/output` and `2_analysis/2.2_descriptives/output` (slide versions are separate targets of the generating scripts) and never holds copies of figures or data. `legacy/` holds older decks: the PDFs of earlier talks and `slides_thesis.tex`, the full-length talk, which still compiles from there. |
| `4_paper/` | `source/` holds only the LaTeX code of the paper (`Writeup.tex`) and of its Econometrica-format version (`Writeup_format.tex`); they input the figures and tables directly from `2_analysis/2.1_theory/output` and `2_analysis/2.2_descriptives/output`, and compile into `4_paper/output/` with the settings in `4_paper/latexmkrc`. |

## Running

Set up once (Python virtual environment in `.venv`; LaTeX must be installed separately):

```sh
bash setup.sh
source .venv/bin/activate
```

Bring everything up to date, from the raw data to the paper:

```sh
bash run_all.sh
```

Or one module, e.g. `bash 4_paper/make.sh`. To add a theory figure, write its builder and add it
to `TARGETS` in `generate_figures.py`; `bash 2_analysis/2.1_theory/make.sh` then builds that
figure alone. `bash 2_analysis/2.1_theory/make.sh --all` rebuilds every theory figure from
scratch (about 15 minutes), and `bash 2_analysis/2.1_theory/make.sh <name> ...` just the named
ones (`python3 generate_figures.py --list` shows the names).

### The paper

- **VS Code (LaTeX Workshop):** saving `Writeup.tex`, `Appendix.tex` or `Writeup_format.tex`
  compiles `Writeup_format.pdf` into `4_paper/output/`, with the recipe in
  `.vscode/settings.json`. The recipe "paper: both versions" also compiles `Writeup.pdf`.
- **Figure cache:** builds in VS Code keep every drawn figure in `4_paper/output/aux/` (package
  memoize, set up in `4_paper/latexmkrc`) and redraw it only when its file or the preamble
  changes, so a text edit compiles in about 2 seconds rather than 6. Delete
  `4_paper/output/aux/` to redraw everything. The cache needs LaTeX's `-shell-escape`.
- **Before committing or sharing the PDFs:** run `bash 4_paper/make.sh`. It compiles both versions
  without the figure cache, which makes the PDFs about four times smaller.
- **Overleaf:** the Overleaf project must keep the repository's folder layout for the paper and
  its inputs, `4_paper/source/`, `2_analysis/2.1_theory/output/` and
  `2_analysis/2.2_descriptives/output/`, with `4_paper/source/Writeup.tex` (or
  `Writeup_format.tex`) as the main document. Overleaf compiles one main document at a time.

Generated files (every `output/`) are never edited by hand: change the code that writes them.
