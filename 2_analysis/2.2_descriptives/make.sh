#!/usr/bin/env bash
# Module 2.2_descriptives: the data figures, written to output/.
#   - source/msca_figures.py      Figures 1 and 2 and the full-page noise figure of the paper,
#                                 the two award figures of
#                                 4_paper/source/Intro_draft.tex, and slide versions of
#                                 Figures 1 and 2, the award-share, the noise-award and the
#                                 survival-function figures (and their CDFs), the noise-ranking table and the
#                                 descriptives table for the slides
#   - source/msca_noise_pages.py  robustness of Figure 2 to the measure of reviewer noise
#   - source/sshrc_figures.py     success-rate equalization across SSHRC Insight Grant committees
#   - source/world_map.py         world map of the funders that run vertically ranked programs
# All but world_map.py (which reads the Natural Earth map in 0_raw) read the clean tables in
# 1_data/output. Each script can also be run alone, from source/,
# and msca_figures.py and sshrc_figures.py take figure names to build just those.
set -euo pipefail

MODULE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG="${MODULE_DIR}/output/make.log"

rm -rf "${MODULE_DIR}/output"
mkdir -p "${MODULE_DIR}/output"
echo "Making 2.2_descriptives: started $(date '+%Y-%m-%d %H:%M:%S')" | tee "${LOG}"

cd "${MODULE_DIR}/source"
python3 -u msca_figures.py 2>&1 | tee -a "${LOG}"
python3 -u msca_noise_pages.py 2>&1 | tee -a "${LOG}"
python3 -u sshrc_figures.py 2>&1 | tee -a "${LOG}"
python3 -u world_map.py 2>&1 | tee -a "${LOG}"

echo "Making 2.2_descriptives: finished $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "${LOG}"
