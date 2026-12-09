# Replication package

**Paper:** noise-corrected order-m mortality benchmarks for hospital comparison, with a simulation study and an application to SUS hospitals in Brazil (manuscript under review; the full reference will be added on publication).

This package holds the code for the Monte Carlo study and for the application to SUS hospitals in Brazil, together with every stored result behind the tables and figures. All inputs are public. Raw DATASUS files are not included because of their size; the download scripts fetch them.

## Contents

| Folder | Content |
|---|---|
| `simulation/` | Monte Carlo designs D1–D9, the core estimators (`simcore.py`), the figure script and stored results (`*.json`) |
| `application/code/` | Python scripts for the SIH/SUS application |
| `application/work/` | Stored results of the application (`*.json`) |
| `application/dl_rd.sh`, `application/dl_cnes.sh` | Download SIH/SUS RD files and CNES files from DATASUS |
| `application/KE_HOACH_PHAN_TICH.md` | Analysis plan written before the data were analysed, with a dated log of every later change (in Vietnamese) |
| `application/raw`, `cnes`, `sim`, `pq` | Empty folders for raw and converted data |

## Software

Python 3.9 with numpy 2.0, scipy 1.13, pandas 2.3, scikit-learn 1.6, pyarrow, pyreaddbc and dbfread; matplotlib for the figure. Set `OMP_NUM_THREADS=1` when running many simulations in parallel.

## Simulation (from `simulation/`)

The number of replications R of each design is given in the table captions of the manuscript and the Online Resource.

| Manuscript | Command | Stored result |
|---|---|---|
| Design D1, known E (Section "Simulation evidence") | `python3 d1.py unif|exp <R> <seed>` | `d1_unif.json`, `d1_exp.json` |
| Design D2, patient-level data, machine-learning first step | `python3 d2.py <R> <seed>`, `python3 d2x.py a|b <R> <seed> <out>` | `d2_raw.json`, `d2a.json`, `d2b.json` |
| Design D3, scale–benchmark test | `python3 d3.py <R> <seed>` | `d3.json` |
| Design D4, NPMLE comparison, overdispersion, hidden case-mix | `python3 d4.py npmle 150 41`, `python3 d4.py od 100 42`, `python3 d4.py cm 150 43` | `d4_npmle.json`, `d4_od.json`, `d4_cm.json`, `d4_npmle_coldstart.json` |
| Illustration of flags and targets | `python3 d5_illus.py 200 51` | `d5_illus.json` |
| Designs D6–D8 (small density at the boundary, under-recording) and the m rule | `python3 d6_rev.py 200 61` | `d6_rev.json` |
| Diagnostic for the SIMEX basis | `python3 d9_diag.py 200 71` | `d9_diag.json` |
| NPMLE with a normal likelihood (Online Resource) | `python3 npmle_normal_check.py` | `npmle_normal_check.json` |
| Other supplementary checks | `python3 extras.py` | `extras.json` |
| Tables of D4–D5 | `python3 make_tables_d4.py <outdir>` | LaTeX tables |
| Figure 1 (funnel plot) | `python3 fig1_en.py` | `fig_funnel_en.pdf` |
| Figure 2 (coverage against $(m-1)f_0\sigma_{\rm med}$, design D1) | `python3 fig2_coverage_en.py` (reads `d1_unif.json`, `d1_exp.json`) | `fig_coverage_en.pdf` |

## Application (from `application/`)

Data root: the scripts use the folder above `code/` (that is, `application/`) unless the environment variable `K3M_DATA` points elsewhere.

1. **Download.** `zsh dl_rd.sh` (SIH/SUS RD, 2018-01 to 2020-03 and 2022-01 to 2024-03) and `zsh dl_cnes.sh` (CNES ST, LT, PF). For the SIH/SIM coverage screen, put the SIM files `DO{UF}{2018,2019}.dbc` from `ftp.datasus.gov.br/dissemin/publicos/SIM/CID10/DORES/` into `sim/`.
2. **Build.** `python code/rd2pq.py`, then `python code/build.py A` (2018–2019) and `python code/build.py B` (2022–2023).
3. **Risk model.** `python code/risk.py A`, `python code/risk.py B`, `python code/risk_noicu.py A`.
4. **Analysis and stored results** (all in `work/`):

| Manuscript | Script | Stored result |
|---|---|---|
| Main analysis, conditions, scale–benchmark relation (Section "Application") | `code/analysis.py` | `results.json`, `build_log_*.json` |
| Order-m DEA cross-tabulation (Online Resource) | `code/t1.py`, `code/rev_t1.py` | `results_rev.json` |
| Data rules, tiers, sensitivity analyses | `code/rev.py`, `code/extra.py` | `results_rev.json` |
| Small-count bias of the overdispersion estimate | `code/rev_phisim.py`, `code/rev_phisim2.py`, `code/rev_cond_adj.py` | `rev_phisim.json`, `rev_phisim2.json`, `rev_cond_adj.json` |
| SIH/SIM coverage screen | `code/sim_cov.py` | `sim_cov.json` |
| Arrays for the steps below | `code/rev2.py prep` | `work/rev2_arrays.npz` (not stored) |
| Small-count variance | `code/rev2.py r12` | `rev2_r12.json` |
| NPMLE parametric bootstrap | `code/rev2.py r13` | `rev2_r13.json` |
| Data-calibrated check (Algorithm, step 6) | `code/rev2.py r14` | `rev2_r14.json` |
| Pipeline bootstrap | `code/rev2.py r15` | `rev2_r15.json` |
| Funnel limits, flags and targets | `code/rev2.py r16` | `rev2_r16.json` |
| Stroke with m = 9 | `code/r17_stroke.py`; `REV2_M=9 REV2_SUF=_stroke9 python code/rev2.py r13|r14 Stroke_I60_I64` | `r17_stroke.json`, `rev2_r13_stroke9.json`, `rev2_r14_stroke9.json` |
| SIM-screened sample, emergency admissions | `code/r18_prep.py`; `REV2_NPZ=work/rev2_arrays_sim.npz REV2_SUF=_sim python code/rev2.py r13 simscr`; `REV2_NPZ=work/rev2_arrays_sim.npz REV2_R13=rev2_r13_sim.json REV2_NEST=0 REV2_HS=0 REV2_R=100 REV2_SUF=_sim python code/rev2.py r14 simscr` | `r18_emer.json`, `rev2_r13_sim.json`, `rev2_r14_sim.json` |

## License

MIT (see `LICENSE`). DATASUS data are public and are subject to their own terms of use.
