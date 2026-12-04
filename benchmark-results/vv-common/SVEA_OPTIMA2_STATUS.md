# SVEA-96 Optima2 modelling: status and open items

Reconstructed 2026-12-04 from the transcripts of Claude Code session `241b83c9-106f-440f-9bdd-e1c1071ca823`
(2026-12-02, branch `2D-1D-transport-v2`) and its subagents. Times are UTC; local time is UTC+1.
Items marked *(inferred)* are not stated in the transcripts.

## Fixed constraints (from the user, 2026-12-04)

1. **Branch:** continue the SVEA work on the 2D-1D branch, the local branch `2D-1D-transport-v2` where the
   original session ran. Do not continue it on `main`.
2. **Literature work stays local:** do not run literature-search agents on the cluster.

## Summary

- **Request:** at 12:45:41 the user asked to *"Add to future work: Modelling of the SVEA Optima2 BWR assembly ... Do a
  literature/online search on this now ... If you need me to provide a paper, let me know. Also look for examples of
  other people modelling it. Apparently the meshing is rather challenging, also in 3D."*
- **What was done:** only the literature search, and that was left incomplete.
- **Never done:**
  - no future-work entry was written;
  - the planned `docs/svea96_optima2_plan.md` was never created;
  - no code, mesh or input was started.
- **Where it stopped:**
  - The session's last statement on SVEA (13:00:25) was *"The agent searching for published SVEA-96 dimensions
    is still running. I'll write the SVEA future-work plan when it reports."*
  - The user stopped that agent at 13:04:37, before it handed back.
  - The session transcript ends there, with no SVEA reply after it.
- **What remains:** the findings survive only in subagent transcripts and in a `/tmp` scratchpad.

## 1. Timeline

| UTC (12-02) | Actor | Event |
|---|---|---|
| 12:45:41 | user | SVEA request (quoted above). Before this, the session was on CMFD/Takeda work. |
| 12:45:45–12:46:37 | main | WebSearches found the GRS PHYSOR-2020 TORT-TD/CTF paper, WCAP-15942-NP-A Supp. 1, WCAP-17769-NP, LWR-PROTEUS, Perret NSE 2009 and F3F6. |
| 12:46:41–12:47:10 | main | *"The open sources look sparse"*. Launched 4 agents: (a) fetch the PHYSOR-2020 paper, (b) fetch both WCAPs, (c) dimensions from NEA/SKB/PSI/NUREG/theses, (d) other groups' meshing of SVEA and water-cross BWRs. |
| 12:47:16 | agent a | EPJ PDF: HTTP 403. Nothing obtained. |
| 12:47:27 | agent b | Both WCAPs were downloaded, but WebFetch could not read them (raw bytes, no text layer). |
| 12:47:29–12:48:05 | main | Extracted both WCAPs locally with `mutool`. Every dimension is redacted, and Figs. 2-2 and 2-6 of the Optima2 supplement are blank ("a,c" boxes). WCAP-17769 Fig. 7-1 ("SVEA Fuel Designs", p. 200) is unredacted; rendered to `wcap/fig71.png`. |
| 12:48:12–12:48:27 | main | Found no future-work file in the repo; docs are per-topic `*_plan.md` files. Checked GARNET mesh capability (`tri.py`, `drum_mesh.py`, `mesh.py`). |
| 12:48:38 | main | Interim summary to the user (see §2). **Decision:** *"I'll write this up as a future-work plan (`docs/svea96_optima2_plan.md`) once the agents report."* |
| 12:52:43 | agent d | Handed back its meshing-literature report (§2.3). |
| 12:52:48–12:52:51 | main | Tried to fetch NRC appendix ML031400797 (WCAP-16081-NP, Optima2 geometry, scanned) for OCR. The download was refused (404-byte error page) and no OCR tool is installed. Told the user it must be fetched by hand. |
| 12:47–13:04 | agent c | Downloaded and extracted SSM/SKB, F3F6, NUREG/CR-7284 (via ORNL), SKI 2007:05, GRS-814, an Optima3 flyer and arXiv 1507.05474. The Uppsala thesis download was truncated. Many sites returned 403 (§3). |
| 12:55:35–13:00:25 | user/main | The thread switched to the Takeda quadrature question and a `report.tex` edit (not SVEA). The SVEA plan was deferred again at 13:00:25. |
| 13:04:12–13:04:30 | bg tasks | Uppsala re-download timed out (exit 1). The "wait for Uppsala" task was stopped. |
| 13:04:37 | user | Stopped agent c mid-task. It was mapping SSM Appendix 2 columns with `tools/pos.py`. **No handback, and the session transcript ends.** |

## 2. Literature findings

### 2.1 Optima2 data established

Source key:

- **SSM**: SKB doc 1193244 v4.0, Agrenius 2010, *Criticality safety calculations of disposal canisters*, App. 2,
  p. 63. Public, but it cites confidential Westinghouse data sheets (BTK 00-144 for Optima2).
- **SKI**: SKI Report 2007:05, §5.2.2.
- **WCAP-17769**: non-proprietary version, dimensions redacted.

The SSM column assignment comes from extracted-text order plus pdfminer x-positions. Agent c was still verifying
this when it was stopped; I spot-checked the channel, active-length and cross-width rows today.

| Quantity | Optima2 | Other variants (for comparison) | Source | Note |
|---|---|---|---|---|
| Lattice | 4 × (5×5−1) = 96 rods | Optima3 the same | WCAP-17769, WCAP-15942 Supp. 1 | |
| Axial zones | 96 / 92 / 84 rods | | WCAP-17769, PSI abstracts | |
| Part-length rods | 8 at ≈2/3 length (2 per sub-bundle, next to the central channel); 4 at ≈1/3 length (1 per sub-bundle, outer position) | Optima3 has the same positions but longer rods | WCAP-17769 §2; SKI | Exact lengths and end elevations are redacted ("[ ] above the 7th / 4th spacer"). |
| Water cross | Double-walled cruciform; square central channel turned 45° (a "diamond"); hollow wings | | WCAP-15942 Supp. 1 text; WCAP-17769 Fig. 7-1 | Wall thicknesses are redacted. |
| Rod pitch | 12.78 mm | Optima3 12.77 (Table 31: 12.768 ±0.04); SVEA-96 12.7 | SSM | |
| Rod OD / ID | 9.84 / 8.63 mm | SVEA-96 9.62 / 8.36; Optima 10.3 (WCAP-17769 Fig. 7-1 also says 10.3 mm for Optima) | SSM | |
| Clad thickness | 0.605 mm | Optima3 0.61 | SSM | Zr-2 |
| Pellet diameter | 8.48 mm | Optima3 8.48 ±0.013 | SSM | |
| UO2 density | 10.6 g/cm³ | Optima3 10.60 (App. 2) vs 10.7 ±0.1 (Table 31) | SSM | |
| Active fuel length | 3710 mm | Optima3 3690 | SSM | Disagrees with SKI: "full heated length is 3.68 m". |
| Channel outer / inner / wall | 140.2 / 137.4 / 1.4 mm | SVEA-96, SVEA-100, Optima: 139.6 / 137.4 / 1.1 | SSM | |
| "Central cross inner width" | 29.6 mm, wall 0.8 mm | SVEA-96 29.7 | SSM | What the 29.6 mm spans is unclear *(inferred)*. |
| Water rods (SSM count) | 4 | | SSM | Probably the 4 removed rod positions *(inferred)*. |
| Enrichment / Gd (one design) | 3.87% average, 14 Gd rods, 5 fuel zones | | MDPI J. Nucl. Eng. 7(2) 29, Table 1 | A design instance, not a specification. |
| Inner pin radius | 4.920 mm | | Uppsala UPTEC F10 042 (search snippet only) | Unverified; download truncated. |
| Assembly pitch | 15.24 cm (Leibstadt SVEA-96) | PROTEUS: 152.4 mm nominal | NUREG/CR-7251 Table 16 (snippet only, PDF 403); ResearchGate snippet | Unverified. |

### 2.2 Related open geometry (SVEA-100, Forsmark-3, F3F6, Zwicky 2008)

The F3F6 drawing (Fig. 3, `img/p8_0_Image119.png`) is the most complete fully dimensioned SVEA drawing found.

- **Channel:** □139.6 mm, wall 1.1 mm, corner radii R9 inner and R10.1 outer.
- **Sub-channel:** □65.9 mm, cross-side corner radius R8.
- **Water wing:** 4 mm thick with 0.8 mm walls. Plain cross, no central channel.
- **Rod pitch:** 12.7 (12.55) mm in Table 2, but 12.4 mm in the Fig. 3 drawing. These disagree.
- **Rod and pellet:** clad 9.62 / 8.36 mm, pellet 8.19 mm, diametral gap 0.17 mm.
- **Spacers:** 6 Inconel X-750 per sub-bundle at 568 mm pitch.
- **Axial layout:** 3450 mm enriched plus 2 × 150 mm natural-U blankets.
- **Assembly pitch:** ≈154.75 mm, derived from the gaps *(inferred)*.

### 2.3 Other groups' models and meshing (agent d)

No openly readable paper meshes an Optima2 water cross explicitly with MOC, S_N or FEM.

- **GRS (PHYSOR-2020, EPJ WoC 247 06035; GRS-814, 2025):**
  - 3D pin-by-pin TORT-TD/CTF model with HELIOS pin-cell-homogenized cross sections, qualified against Serpent;
    4×4 mini-core.
  - Pin-power error vs HELIOS: < 3% max, ~1.6% mean (GRS-814).
  - The water cross is folded into homogenized cells *(inferred by agent d)*. GRS-814 text gives no mesh cell
    counts; they may be in its figures.
- **PSI LWR-PROTEUS Phase III:**
  - Optima2 measurements at the 96, 92 and 84-rod sections, modelled with HELIOS/PRESTO-2, CASMO-5/SIMULATE-5
    and MCNPX (Giust et al., NSE 175, 2013, paywalled).
  - Giust's EPFL thesis no. 5257 is listed as open access, but its landing page returned 405.
- **SCALE 6.3 Polaris (2D):** has a `cross` card for SVEA water crosses, a `box` card with corner radius, and
  `dxmap`/`dymap` pin shifts. NUREG/CR-7284 lists "Water diamond and wings (SVEA96-Optima2)" but keeps the
  input proprietary (App. E).
- **MPACT (Kochunas, M&C 2017):**
  - SVEA is listed only as future work.
  - Its difficulties were in geometry and input processing, not the solver.
  - The ATRIUM water box was replaced by a cylinder.
- **Part-length rods:**
  - Jarrett (M&C 2017): "transport boundary layers" in 2D/1D.
  - INL AFP 2019: low-density placeholders where the rods end.
  - Oskarshamn-2 benchmark: part-length assemblies replaced by full-length ones (< 65 pcm).
- **Benchmarks:** none public with a water cross. Oskarshamn-2 (NEA-1881), Ringhals-1 and the Forsmark stability
  benchmarks are restricted under NDA.

### 2.4 Unknown or unpublished

- Optima2 central-channel size, wing gap and wall thicknesses, and all corner radii.
- Part-length rod lengths and end elevations; spacer count and elevations for SVEA-96; axial enrichment and Gd
  zoning.
- Mesh details of the GRS model.

### 2.5 Source quality

| Source | Access | Quality |
|---|---|---|
| WCAP-15942-NP-A Supp. 1, WCAP-17769-NP | Public (NRC), non-proprietary versions | Primary source, but every dimension is redacted. Layout and rod-position text plus Fig. 7-1 only. |
| SSM / SKB 1193244 | Public | Secondary. Tabulated from confidential vendor sheets. Best numeric source for Optima2. |
| F3F6 (OECD-NEA SFCOMPO support) | Public | Primary, but for SVEA-100, not Optima2. |
| SKI 2007:05; MDPI JNE 2026 | Public | Secondary, partial. |
| NUREG/CR-7284 | Public (ORNL copy) | No SVEA dimensions (proprietary). Δk statistics only. |
| GRS-814 | Public | Model description and results; geometry largely absent from the text. |
| PHYSOR-2020 GRS paper, Giust NSE 2013 and thesis, Murphy ANE 2008, NUREG/CR-7251, WCAP-16081-NP appendix, Uppsala UPTEC F10 042 | Not obtained (403, 405, paywall, scanned, or truncated) | Unknown. |

## 3. Artefacts

**Repository.** Nothing exists.

- Not found in any branch (git grep), and not in the stash (`stash@{0}` is an unrelated README edit).
- Working-tree grep of `garnet/`, `tests/`, `tools/`, `results/`, `dev-refs/`, `docs/` and `benchmark-results/`
  finds only the REVIEW_QUEUE entry added today.
- `docs/svea96_optima2_plan.md` does not exist.
- Nothing was found by name on cluster scratch (request 0040).

**At risk of deletion (`/tmp`).** Scratch root: `/tmp/claude-1000/-data-user-poncet-m-GARNET/241b83c9-106f-440f-9bdd-e1c1071ca823/scratchpad/`, about 90 MB, of which 69 MB is `venv/`.

| Path | Content | Keep? |
|---|---|---|
| `wcap/a.pdf`, `a.txt` | WCAP-15942-NP-A Supp. 1 Rev. 1 (2012), 71 pp. | yes |
| `wcap/b.pdf`, `b.txt` | WCAP-17769-NP Rev. 0 (2013), Optima3, 213 pp. | yes |
| `wcap/fig71.png`, `fig_p18.png`, `fig_p19.png` | Fig. 7-1 lattice layout (unredacted); the two redacted Optima2 figures | fig71: yes |
| `pdfs/f3.pdf`, `f3.txt` | F3F6 Forsmark-3 isotopics (Zwicky 2008), SVEA-100 drawing | yes |
| `img/p8_*.png`, `p9_0_*.png` | F3F6 Figs. 3–4: SVEA-100 drawing, enrichment map | yes |
| `pdfs/ssm.txt` | SKB 1193244 text. The PDF is not in the scratchpad (see the next table). | yes |
| `pdfs/grs.txt`, `n7284.txt`, `ski.txt`, `o3.txt`, `arx.txt` | Text of GRS-814, NUREG/CR-7284, SKI 2007:05, the Optima3 flyer, and arXiv 1507.05474 (SVEA-64) | yes |
| `pdfs/uppsala.pdf` | UPTEC F10 042, **truncated** (5.4 MB, no EOF, unreadable) | re-download |
| `pdfs/nureg7251.pdf`, `nureg7284.pdf`, `wcap17769.pdf`, `nrc_appx/appx.pdf`, `dl_epj/p.pdf` | 404- to 781-byte "Access Denied" / JS error stubs | no |
| `dl_cns/a.*`, `dl_j/j.*`, `pdf1/mpact.txt`, `pdf1/o2.txt` | Kozlowski NURETH-14 O-2; Jarrett M&C 2017; Kochunas M&C 2017; Dokhane O-2 | optional |
| `tools/ext.py`, `img.py`, `pos.py` | pypdf text dump, image extraction, pdfminer x/y positions | optional |
| `stimpson2017/`, `young2017/`, `relax_summary.txt`, `report-p*.png` | Takeda/CMFD work, not SVEA *(inferred from timestamps and names)* | n/a |

**Outside `/tmp`.** The session's `tool-results/` directory under the Claude project folder holds WebFetch
downloads that are not in the scratchpad:

- The two WCAP PDFs.
- The SSM PDF, `webfetch-1796215637833-6gavnc.pdf`.
- Probably also the NUREG/CR-7284, SKI and GRS-814 PDFs *(inferred)*.

**Lost.**

- Agent c's own synthesis: it never handed back, so its findings were rebuilt here from its tool results.
- The interpretation of the SSM central-channel rows, which was in progress.
- Agent c's transcript lines 203–273 were not read in full (13:02–13:04: GRS-814 and arXiv extraction).

## 4. Open items for the follow-up review

| P | Item | Suggested action |
|---|---|---|
| H | Sources survive only in `/tmp` and the session's tool-results directory | Copy the "keep" files in §3 to a durable local location, e.g. `dev-refs/svea/`, **on `2D-1D-transport-v2`**. Check redistribution before committing third-party PDFs (WCAP NP and SKB are public; for GRS and the others, decide whether to commit them or only cite them). |
| H | The future-work entry the user asked for was never written, and neither was `docs/svea96_optima2_plan.md` | Write both on **`2D-1D-transport-v2`** (not `main`), using §2 and §4 of this file. |
| H | Optima2 water-cross internals and part-length rod lengths are not public | Ask the user for papers, as they offered: the GRS PHYSOR-2020 paper, Giust's EPFL thesis 5257, NUREG/CR-7251, WCAP-16081-NP (ML031400797), UPTEC F10 042, Perret NSE 2009 / Murphy ANE 2008. Alternatively, agree a documented "Optima2-like" reference geometry (SSM values plus the F3F6-style cross). Any further search runs **locally, not on the cluster**. |
| M | Source disagreements | Resolve before fixing a geometry: active length 3710 (SSM) vs 3680 mm (SKI); SVEA-100 pitch 12.7 vs 12.4 mm (F3F6 table vs drawing); UO2 density 10.6 vs 10.7; meaning of "central cross inner width 29.6 mm"; assembly pitch 152.4 / 15.24 cm vs ≈154.75 mm. |
| M | SSM column mapping only partly verified | Finish the `pos.py` check of SSM App. 2 p. 63 (light, local) and record row-by-row values with columns. |
| M | GARNET meshing gap: 45° diamond central channel, 0.8–1.4 mm walls, hollow wings, rounded corners, and 96→92→84 axial lattices in 2D/1D | Decide the approach in the plan. Options the session listed: Cartesian S_N with area-fraction blending (as in pin-resolved C5G7); gmsh unstructured diffusion (2D/3D); tri S_N (structured equilateral lattice only). Note the Jarrett boundary-layer issue for part-length rods in 2D/1D. |
| L | GRS-814 mesh details are absent from the text | Look at its figures (§6–9) for radial/axial cell counts and water-cross treatment. |
| L | The Uppsala thesis is truncated | Re-download it locally by hand (`https://www.diva-portal.org/smash/get/diva2:328179/FULLTEXT01.pdf`) and check the 4.920 mm inner-pin-radius snippet. |
