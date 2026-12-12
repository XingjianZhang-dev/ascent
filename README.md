# ASCENT — Scale-Complementary External State for Frozen Long-Context Language Models

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22865846.svg)](https://doi.org/10.5281/zenodo.22865846)
[![Hugging Face dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-dataset-ffd21e)](https://huggingface.co/datasets/XingjianZhangDev/ASCENT)

Code, frozen configurations, per-row experimental records, and audit
documents for the article *ASCENT: Scale-Complementary External State for
Frozen Long-Context Language Models* (Xingjian Zhang; *Array* 32:101399, 2026,
[doi:10.1016/j.array.2026.101399](https://doi.org/10.1016/j.array.2026.101399)). ASCENT writes a bounded,
target-blind, query-conditioned external state from a long input before the
question is revealed and lets a frozen reader answer from that state; the
paper asks whether the benefit of such state grows with reader scale and
reports pre-registered, panel-clustered evidence on BABILong and RULER for
Qwen2.5 readers from 0.5B to 7B, plus a numeric factorial that isolates the
reader-by-state interaction.

## Quick verification (CPU, ~10 seconds, no model weights)

Requires Python 3.10 or newer. The exact NumPy/SciPy pins apply on Python 3.12+; on 3.10–3.11 the requirements file selects the latest compatible releases, and the same checks pass (tested on 3.10–3.13 on Linux and on 3.12 on macOS).

```sh
git clone https://github.com/XingjianZhang-dev/ascent.git && cd ascent
python3 -m venv .venv && source .venv/bin/activate
pip install -r reproduction/requirements-reproduce.txt
make reproduce
```

This re-verifies the SHA-256 manifests of the result trees, recomputes the
four authoritative analysis files from the retained per-row records,
re-renders every generated manuscript table byte for byte, regenerates the
13,824-row transition audit (structure and non-float columns exact, floats to
1e-12), and prints every reported number. Expected last line:

```
ALL REPORTED NUMBERS REPRODUCED
```

Transcripts from fresh clones are in
`reports/FRESH_CLONE_REPRODUCTION_TRANSCRIPT.txt` (macOS, Apple silicon),
`reports/FRESH_CLONE_REPRODUCTION_TRANSCRIPT_LINUX.txt` (Linux aarch64, Python 3.11) and
`reports/FRESH_CLONE_REPRODUCTION_TRANSCRIPT_LINUX_X86_64.txt` (Linux x86-64, Python 3.12.3, exact pins). `make test` runs the unit
tests (tests that need withheld benchmark row bodies or a GPU stack report as
skipped, not passed).

## Repository map

```
ascent/                 core implementation: writers, readouts, certified channel, fusion, state accounting,
                        and the per-row target-blindness instrumentation (target_blindness.py)
experiments/            panel construction, GPU runners, analysis, rendering, audit, comparison and release scripts
configs/                frozen experiment configurations: panel hashes, model revisions, shard SHA-256, decision rules
data/                   panel manifests, row-identifier lists and hashes (no benchmark row bodies); synthetic factorial panels
artifacts/              retained per-row outputs, analysis JSON and SHA-256 manifests of the 2026-08 experiments — unmodified
artifacts_revision/     2026-09 revision experiments: cross-architecture reproduction audit, per-row target-blindness rerun,
                        schema-blind writer ablation (each with a committed pre-registration and environment snapshots)
paper/data/evidence/    unified panel-level CSVs behind the figures and tables
paper/generated/        auto-generated LaTeX tables (regenerated and compared by make reproduce)
reports/                audit reports, including the Phase 0 resolutions, node-identity evidence, power analysis,
                        the 13,824-row transition audit, release-tree integrity and secret scans
reproduction/           environment captures of every compute instance, determinism policy, requirements
docs/                   experiment ledger, protocol, design risks, development history log (hash/date/subject)
VERIFICATION.md         number-to-artifact traceability, definitions of "exact", the cross-architecture sensitivity
                        result, freeze evidence, disclosed interruptions, coverage limits
AI_ASSISTANCE.md        per-file record of AI assistance and independent verification
WRITER_SCHEMA_AND_SCOPE.md   what the BABILong writer extracts, what it was designed for, and what it does not show
PREREGISTRATION_TIMELINE.md  freeze commit, date, config and panel hashes, and first score for every configuration
THIRD_PARTY_NOTICES.md  BABILong (Apache-2.0 code and PG-19 portion / BSD bAbI portion), RULER, model weights
CITATION.cff, LICENSE (Apache-2.0, code), LICENSE-DATA (CC BY 4.0, artifacts)
```

## What is and is not redistributed

- **Included:** all source code; all frozen configurations; every retained
  result record and analysis file that the manuscript's numbers derive from;
  the revision-stage records; panel manifests, per-row identifiers and hashes
  sufficient to rebuild every evaluation panel from the pinned upstream
  revisions with the construction scripts in `experiments/`; synthetic panels
  generated by this project.
- **Not included:** benchmark row bodies (BABILong inputs and RULER task
  files — mixed upstream licences, see `THIRD_PARTY_NOTICES.md`); model
  weights (revisions and shard hashes are pinned in `configs/`); four result
  archives that embed row bodies (listed with hashes in `VERIFICATION.md`
  §9); the 275 MB frozen backup of the final compute instance (SHA-256
  `431049c38a3c91e7b0fb1f8a3d5a52484aeae609a81a12af0c9c5272a5e00821`,
  available to the editor on request).

Provenance fields in retained artifacts record the original development
environment paths. These files are published unmodified so that their
recorded SHA-256 values remain verifiable.

## Where to look

- `VERIFICATION.md` — start here if you want to check a number or a claim.
- `AI_ASSISTANCE.md` — which files AI tools touched, how, and how each is verified.
- `WRITER_SCHEMA_AND_SCOPE.md` — the honest scope of the writer and the schema-blind ablation.
- `PREREGISTRATION_TIMELINE.md` — that configurations were frozen before scores existed.
- `reproduction/DETERMINISM_POLICY.md` — what was pinned and what was not.
- `artifacts_revision/crossnode_2026-09/CROSSARCH_REPRODUCTION_REPORT.md` — the A100 rerun, reported as a sensitivity analysis.

## Archive and citation

Zenodo version DOI of this release (`v1.0-array-revision-1`): `10.5281/zenodo.22865847`
(<https://doi.org/10.5281/zenodo.22865847>); the badge above always resolves to
the latest archived version. Please cite the article and this repository; see
`CITATION.cff`.

The retained records behind the article's numbers are also on the Hugging Face Hub as
[XingjianZhangDev/ASCENT](https://huggingface.co/datasets/XingjianZhangDev/ASCENT), under the same paths.

## Licences

Code: Apache License 2.0 (`LICENSE`). Analysis artifacts and derived panel
metadata: CC BY 4.0 (`LICENSE-DATA`). Third-party material: see
`THIRD_PARTY_NOTICES.md`.
