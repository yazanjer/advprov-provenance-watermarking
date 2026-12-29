# advprov-provenance-watermarking

Code and results of the article *AdvProv: Threat-Aware Fine-Tuning of a Wavelet-Domain Watermark for C2PA Soft Binding under Generative Regeneration Attacks*.

AdvProv fine-tunes a wavelet-domain watermark against regeneration, platform and learned removal attacks and links the decoded identifier to a C2PA manifest.

## Contents

| Path | Content |
|---|---|
| `src/advprov/` | fine-tuning, removers, channel simulator, error-correcting code, C2PA layer and evaluation |
| `src/trackd_wm/` | base watermarking model, attacks and metrics |
| `scripts/` | tables, per-seed values and the C2PA experiment |
| `docs/` | pre-registration of the grid and the result trace |
| `results/` | per-run evaluation files |

## Installation

```
pip install -r requirements.txt
```

## Data

No dataset is redistributed here. Obtain the data from the owners, under their own terms:

- MS-COCO 2017 (https://cocodataset.org)
- DIV2K (https://data.vision.ee.ethz.ch/cvl/DIV2K/)
- the Forensic Image Database FODB (requested from its owners) for the calibrated platform profiles in `configs/platforms.json`

## Use

```
export PYTHONPATH=src WORK=work RUN_TAG=main-s0 SEED=0
export BASE_CKPT_DIR=<folder with the base model checkpoints>
python -m advprov.run

# tables and tests from the released results
python scripts/analyze.py --root results --out docs/results
```

The run is controlled by environment variables that are read in `src/advprov/run.py` (`MODE`, `CONFIGS`, `STEPS`, `EVAL_N`, `TARGET_PSNR`, `HEAVY`, `TRUSTMARK`, `ADAPT_DB`). The base model checkpoints belong to the first watermarking paper of the series.

## Archive

Trained models and run outputs are held on Zenodo under the reserved DOI 10.5281/zenodo.23534239. The record is restricted until the article is published.

## Notes on provenance

This is a cleaned release of the development repository. Commit and branch identifiers in the documents and result files (for example `r/<run>`) refer to that repository, and the dates of any pre-registered plan rest on its history. Working notes, job-control scripts and upload scripts were removed, and result uploads were replaced by local storage. The methods and the reported results were not changed.

## Licence

The code is released under the MIT licence (see `LICENSE`). Datasets and third-party pretrained models keep their own licences.
