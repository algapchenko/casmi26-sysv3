# Data and credits

## Public example

Samuel Goldman, Jiayi Xin, Joules Provenzano and Connor Coley, [MIST-CF, Chemical formula inference from tandem mass spectra](https://doi.org/10.5281/zenodo.8151490), Zenodo, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source is `casmi22.zip`, compound number 125 in `CASMI_2022_key_processed.csv` and `CASMI_ID=125` in `CASMI_processed.mgf`. Attribution to the source dataset applies to the [example record](casmi22_125.json), the mass coordinates in [the support table](casmi22_125_support.csv) the [structure and spectrum illustration](../figures/fragment-245.png) and the [interactive version](../docs/fragment-explorer.html). The MIT license in the root covers the software.

I extracted one structure and scan. I kept peaks from m/z 40 to 1.5 below the precursor with at least 1% of the maximum intensity, retained the strongest 64, sorted them by m/z and divided intensities by the maximum. The JSON stores the source m/z values. The scorer subtracts 0.00050 once for this positive-mode scan. The drawing omits stereochemistry. The coloured overlay, ion matches, intensity predictions and rank comparisons are my analysis.

To rebuild the JSON, download [casmi22.zip](https://zenodo.org/records/8151490/files/casmi22.zip?download=1) and run this from the repository root.

```sh
python scripts/extract_example.py /path/to/casmi22.zip
```

The extractor checks the archive SHA-256. Stepped collision energy is stored as 20, 40 and 60 together. That convention is part of the model input and does not imply three separate scans in the source file.

## Model outputs for one query

- [casmi22_125_intensity.csv.gz](casmi22_125_intensity.csv.gz) contains two predictions for compound 125, averaged over the two PhysKAN v3 networks. The first 160 rows come from the short run and the next 320 from the wide run. The 20 columns follow [the ion channel definitions](../casmi26/fragments.py). The trim run uses rows 161–320 of this file, counting from one. The file is gzip-compressed numeric CSV without a header.
- [casmi22_125_support.csv](casmi22_125_support.csv) records the possible matches by measured peak in each run, including the number of matching competitors among 210 alternatives. A possible match only requires a permitted ion near the measured mass.
- [case_scores.csv](case_scores.csv) records the true candidate's score, best alternative and rank under plain (`raw`) and peak-adjusted (`rule`) scoring. It also includes compound 99, an example where the correct answer lost first place. Scores from the two methods have different scales.

## Paired ranking results

[ranks.csv](ranks.csv) contains one row per query. Each of the 1,236 rows records the size of the fixed candidate list, an anonymous resampling group within its panel and twelve ranks. Only the two public examples have case labels.

| Field | Meaning |
| --- | --- |
| `panel` | `main` for the 936 development queries or `second` for a separate 300-query check |
| `cluster` | Family in the main set, scaffold in the second set. IDs are local to each panel |
| `n_candidates` | Candidate list size before scoring |
| `curves`, `standard` | Two earlier forward pairs, each combining two trained networks |
| `_raw` | Plain spectral similarity. Other columns use the peak adjustment |
| `_160`, `_trim`, `_320` | Short run, first 160 outputs of the wide run, or all wide outputs |
| `0` | No correct answer in the top 25. Includes retrieval misses |

The rows contain the evaluator's outcomes. They do not contain the underlying search indexes, competing structures or spectra. See [the experimental design](../docs/experiment.md) for what can be reconstructed.

## Matched curve experiment

[curve_control.csv](curve_control.csv) gives four ranks per query for the [paired training comparison](../docs/experiment.md#did-learning-the-curves-help). Each numbered pair shares a training stream. The frozen model keeps the 700 curve parameters fixed and the learned model updates them. As in the other study a zero means a miss in the first 25. The 936 queries are the same main set, in the order used for this experiment. Family numbers and row order are local to this file. Do not join the two files by row number.

## Learned curves and the write-up figures

[physkan_curves.json](physkan_curves.json) holds the learned curves of the 7M PhysKAN-v2 test model: activation by bond type, the cut-cost curve and the seven fragment curves, each sampled on a grid. [fragment_example.json](fragment_example.json) is the public example above reduced to what one figure needs: which measured peaks the fragment list reaches at each length. `python scripts/writeup_figures.py` draws the five figures of the [write-up](../README.md) from these two files and the submission table; `python scripts/writeup_fragment_example.py` rebuilds the second file.

## Leaderboard

[submissions.csv](submissions.csv) records my results from the Kaggle submissions page on 16 December 2026. Scores are as displayed, rounded to three decimal places. Attempt numbers run from oldest to newest. Three attempts without scores are absent. The two entries marked `selected=1` were selected for the [private leaderboard](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/leaderboard). Selected status is independent of which submission later had the highest private score.

The public leaderboard snapshot after the deadline placed the account 297th at 0.537. The selected retrieval entry was 19th on the private leaderboard at 0.437. Public rank belongs to the account's highest public score, which came from a different submission.

I used my submission descriptions to identify the [milestones](../docs/method.md#from-the-early-runs-to-the-final-two-picks) and the two groups highlighted in [the plot](../figures/all-submissions.png). The `series` field has three values.

- `public_stack` denotes nine scored variants built on the public notebooks, attempts 40, 41, 44, 45, 48, 50, 53, 54 and 55.
- `last_five` denotes attempts 56–60, all versions of my own retrieval system.
- `other` includes the remaining 43 attempts, among them earlier versions of my own approach. This group mixes several approaches.
