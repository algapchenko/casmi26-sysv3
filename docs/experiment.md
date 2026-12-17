# What changed at fragment 245?

A forward model has two jobs. The code proposes possible peak positions. The network has to distribute intensity among them. I wanted to know which part had failed when a correct structure was already in the candidate list.

![Two ring cuts, observed masses and the number of possible matches at each limit](../figures/fragment-245.png)

## One query with a known answer

[CASMI 2022 compound 125](../data/README.md) has formula C36H42O8. Its positive-mode scan has a precursor at m/z 620.3208 with an ammonium adduct. I kept 64 peaks. Heights in the figure come from the measurement. The colours indicate which positions the model could match.

The list starts with the intact molecule. I sorted the remaining atom sets by a hand-written cost for the broken bonds, then by the number of cuts and decreasing retained mass. The first 160 entries could explain just the base peak at m/z 105.0330. That position was also available to [86 of the 210 other candidates](../data/casmi22_125_support.csv).

At entry 245 two bonds in a ring are cut. The highlighted portion retains 23 heavy atoms. The allowed ion channel labelled `−2CO + H⁺` gives m/z 257.1900, close to the adjusted observation at 257.1893. The match is a numerical possibility. It does not establish that this particular ion formed in the instrument.

## Separating two effects

Changing the limit changes what the network sees, and also which outputs enter the score. To separate them I kept the trained weights and candidate lists fixed. Each limit applies to every candidate, including the incorrect ones.

| Run | Fragments seen | Fragments scored | Reachable peaks | Plain similarity | Rank after peak adjustment |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short | ≤160 | ≤160 | 1 | 0.127960 | 20 |
| Trim | ≤320 | first 160 | 1 | 0.102316 | outside 25 |
| Wide | ≤320 | ≤320 | 39 | 0.280145 | 1 |

**Trim reuses the wide predictions.** Only the last rows are discarded, before merging nearby masses and normalizing the spectrum. In this example the extra output positions mattered. The exact point at which the rank changed is unknown. The sweep measures mass coverage at every prefix, and the ranking experiment compares the three runs above.

Try `python -m casmi26.coverage` to recover the curve from the structure. With PyTorch, `python -m casmi26.replay` recomputes all three plain similarities from the saved model outputs. The adjusted ranks also depend on the competing structures. Those ranks are [recorded results](../data/case_scores.csv).

### Could 160 slots have been enough?

All 38 additional peak positions first became reachable between entries 245 and 273. Every fragment in this stretch came from a double ring cut. I tried replacing the last 29 entries of the original list with those 29.

| Fragment indices, counting from one | Slots used | Possible matches |
| --- | ---: | ---: |
| 1–160 | 160 | 1 |
| 1–320 | 320 | 39 |
| 1–131 plus 245–273 | 160 | 39 |
| 1–244 plus 274–320 | 291 | 5 |

The third list matches exactly the same measured positions as the second. I used the observed spectrum and the known answer to choose it. This is a retrospective check of the ordering heuristic. I did not rank the candidates with this hand-picked list. An interesting next experiment would reserve some slots for different cut types before looking at the spectrum.

[Inspect the cuts interactively](fragment-explorer.html) by downloading the HTML file and opening it locally. Try 244, 245 and 273, or select a spectrum peak to jump to its first possible match.

### Where this went wrong

Compound 99 went from 31 to 33 possible matches out of 61. Its adjusted score fell from 0.579 to 0.540, while the best alternative stayed near 0.571. The correct molecule went from **first to tenth**. More possible matches can also help the wrong candidates, and unmatched predictions consume intensity.

## How often did the longer list help?

![Changes in reciprocal rank on the two validation sets with paired intervals](../figures/fragment-budget.png)

I ran two pairs of earlier forward networks. The PhysKAN pair has learned scalar corrections, and the standard pair uses the base architecture. Each pair averages its two intensity predictions before matching peaks. Each comparison below is **within** a pair. The training histories differ across pairs.

The main set has 936 queries. It was used during development. I also checked a second set of 300 queries separately. A query may contain multiple scans. The correct structure was in 892 and 296 shortlists, respectively. All queries stay in the denominator, including misses and two main-set queries without usable scans.

| Set | Pair | 160 | Trim | 320 | Top-1 wins / losses, 160 → 320 |
| --- | --- | ---: | ---: | ---: | ---: |
| Main set | PhysKAN | 0.4131 | 0.4104 | 0.4259 | 33 / 26 |
| Main set | Standard | 0.4125 | 0.4171 | 0.4329 | 45 / 25 |
| Second set | PhysKAN | 0.8651 | 0.8657 | 0.8719 | 6 / 2 |
| Second set | Standard | 0.8645 | 0.8592 | 0.8597 | 2 / 4 |

On the main set, both pairs benefit from **scoring** the added fragments. The evidence is inconclusive on the smaller second set. Its intervals include zero for both models. These comparisons concern the forward scorer on fixed shortlists. They cannot isolate the effect on the final Kaggle score.

### Calculation for the fragment limits

For each query I deduplicated the ordered candidates by connectivity key and assigned reciprocal rank `1/r` when the first correct key was in the top 25. Every other outcome scores zero. The leaderboard has its own [structure standardization](https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank). Local ranks use the archived keys.

The intervals are paired percentile bootstrap intervals for the mean difference. I resampled 657 molecular families in the main set and 293 scaffold groups in the second set, with replacement, 10,000 times. All queries in a sampled group travel together. Each replicate is weighted by its number of queries. Seed 20261213. These intervals describe variation within each set. Selection of models and examples is outside that calculation.

- [All 24 comparisons](comparisons.md) include plain similarity and the peak-adjusted score.
- [Ranks](../data/ranks.csv) and [calculation](../casmi26/results.py) reproduce the table without model weights.
- [Method](method.md) explains what changed for the final entry. [Data credits](../data/README.md) cover the spectrum and structure.

## Did learning the curves help?

Two separate experiments on the same 936 development queries: small networks trained with the curves from the first step, and the final 20M networks, where the curves were added after training.

### A 7M model trained with the curves from the first step

Five networks of 7.4M parameters were trained from scratch for 5,000 steps on the same batches: two controls with different seeds and three PhysKAN variants.

- **v1** uses full-width curves (+87,774 parameters).
- **v2** uses scalar curves, and its cut-cost curve shares an axis with collision energy (+734).
- **v3** is v2 without the energy axis (+604), because the nominal collision energy is measured in different units on different instruments. The final 20M networks use this design.

Each number is MRR@25 of one network ranking fixed candidate lists by its predicted spectrum. The columns are my three validation sets and the hardest part of the main one.

| Model | Extra parameters | 936 queries | Hardest 232 | 300 queries | 129 queries | Queries better / worse than control 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control, seed 1 | 0 | 0.2894 | 0.2553 | 0.6095 | 0.1942 | – |
| Control, seed 2 | 0 | 0.2882 | 0.2347 | 0.6130 | 0.1781 | 217 / 205 |
| PhysKAN-v1 | +87,774 | 0.2843 | 0.2438 | 0.6232 | 0.1903 | 222 / 222 |
| PhysKAN-v2 | +734 | 0.2859 | 0.2318 | 0.6396 | 0.1813 | 201 / 205 |
| PhysKAN-v3 | +604 | 0.2988 | 0.2599 | 0.6234 | 0.1923 | 214 / 208 |

v3 has the highest mean on the main set and on its hardest 232 queries. Query by query it is close to a coin flip against the control (214 better, 208 worse), so this is one seed of evidence. The curves drawn in the [write-up](../README.md) are those of v2, stored in [physkan_curves.json](../data/physkan_curves.json).

### Curves added to trained 20M networks

In each of two runs I trained a matched pair from the same starting checkpoint. The two networks in a pair saw the same 96,000 training queries in the same order over 6,000 steps. The control froze the 700 extra parameters at their initial values. Both networks could update the other 19,928,841 parameters. I changed the training stream between runs.

![Changes in first-place accuracy for the two paired runs](../figures/curve-control.png)

| Training run | Frozen MRR@25 | Learned MRR@25 | Top-1 wins | Top-1 losses |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.39198 | 0.39070 | 10 | 10 |
| 2 | 0.38682 | 0.38870 | 13 | 9 |

Of the 22 distinct queries that gained first place, only one gained it in both runs. No query lost first place in both runs. A grey dot in the figure means that first-place correctness stayed the same. Lower ranks could still move.

For each query I averaged the two differences in reciprocal rank, then resampled the 657 families 4,000 times with seed 20261213. The mean difference was **+0.00030**, with a paired 95% interval of **−0.00361 to +0.00396**. That gives little evidence of a consistent benefit here. This test compares individual networks with plain spectral similarity. It cannot tell us whether mixing architectures improved the final ensemble.

[Run-level ranks](../data/curve_control.csv) · [Calculation](../casmi26/results.py)
