# How the final entry worked

SYSV3 v13c Wide was a retrieval system. Each query could contain several mass spectra of the same unknown molecule. The output was an ordered list of at most 25 structures. A correct answer in first place was worth twice as much as one in second under [MRR@25](https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank).

![Candidate search and ranking for one unknown molecule](../figures/search-and-rank.png)

This page follows the pipeline step by step. The [write-up](../README.md) gives the short version.

## Keeping the right molecule in play

I used the precursor and adduct to estimate neutral mass and searched precomputed structure indexes, including PubChem. I also looked for reference spectra and natural products close in mass. The initial scores combined spectrum-to-structure predictions, mass error, evidence from reference spectra and database priors.

Several models could nominate candidates. In the main search path I kept up to 425 structures, reserving room for candidates found by a fast forward scorer. An inverse model could append up to 80 more. This was an intermediate list. Reference matches and additional structure sources could still change it.

The costliest forward models saw a union of shortlists.

| Selection | Limit before merging |
| --- | ---: |
| Combined score | 180 |
| Score with several database priors disabled | 100 |
| AP4 spectrum–structure similarity | 40 |
| S2b inverse model | 50 |
| External reference match | All at or above 0.65 |
| Local forward scores, when available | 60 |

Overlapping nominations cost one evaluation. I sent every structure through when there were 180 or fewer. The final configuration disabled the optional analogue generator. A separate **analogue scorer** still used reference neighbours to help predict spectra for candidates already present.

### Did the wider search find more correct structures?

I used 232 development queries where the correct connectivity key was missing from my compact catalogue within 12 ppm of the estimated mass. I ran the same spectrum-to-structure model with two search budgets. Both runs searched PubChem and skipped external library additions. I counted a hit when one of the known connectivity keys appeared anywhere in the intermediate list.

| Local search | Main limit | Extra nominations | Mean list size | Lists with the answer |
| --- | ---: | ---: | ---: | ---: |
| Earlier settings | 360 | 50 | 376.6 | 204 / 232 |
| Wider search | 400 | 80 | 435.8 | 210 / 232 |

These are recorded totals from the search benchmark. Several limits changed together, including the number of candidates considered by the fast forward scorer. The wider search retained six more correct answers in aggregate. This benchmark stopped before final ranking, and the original search index and model weights are outside this repository. In the [submitted settings](../reference/v13c_settings.json) I raised the main limit again to 425. I have no equivalent count for that run on the hidden set.

## What the forward model learns

[The fragment code](../casmi26/fragments.py) removes stereochemistry, enumerates retained atom sets from bond cuts and assigns a heuristic cost to each cut. The [forward network](../casmi26/models/forward.py) then performs four operations.

1. Five rounds of graph message passing combine bonded atoms. Six attention layers also see shortest-path distance and bond type. A shared token supplies adduct, polarity and collision energy.
2. Each fragment pools the atoms it retains and loses. Directed messages across cut bonds describe the boundary. The representation includes mass, mass fraction, C/N/O counts, retained atom count and cut cost.
3. Related fragments exchange information through containment, shared cuts and similar masses. Four further attention layers compare fragments.
4. Each fragment has 20 potential ion channels. Adduct, elements and precursor mass determine which channels are allowed. The output is a nonnegative intensity per allowed channel. Mass offsets stay in double precision.

The standard network has 19,928,841 parameters. [PhysKAN](../casmi26/models/curves.py) adds 700. They learn a correction to ReLU by bond class, a curve over cut cost by polarity and cut type, and seven curves over fragment properties. The cost is a hand-set ordering heuristic. A 7M test model trained with the curves from the first step and a matched comparison on the 20M networks are in the [experiment notes](experiment.md#did-learning-the-curves-help). In the 20M networks the curves were added after training, and the change was small and varied between runs.

### Training and scoring

I fine-tuned the standard forward models on a mixture of measured competition and open library spectra. The [fine-tuning objective](../casmi26/models/objective.py) combines fitting the spectrum with identifying the right molecule among alternatives. The standard v4 run used 16 queries per step, each with up to 16 candidates. Training alternatives included other structures with the same molecular formula and structures with another formula close in mass. The loss put equal weight on two terms.

- Fit the true spectrum with a mixture of square-root intensity cosine (45%), mass-weighted cosine (35%) and Jensen–Shannon similarity (20%).
- Rank the correct molecule using cross-entropy over candidate similarities divided by 0.04. Each similarity combines Jensen–Shannon (75%) and mass-weighted cosine (25%).

The two standard v4 checkpoints used 5,000 steps, AdamW, peak learning rate 0.000045, 250 warm-up steps, cosine decay and an exponential moving average of 0.996. These settings describe that fine-tuning stage only.

The main v13c forward branch was configured for **two standard v4 and two PhysKAN v4 networks**, all at up to 320 fragments. It averaged their predicted intensities first. [The peak scorer](../casmi26/models/scoring.py) merged nearby predicted masses and matched them to measured peaks within the larger of 0.005 Da and 15 ppm. Unmatched predictions still consumed intensity. I kept a plain similarity and a second score that uses how frequently the other candidates explain each peak, relative mass, observed intensity and prediction error.

The [160 versus 320 experiment](experiment.md) used earlier v3 pairs and held the acyclic bond-pair search setting at 24. The final pass used 48. The local comparison cannot assign a leaderboard gain to the four-network ensemble or to PhysKAN alone.

## Turning scores into a list

I combined standardized scores within a query. Floors on the scale of each score limited the influence of tiny differences. Strong reference matches changed which scores could reorder the list. Other inputs included joint spectrum–structure models, evidence from related queries, a learned ranker and mass consistency. When the late subformula model succeeded the notebook set the inverse similarity weights to 0.12 for positive protonated queries and 0.08 otherwise, and the fingerprint weight to 0.12. The configuration file records settings before that conditional change. The [ranking code](../casmi26/ranking.py) shows the main normalization, shortlist and voting rules.

I collapsed duplicate connectivity keys and used a bounded tautomer search near the top to free slots for alternative structures. This is a practical approximation to the official evaluator. For eligible queries, six families of scores could swap the first two answers. A swap required at least five favourable votes, a mean standardized advantage of at least 0.25 and no vote below −0.35. Library and mass checks could rule out a swap before voting.

## From the early runs to the final two picks

I kept [the scores for all 57 completed submissions](../data/submissions.csv). The table shows selected milestones in chronological order. Each score is MRR@25 on the corresponding Kaggle split.

| Attempt | What changed | Public | Private |
| ---: | --- | ---: | ---: |
| 12 | Database search with formula, fingerprint and spectrum–structure scores | 0.213 | 0.212 |
| 13 | Only structures with a reference spectrum match of at least 0.6 | 0.133 | 0.144 |
| 15 | Only generated structures, using two predicted formulas | 0.200 | 0.201 |
| 17 | Attempt 12 with another model reranking the first 200 candidates | 0.252 | 0.240 |
| 31 | Retrieval, library evidence and two forward models | 0.413 | 0.419 |
| 48 | Public notebook variant before the final peak adjustment | 0.537 | 0.381 |
| 50 | Selected public notebook variant | 0.537 | 0.384 |
| 56 | Highest private score in my history | 0.470 | 0.443 |
| 60 | Selected retrieval system | 0.457 | 0.437 |

The recorded change between attempts 12 and 17 was an additional spectrum–structure model reranking the same shortlist. The difference was +0.039 public and +0.028 private. Many things changed between attempts 17 and 31, so their difference cannot be attributed to forward prediction alone.

## Two submissions

![Scores for the two selected submissions](../figures/two-picks.png)

I used the other slot for **Atom20 Peak**, built on the best public notebook. My added step preserved its top choice and reordered positions 2–25. The two entries differed in many ways. The reversal on the private leaderboard is a comparison of complete submissions.

The nine variants of the public notebook scored between 0.374 and 0.390 on private. My last five submissions were versions of my own retrieval system. They scored between 0.436 and 0.443, the five highest private scores in my history. I selected the fourth highest. The best unselected version, SYSV3 v11, scored 0.470 public and 0.443 private.

![Public and private MRR across the 57 submissions, with a closer view of the top right](../figures/all-submissions.png)

[All 57 scored attempts](../data/submissions.csv) · [Resolved configuration](../reference/v13c_settings.json) · [Notebook and module digests](../reference/source_manifest.json)
