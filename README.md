# CASMI 2026, 19th place: a graph network that predicts a spectrum from a structure

Code and notes for my solution to the Kaggle competition [Enveda CASMI 2026 – Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra): given the mass spectra of an unknown molecule, return up to 25 candidate structures (metric: MRR@25). This page is the longer version of my Kaggle write-up. [What is in the repository](#what-is-in-this-repository) and how to run it are at the end.

## Acknowledgements

Thank you to Enveda and Kaggle for hosting CASMI 2026, and to the community for the open datasets and useful discussions. Structural chemistry is something I had almost completely forgotten since my uni years, so this was a good chance to look at it again through the prism of AI agents and an ML approach.

## How it works

In short, for every unknown molecule my system takes each known structure of the right mass and asks a question: if this were the answer, what would its spectrum look like? The structures whose predicted spectra fit the measured peaks go to the top of the candidates' "leaderboard".

The predicting part is done by graph networks. As an architectural choice they are "organically" close to the nature of the problem: a molecule already is a graph. Aside from that, my results showed that adding learnable activation curves inside them (Physical KAN, or PhysKAN) could slightly improve generalization.

## Setup

Every network was trained from scratch on the competition file and about 760,000 open library spectra. The final system uses no pretrained mass-spec or language model.

![How one query is answered](figures/fig1_pipeline.png)

Steps 2 to 4 are the models, the core of the pipeline: all three families read the molecule as a graph of atoms and bonds. Steps 1 and 5 are the method around them.

### 1. Search by mass

Initially, every structure within ±12 ppm of the neutral mass is a candidate, taken from PubChem (110M structures) and natural-product databases: usually several thousand, mostly isomers (the same atoms, wired differently). Fast models score them all and pass on up to 500.

- **Fast models.** A contrastive spectrum–structure model (83M parameters), an inverse model (95M) and a small forward model (2M) score the whole window.
- **Peaks as chemistry.** Another scorer describes each peak by what split off: the piece lost from the nearest heavier peak, one of about 300.

### 2. Predict the spectrum

The "forward" model takes a candidate and returns its spectrum. I tried many ways to "tokenize" the structure (the molecule as SMILES text, BPE-like pieces and some others), but too often they ended in "memorizing" structures instead of generalizing. The final choice was to read the molecule as a graph: atoms are nodes, bonds are edges.

Technically it is a GNN with a graph transformer on top. Each atom starts from its chemical features: element, charge, hydrogens, ring membership, hybridization. Five message-passing layers (GINE) let it collect information from its bonded neighbours, so it learns its local surroundings. Then six attention layers let every atom see every other atom, with a learned bias for the number of bonds between them (the Graphormer idea). The adduct and the collision energy enter as one extra token. One network has 20M parameters; the final system averages four.

![How the forward network reads one molecule](figures/fig5_model.png)

- **Peaks come from fragments.** Code cuts the candidate's bonds and lists up to 320 fragments, cheapest cuts first. Each can appear as one of 20 ion types (a hydrogen more or less, water lost, and so on), so every possible peak has an exact mass before the network runs. Then the network sets the heights: it basically describes each fragment by the atoms it keeps, the atoms it loses and the atoms at the cut, and four more attention layers let the fragments exchange information.
- **Trained to tell isomers apart.** Half of the loss fits the measured spectrum. The other half is a ranking loss with temperature 0.04: the true molecule against up to 15 decoys with the same formula or almost the same mass. A fine-tuning run is 5,000 steps of 16 queries × 16 candidates: 25 minutes on one RTX 5090.
- **Learnable activations (PhysKAN).** A Kolmogorov–Arnold network replaces fixed activation functions with small learned curves. I used the idea in three places where the input has a physical meaning: the activation on a message depends on the type of bond it travels along, one curve reads the cost of the cut, and seven read the fragment itself (mass, share of the molecule, atom counts). Every correction starts at zero, so training begins from the standard network. It is 700 parameters on top of 20 million, and each can be plotted.

![What the learnable curves look like after training](figures/fig4_curves.png)

The shapes above come from a 7M test model trained with the curves from the first step. The best of three such variants scored 0.299 on my 936 validation queries against 0.289 without curves. In the final 20M networks the curves were added after training and barely moved from zero: a matched pair came out even (+0.0003). I kept two such networks next to two standard ones for variety; the four score 0.441, the standard two 0.433. A 20M network trained with the curves from scratch is the experiment I did not get to. Both experiments are in [docs/experiment.md](docs/experiment.md#did-learning-the-curves-help).

### 3. Compare directly

The second family keeps the graph network and skips the predicted spectrum: measured peaks and the candidate's fragments attend to each other, and the network returns one number, how well this molecule explains this spectrum.

- Up to 96 measured peaks meet the candidate's 320 fragments. A tall peak that no fragment reaches counts against the candidate.
- It trains on groups of eight isomers and their eight spectra: each spectrum has to pick its molecule and each molecule its spectrum, so a molecule cannot win on looks alone.
- Five networks of 27M parameters; two of them first work out which sub-formulas each peak's mass allows.

### 4. Use related molecules

The third family (two networks) is the same graph network with a "hint": the measured spectra of up to three similar library molecules, aligned with the candidate atom by atom. The hint is worth 0.018 on the 936 validation queries and nothing on my two smaller validation sets.

### 5. Combine, and protect the first answer

By this step every candidate has a score from each model family, and every family has its own scale. So inside one query I bring the scores to a common scale and add them up, each family with its own weight. Two more things go on top. The first is spectral networking, an idea from the public notebooks: if two test spectra look alike, their molecules are probably relatives, so a candidate gets a bonus for resembling the best candidates of the "neighbour" query. The second is what the databases already know: a candidate listed in a natural-product database is a more likely answer, and, at a small weight, so is one that many databases, papers and patents mention (the popularity prior).

Tautomers count as one molecule, so I merge them. The top two swap only when at least five of six model families vote for it.

- **Scale.** Each score is centred on the query's top 50 candidates. The forward ensemble has the largest weight.
- **Rare peaks count more.** Each peak is weighted by how few of the query's other candidates predict it: +0.012 on the 936.
- **Library first.** A strong library match switches the forward and direct-comparison scores off for that query.
- **First place.** Moving the right answer from first to second costs 0.5 of MRR, so the swap needs at least five of six families in favour and none strongly against.

A full run takes about five hours on two T4 GPUs. The pipeline is described step by step in [docs/method.md](docs/method.md).

## What validation said, and what the leaderboard said

The validation is 1,365 molecules that no model saw in training: a main set of 936 and two smaller ones, 429 together. The final system scores 0.72 on the 936, 0.84–0.93 on the smaller sets and 0.41 on the hardest 232 of the 936, whose answers are in none of my natural-product databases. The leaderboard gave 0.46 public and 0.44 private: the hidden test seemed to behave like my hardest slice.

Change in MRR@25 at each step, on the 936 unless noted:

| What changed | Kind | Validation | Public | Private |
| --- | --- | ---: | ---: | ---: |
| Peaks described by what split off | model | +0.023 | +0.026 | +0.020 |
| First forward models | model | +0.106 | +0.048 | +0.069 |
| Fast models scan the whole PubChem window | method | +0.033 (hardest 232) | +0.008 | +0.013 |
| Second generation: graph forward model, direct comparison | model | +0.013 | 0.000 | −0.006 |
| Popularity prior at a small weight; also 320 fragments, related molecules, tautomer merging | method | +0.007 (prior +0.006) | +0.016 | +0.027 |
| Inverse model taught by the forward models | model | +0.002 | −0.012 | −0.002 |
| Wider candidate lists | method | 6 more answers kept, of 232 | −0.002 | −0.002 |

The public leaderboard, about 125 molecules, could not tell my last five versions apart: 0.457–0.471 public, 0.436–0.443 private.

The weak spot is molecules without nitrogen. They are 6% of the training molecules and 66% of the natural-product catalogue, and on the 936 the final system scores 0.48 on them against 0.72 overall.

## What did not work

- **Writing the molecule.** A spectrum-to-SMILES "machine translator" scored 0.48–0.60 on held-out molecules from the same source as the training data, 0.17–0.26 on the 936 and only about 0.25 on the leaderboard. I never managed to get past this: strong memorization, weak generalization, the same story as with the text inputs above. The 2nd-place solution shows that this route works with tens of millions of simulated spectra behind it. So the final system only searches and cannot find a molecule that is in no database; I think that is most of the gap to the top.
- **Distilling the forward models into an "inverse" one.** An inverse model goes the opposite way: it reads the spectrum and scores a structure directly, without predicting any peaks. The forward networks simulated spectra for about 400k natural products that have no measured ones, and the inverse model learned from them for four rounds. Alone it got better every round: its MRR among same-formula candidates on my validation went from 0.186 to 0.251. In the full system it added only 0.002, because its teacher was already in the ensemble.
- **A generator of natural-product-like molecules.** Assembled from pieces of known natural products, it reproduced 55% of never-seen ones exactly, within about 2,800 candidates each. Its molecules did not help the rankers and never reached a submission.

## The two final picks

There was a lot of useful stuff in the public notebooks. They were my way into the topic, and the open datasets, the habit of searching the whole mass window and spectral networking between test queries all went into my pipeline.

By the last week about 2,500 teams sat at 0.53–0.54 on the public leaderboard with those notebooks, and my own pipeline was at 0.46–0.47. A gap of 0.07 is hard to ignore, so I ran both lines: nine of my submissions were the best public notebook with my models on top, and each line got one final slot. I did not trust 0.537, and I did not dare to leave it out.

![Public vs private MRR@25 for all 57 scored submissions](figures/fig2_public_private.png)

On private the notebook line lost 0.15, and my own line 0.02–0.03. The nine notebook runs scored 0.37–0.39, whatever their public score. My last five own runs were my best five, 0.436–0.443. The one I picked is not the best of them: an older and simpler version scored 0.443.

## What is in this repository

| Folder | What it holds |
| --- | --- |
| [`casmi26/`](casmi26) | A clean, tested rewrite of the core: [fragment enumeration](casmi26/fragments.py), the [forward network](casmi26/models/forward.py) with the [PhysKAN curves](casmi26/models/curves.py), the [training loss](casmi26/models/objective.py), [peak scoring](casmi26/models/scoring.py) and the main [ranking rules](casmi26/ranking.py). Runs on a CPU. |
| [`docs/`](docs) | [The pipeline step by step](docs/method.md), [the experiments](docs/experiment.md) (fragment list, PhysKAN), [all paired comparisons](docs/comparisons.md) and an [interactive fragment explorer](docs/fragment-explorer.html). |
| [`data/`](data) | A public example, the archived ranks behind the tables, the learned curves and [all 57 scored submissions](data/submissions.csv). Sources and credits are in [data/README.md](data/README.md). |
| [`reference/`](reference) | The [final settings](reference/v13c_settings.json) and the hashes of the notebook modules. |
| [`scripts/`](scripts), [`tests/`](tests) | Figures, tables and unit tests. |

This is the core of the system, not all of it: the other model families, trained weights and search indexes are not in the repository, so the full leaderboard run cannot be repeated from it.

### Try it

Use Python 3.10 in a fresh environment and run from the repository root. Once the dependencies are installed, everything below works offline.

```sh
python -m pip install -r requirements.txt
python -m casmi26.coverage          # which measured peaks the fragment list can reach
python -m casmi26.results           # paired comparisons from the archived ranks
python -m unittest discover -s tests
```

With PyTorch (`python -m pip install -r requirements-model.txt`), `python -m casmi26.replay` recomputes the spectral similarities of the example below from saved model outputs.

### A case you can reproduce on a CPU

A peak that no fragment reaches cannot be predicted. In the molecule below the first 160 fragments reach one of its 64 measured peaks; fragments 245 to 273, all double cuts in one ring, reach 38 more, and the same weights then rank the right structure first. That is why the list is 320 long. On the 936 validation queries the longer list adds 0.020 to the forward ensemble alone and almost nothing to the full system.

![The model can only predict a peak that one of its fragments reaches](figures/fig3_fragments.png)

[The experiment and a counterexample](docs/experiment.md) · [Interactive figure](docs/fragment-explorer.html) (download and open locally)

## How it was built

Like many other teams, I used a multi-agent setup. What worked best for me: Gemini 4 Neon as a research assistant, and Claude Fable 5.2 as an easy-to-interpret and meticulous "foreman". My part was the general ideas, the research direction, and deciding what to trust.

## Credits and license

Thank you to the authors of the open Kaggle datasets and notebooks this work stands on: spectral libraries, structure tables, the offline RDKit build, and the open work on spectral networking and priors.

The software is under the [MIT license](LICENSE). The example molecule and spectrum come from [CASMI 2022 in the MIST-CF archive](https://doi.org/10.5281/zenodo.8151490) (Goldman et al.), used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); details are in [data/README.md](data/README.md).
