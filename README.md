# Learning near-optimal policies for weakly coupled Markov decision processes

Code for the numerical experiments of

> D. Goldsztajn and K. Avrachenkov, *Learning near-optimal policies for weakly coupled Markov decision processes*.

The experiments compare the policy proposed in the paper with the ID policy of Hong et al. (2025),
Zhang et al. (2026) and Wu et al. (2026), with known and with unknown problem data.

The code was written by Claude (Sonnet 5.5 and Opus 5.5) and checked by the authors.

## Contents

| File | Purpose |
|---|---|
| `wcmdp.py` | Problem data, samples and estimates, linear programs, fluid and admissible controls, simulator and gain estimation, and the ID policy. Each function cites the definition, equation or theorem of the paper that it implements. |
| `nbutils.py` | Helpers shared by the notebooks: random streams, plotting style and export of the plots to Tikz (pgfplots). |
| `resource_pooling.ipynb` | Resource-pooling instance (Section 5.1). |
| `multichain.ipynb` | Multichain instance (Section 5.2). |
| `periodic.ipynb` | Periodic instance (Section 5.3). |
| `example_7_3.ipynb` | Example 7.3 (Section 7.2): solutions of the linear program (34) and of the perturbed linear program (15) as the number of samples grows. |
| `environment.yml` | Conda environment with the required packages. |

Each notebook describes the problem instance, runs the experiments and saves the plots in the
folder `Tikz/`, which is created automatically. The figures of Section 5 of the paper use the
following files, and Figure 7 of Section 7.2 uses the output of `example_7_3.ipynb`.

| Figure | Tikz files |
|---|---|
| Figure 1 | `resource_pooling_experiment1.tikz` (left), `resource_pooling_experiment3.tikz` (right) |
| Figure 2 | `resource_pooling_experiment3_id.tikz` (left), `resource_pooling_gain_comparison.tikz` (right) |
| Figure 4 | `manufacturing_gain.tikz` (left), `manufacturing_unknown_data.tikz` (right) |
| Figure 6 | `periodic_gain.tikz` (left), `periodic_unknown_data.tikz` (right) |
| Figure 7 | `example_7_3_solutions.tikz` (coordinates of the solutions in panel (a); panels (b) to (d) are schematic) |

## Running the experiments

With [Anaconda](https://www.anaconda.com) or Miniconda installed, open a terminal (Anaconda Prompt
on Windows) in this folder and run

```
conda env create -f environment.yml
conda activate wcmdp
jupyter lab
```

Then open a notebook and run all its cells (*Run > Run All Cells*). The full runs take about
57 minutes (`resource_pooling.ipynb`), 50 minutes (`multichain.ipynb`), 11 minutes
(`periodic.ipynb`) and a few seconds (`example_7_3.ipynb`). Set `QUICK = True` in the first code
cell of one of the first three notebooks for a fast check with smaller grids.

To run a notebook without opening Jupyter and save its outputs in place:

```
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --inplace periodic.ipynb
```

## Reproducibility

Every random stream is derived from a global seed (`SEED = 31`, set in the first code cell of each
notebook) and a key that names its purpose, through `numpy.random.SeedSequence`. Hence each cell
gives the same numbers when it is run on its own, and every run gives the same results with the
same software versions. The results in the notebooks were obtained with Python 3.12.15,
numpy 2.5.4, scipy 1.18.1 and matplotlib 3.11.2; the versions are printed at the end of each
notebook.

## License

The code is released under the MIT License; see `LICENSE`.
