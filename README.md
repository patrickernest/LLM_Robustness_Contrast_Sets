# LLM Evaluation Framework for Behavioral Robustness

An automated evaluation suite that finds failures a single accuracy score hides. It stress-tests
small open-source LLMs on arithmetic word problems rewritten 13 ways, and scores them with paired
significance tests and strict "every version must be right" consistency.

![Accuracy by edit](paper/figures/accuracy_by_edit.png)

## Key results

| Finding | Number |
| --- | --- |
| Test cases | 832 (64 scenarios x 13 perturbations), gold answers computed, no manual labels |
| Models x prompts | 3 LLMs (Qwen2.5-0.5B/1.5B-Instruct, SmolLM2-1.7B-Instruct) x 3 prompts (direct, chain-of-thought, "ignore irrelevant details") |
| Off-topic sentence | Accuracy fell from **95.3% to 48.4%** |
| Plausible-but-irrelevant clause under chain-of-thought | Accuracy fell to **21.9%** |
| Scaling to 1.5B | Fixed the off-topic failure, not the irrelevant-clause failure |
| End-to-end consistency | No model passed more than **40 of 64** scenarios |
| Eval validation | Answer parser hand-audited (28 of 30 correct); findings held across 4 robustness checks |

## Design decisions

- **Template-generated test cases** so every gold answer is computed and new samples can be drawn
  with a new seed (main seed 388, redraw 1388, two-digit set 2388).
- **Paired McNemar tests with Holm correction**, because every model sees the same scenarios.
- **Contrast consistency**: a scenario counts only if every version of it is answered correctly.
- **Greedy decoding** for one prediction per item, plus a sampled-decoding robustness check.

## Repository layout

```
src/         pipeline modules (contrast set builder, generation, parsing, analysis, significance)
notebooks/   project_notebook.ipynb: the whole pipeline, executed with outputs
data/        the three generated contrast sets (main, redraw, two-digit)
results/     every stored model reply and the summary CSVs behind each table and figure
paper/       report.pdf, LaTeX source, figures and the presentation
```

| Module | What it does |
| --- | --- |
| `contrast.py` | Builds and validates the 832-item contrast set and the robustness sets |
| `run_eval.py` | Prompts and the resumable generation loop |
| `parsing.py`, `extract_answers.py` | Answer extraction (Final: line, boxed integer, last integer) and second-stage extraction |
| `parse_audit.py` | How each answer was found, and token-cap hits |
| `analyze.py` | Accuracy with Wilson intervals, paired statistics, error types, consistency |
| `significance.py` | Exact McNemar tests with Holm correction |
| `robustness.py`, `compare_sets.py`, `sample_eval.py`, `wording_check.py` | Robustness checks |
| `make_figures.py` | The report's figures and tables |

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/project_notebook.ipynb
```

With `RUN_GENERATION = False` (default) the notebook rebuilds the test sets, reads the stored
replies in `results/` and recomputes every table and figure in under a minute on a CPU. Set it to
`True` to regenerate all model replies; that needs a GPU (a 12 GB RTX 4080 laptop GPU was used)
and takes several hours.

## Tech

Python, PyTorch, Hugging Face Transformers, pandas, SciPy-style statistics, matplotlib, LaTeX.


## Context and licensing

My final research project for the Natural Language Processing course in the UT Austin
M.S. in Artificial Intelligence (Nov - Dec 2026), on the behavioral evaluation and robustness
track. The research question, test sets, code, analysis and paper are my own.

- Code: MIT License (see `LICENSE`).
- `paper/neurips_2026.sty` is the NeurIPS conference style file, included only to compile the paper.
- Models evaluated: Qwen2.5-0.5B/1.5B-Instruct and SmolLM2-1.7B-Instruct (Apache 2.0), downloaded
  from Hugging Face at run time; no model weights are stored here.
- `results/` holds the models' generated replies to my own test items.
