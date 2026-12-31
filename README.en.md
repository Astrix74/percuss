# Percuss

[中文版](README.md)

Percuss asks how well a neural network can tell, from a 12-lead ECG, where a premature ventricular contraction (PVC) starts. Given a recording that contains both PVCs and normal beats, it returns the probability that the origin is on the left side and a probability for each of 11 outflow tract sites. It does not need cardiac imaging. **For research and education only. Do not use for diagnosis or treatment.**

[English paper](https://github.com/Astrix74/percuss/releases/download/v0.1.0/percuss-en.pdf) · [中文论文](https://github.com/Astrix74/percuss/releases/download/v0.1.0/percuss-zh.pdf) · [Download v0.1.0](https://github.com/Astrix74/percuss/releases/tag/v0.1.0)

## Results

The networks are trained on real ECGs from 314 patients. One of the two groups of networks is first trained on simulated patients. Scores below are averages over five repeats of nested cross-validation on 234 patients, so every patient is scored by networks that never saw them. The prespecified comparator was a linear model trained in the same folds. The shipped weights were refitted on all 314 patients, and no further patients are available to test them.

| | Shipped procedure | Linear model | First-stage network |
|---|---:|---:|---:|
| Site log loss, lower is better (202 patients) | **1.673** | 1.736 | 1.782 |
| Top site is the true site (202 patients) | 80.0 | 73.8 | 74 |
| Candidate list contains the true site (202 patients) | 85.8% | 85.0% | 85.6% |
| Average length of the list | 4.3 | 4.4 | 5.0 |
| Left side correct (52 patients) | 42.4 | 42.2 | 35 |
| Right side correct (182 patients) | 178.2 | 177.6 | 180 |

Side calls use a threshold of 0.5. Counts in the first two columns are averages over five repeats. The first-stage network learned only from simulated patients and was calibrated on 80 real patients. It never trained on these 234 patients, so it is scored once.

- **Site probabilities are more accurate, by a small margin.** The difference in log loss is −0.063 (95% interval −0.116 to −0.011). When the linear model is also calibrated, the difference shrinks to −0.049 (−0.104 to 0.002) and is no longer conclusive.
- **We found no evidence that the network is better at telling left from right.** Both models are correct in about 220 patients. The network is at least 80% confident in about 204 patients and correct in about 197 of them.
- **Right-sided sites remain hard to separate.** Across all 202 patients, the top site is wrong about 60% of the time, so read the whole list. We found no evidence that the network separates these sites better than the linear model.

All patients come from one hospital and their labels had been used in earlier analyses, so this is not an independent validation. The [result page](docs/research/origin-network.md) lists every comparison and limitation. The interface and study records are in Chinese.

| Model | Trained on | Used by |
|---|---|---|
| origin-v5 | 314 real patients, with one group of networks first trained on simulated patients | `percuss locate` |
| layerspeed-v4 | 180,000 PVCs from 4,500 simulated patients, calibrated on 80 real patients | `percuss explore`, the text quiz and the 48-patch benchmark |

The layerspeed-v4 study fixed its model and rules first and then tested them on 250 patients who took no part in development. See the [first-stage report](docs/research/first-stage.md) and the [study record](study/README.md).

## Run an offline example

Use Python 3.12 and [uv](https://docs.astral.sh/uv/) from the source root. The first sync installs dependencies. The example uses bundled weights and simulated signals. No clinical download, patient imaging, Node installation or model service is required.

```sh
uv sync --locked --python 3.12
uv run percuss locate src/percuss/viewer/simulated-outflow.csv --fs 2000
uv run percuss explore
uv run percuss quiz make --out runs/quiz
```

Open `report.html` and `explore.html` locally. The first file and `report.json` contain ECG samples, so keep them private. An input CSV needs columns I, II, III, aVR, aVL, aVF and V1 through V6. Supply its sampling rate in Hz. The program stops with an explanation if it cannot find both a PVC and a normal beat.

## Reproduce and extend

The [paper](paper/README.md) has a Chinese and an English version typeset from the same published numbers.

See the [experiment plan](docs/research/origin-network-plan.md), [comparison protocols](docs/research/comparison-plan.md) and [run guide](docs/guides/run.md). The [architecture](docs/architecture.md) and [source index](docs/code-map.md) link to the implementation.

With permission to use the original [dataset](https://doi.org/10.6084/m9.figshare.c.4668086.v2), place the unmodified waveform archive and diagnosis spreadsheet in `data/otva/`. The first command checks the published scores of the layerspeed-v4 study, reporting skipped comparisons when trained artifacts are absent. The second compares fixed thresholds from two papers on the same records. The SVM variant additionally needs the full simulation library.

```sh
uv run python -m checks results
uv run python -m checks literature
```

For an independent submission, use the [file protocol](docs/guides/benchmark.md). Keep the key with the organizer. A predictor only receives `inputs.jsonl` and can use any language. The included example uses only the Python standard library. Use a new directory for each export.

```sh
uv run percuss bench export --task side --out runs/first/exam
python3 -I -S examples/bench_predict.py runs/first/exam/inputs.jsonl runs/first/answers.jsonl
uv run percuss bench evaluate --key runs/first/exam/private/key.json --predictions runs/first/answers.jsonl
```

Tasks cover left vs right, 11 vs 15 candidate sites on the same eligible cases, and 48 patches on simulations only. See the [scoring rules](docs/specs/benchmark.md) and [retrospective results](docs/research/bench-v2.md). Clinical recordings require authorized local handling.

To train a 48-patch model within the original five-fold experiment, implement the [Locator interface](src/percuss/bench/__init__.py) and follow the [model guide](docs/guides/add-a-model.md). Use a new model name after any implementation change. The [offline text quiz](docs/guides/llm-quiz.md) is a separate task. Do not send patient data to a model service without authorization.

## Attribution

See [CITATION.cff](CITATION.cff), [MIT license for code](LICENSE), [third-party notices](THIRD_PARTY.md) and [data provenance](docs/data.md). Downloaded records and per-person outputs are excluded from the distribution.
