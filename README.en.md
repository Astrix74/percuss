# Percuss

[中文版](README.md)

Percuss studies how much a 12-lead ECG can tell us about the origin of a premature ventricular contraction (PVC). It generates labelled beats from ventricular and torso geometries, trains a neural network on simulated signals and evaluates its probability estimates on clinical recordings. **For research and education only. Do not use for diagnosis or treatment.**

## Run an offline example

Use Python 3.12 and [uv](https://docs.astral.sh/uv/) from the source root. The first sync installs dependencies. The example uses bundled weights and simulated signals. No clinical download, patient imaging, Node installation or model service is required.

```sh
uv sync --locked --python 3.12
uv run percuss locate src/percuss/viewer/simulated-outflow.csv --fs 2000
uv run percuss explore
uv run percuss quiz make --out runs/quiz
```

Open `report.html` and `explore.html` locally. The first file and `report.json` contain ECG samples, so keep them private. An input CSV needs columns I, II, III, aVR, aVL, aVF and V1 through V6. Supply its sampling rate in Hz. The interface and study records are in Chinese.

## What was measured

- 4,500 simulated patients provided 180,000 labelled PVCs. Five networks produce probabilities over 48 reference patches. The 84-person development split influenced simulation and training choices. The 80 people with both beat types provided calibration data.
- An additional 250 people came from the same single-centre outflow tract dataset. Both beat types were detected in 234 people. The model classified the side correctly in 35/52 left and 180/182 right cases. Accuracy was 91.9% and balanced accuracy was 83.1%. A fitted single-lead rule matched the count.
- For 202 people with detailed labels, the top site was correct in 74 cases. The calibrated candidate set covered 86% while listing 5.0 out of 11 sites on average. That percentage measures set coverage. It does not measure point accuracy.
- Clinical labels lack coordinates. Median simulated distance was 12.2982 mm, above the 12 mm target. The original study is complete. Further comparisons on these people are exploratory and improvements need fresh validation.

A [post-hoc comparison](docs/research/comparisons.md) on the same 234 people found balanced accuracy of 92.0% for an automated Yoshida index and 84.6% for a locally trained simulation-based SVM. These implementations differ from the papers in case selection and measurement. The original networks of other research groups were not evaluated.

## Reproduce and extend

See the [study record](study/README.md), [technical report](docs/report.md), [comparison protocols](docs/research/comparison-plan.md) and [run guide](docs/guides/run.md). The [architecture](docs/architecture.md) and [source index](docs/code-map.md) link to the implementation.

With permission to use the original [dataset](https://doi.org/10.6084/m9.figshare.c.4668086.v2), place the unmodified waveform archive and diagnosis spreadsheet in `data/otva/`. The first command checks published scores, reporting skipped comparisons when trained artifacts are absent. The second compares fixed thresholds from two papers on the same records. The SVM variant additionally needs the full simulation library.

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
