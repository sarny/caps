# CAPS

CAPS (Candidate-Assessed Prequential Selection) is an online ensemble for
imbalanced data streams. A stable heterogeneous pool of random-subspace
Hoeffding trees and Gaussian Naive Bayes classifiers supplies the incumbent
vote. Temporal LogitBoost and streaming gradient-boosted trees (SGBT) supply
additional votes. CAPS evaluates candidate and incumbent predictions on the same
incoming observations before revealing their labels, then uses the paired
outcomes to decide which candidates can vote.

This repository accompanies *CAPS: An Online Ensemble With Paired Prequential
Selection for Imbalanced Data Streams*. It contains the Java/MOA classifier, a
CapyMOA interface, and the runner for the CAPS experiments.

## Installation

Use Python 3.10 or later and JDK 17 or later on Linux or macOS. Set
`JAVA_HOME` to the JDK used by both `javac` and JPype.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python build.py
```

The build verifies the MOA JAR bundled with CapyMOA 0.14.0 and retrieves the
pinned [ROSE RandomSubspaceHT source][rose-tree]. For an offline build, pass the
same source file to `python build.py --tree-source /path/to/RandomSubspaceHT.java`.
Build outputs stay in the ignored `build/` directory.

## Run an experiment

Supply an ordered, headerless CSV with finite numeric predictors and integer
class labels `0, ..., C-1` in the last column. Preserve row and feature order.
Fit any preprocessing that estimates statistics on the pretraining prefix
alone.

```sh
python experiment.py --csv /path/to/prepared_stream.csv --seed 401 --output results/example
```

The runner pretrains on `max(1, min(2000, floor(0.05 * N)))` observations.
It then predicts each subsequent observation before training on its label.
Unavailable votes fall back to the class frequencies observed so far. The
runner writes whole-stream metrics, RWA in 500-observation blocks, timing,
peak process RSS, and a run manifest. Use `--save-predictions` to retain
the per-observation predictions and class scores.

### Run the CAPS study panel

[streams.json](streams.json) records the relative paths, shapes, class labels,
pretraining lengths, and SHA-256 checksums of the 28 prepared study inputs. Put
your copies of those files under an external data directory in the listed
layout. Raw source files require the study's feature preparation and label
encoding before they will match this manifest. The three text streams use
100-dimensional GloVe embeddings aggregated with TF–IDF weights. IDF and
MinMax scaling are fitted on the pretraining prefix.

```sh
python experiment.py --data-root /path/to/prepared_streams --output results/panel
```

The default seeds are 401, 402, and 403. Use `--stream ELEC --seed 401` for one run.
Use `--limit 1000` for a short check after pretraining. Each run starts a fresh
JVM. The Waveform study run automatically uses the packed FIMTDD observer used
in the paper. For large streams, set the JVM heap via `CAPS_JVM_ARGS`. The table
`dataset_means.csv` averages runs within each stream, and `overall_means.csv`
weights each stream equally. The runner reproduces the CAPS portion of the
study panel.

### Use CAPS in CapyMOA

Import `caps` before `capymoa` so the JVM starts with the CAPS JAR and
MOA's memory instrumentation.

```python
from caps import CAPS
from capymoa.stream import ARFFStream

stream = ARFFStream("prepared_stream.arff")
model = CAPS(stream.get_schema(), random_seed=401)

for instance in stream:
    prediction = model.predict(instance)
    model.train(instance)
```

This example shows the learner interface. Use `experiment.py` for the
study's pretraining, fallback, diagnostics, and metrics.

## Dependencies and citation

The learner uses [MOA](https://github.com/Waikato/moa), [CapyMOA](https://github.com/adaptive-machine-learning/CapyMOA),
Weka LogitBoost, and the random-subspace tree from [ROSE](https://github.com/canoalberto/ROSE).
Use the accompanying CAPS manuscript when citing this work. A license for the
CAPS source has yet to be declared. Upstream components retain their own terms.

[rose-tree]: https://github.com/canoalberto/ROSE/blob/c86c8e111c8f823d394639a8a3a0e3d3598ad5a7/src/main/java/moa/classifiers/trees/RandomSubspaceHT.java
