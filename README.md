# DT-CATGARD: digital-twin-assisted detection and response for SDN

Code of the DT-CATGARD experiments. It contains the testbed (Mininet 2.3.0, Open vSwitch 3.3.9, Ryu 4.34 with OpenFlow 1.3), the telemetry collector and the digital twin of the network state, the temporal graph detector and its baselines, the risk model, the response module (Level-1 templates, Greedy blocking and NSGA-II policy synthesis verified in the twin), and the scripts that evaluated them. It accompanies a manuscript under review; its reference will be added when it is published.

## Branches

- `main` holds the code of the detection experiments on the main and scaled series (DT-CATGARD, baselines, ablations and controls), of the response experiments on recorded twin states, of the live and paired response series, and of the test on fresh runs. The files under `src/` are byte-identical to the code frozen before the single opening of the fresh-run test, and their SHA-256 values match `results/article/freeze/manifest.json` (81 of 81).
- `closed-loop-series-1` and `closed-loop-series-2` hold the code of the two closed-loop series, in which the detector itself decided, installed and removed the policies. Series 2 differs from series 1 by an accelerated twin in the response module.

## Layout

- `src/dt_catgard/` is the Python package with the command-line interface `dtcg` (data sets, training, evaluation, response benchmarks, replay of the decision loop on recorded runs). `src/dt_catgard/article/` holds the evaluation of the fresh-run test.
- `stand/` holds the testbed, with topologies, background traffic and attack scenarios in `stand/mininet/`, the Ryu application in `stand/ryu_app/`, and the run, responder and evaluation scripts in `stand/scripts/`.
- `scripts/` holds the scripts of the fresh-run test (data set build, power calculation, freeze, single opening, report).
- `configs/` holds the configurations, and `tests/` the unit tests.

## Installation and use

The package needs Python 3.9 or later.

    python -m venv .venv && . .venv/bin/activate
    pip install -e ".[dev,stand]"
    dtcg --help
    pytest

A testbed run also needs Mininet 2.3.0, Open vSwitch 3.3.9 with the kernel datapath, Ryu 4.34 in its own environment (`DTCG_RYU`) and root rights. One run is started from the repository root with

    sudo -E stand/scripts/run_stand.sh --name r01 --seed 1 --duration 1200

The script starts the collector, the Ryu application and the scenario, checks the recording and builds the data set of the run; its header lists the options. `dtcg build-dataset --runs-dir <directory of the runs>` builds the data set of a series, and the other `dtcg` commands train, evaluate and replay the models on it with the configurations in `configs/`.

## Data

The data sets of the main and scaled series and of the three sets recorded later for independent testing (fresh runs, repeats and stress runs) are openly available in Zenodo at https://doi.org/10.5281/zenodo.25326946 under the CC BY 4.0 license. The README of the record describes the format, the splits and the quality checks.

## Notes on this release

- Run records and trained models are not included because of their size.
- The fresh runs come from later live series of the testbed. The code that recorded them, including the attack episodes that stop and return in the stress set, is not included; the fresh-run test works on the recorded data sets, which are in the Zenodo record.
- Without testbed records, 317 tests pass and 3 are skipped. Three tests were adapted to this release. One no longer expects the testbed notes (`stand/README.md`), which are not included, and two stubs of the response tests accept a keyword argument that the candidate generator received before the freeze.
- In three configurations of the parameter study of the response module, the first comment line was shortened.
- Some comments and messages are in Russian, and some refer to internal notes (ЗАПУСК.md, docs/, stand/README.md) that are not part of this release.

## License

MIT, see `LICENSE`.
