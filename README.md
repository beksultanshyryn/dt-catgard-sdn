# DT-CATGARD: closed-loop series 2

Code of closed-loop series 2 of the DT-CATGARD experiments. In this series the detector decided from the network state alone, installed its policies through the controller's REST interface, removed them by hysteresis and checked the rollback; each seed was run once with installation and once with the same loop without sending policies. Series 2 repeats the seeds of series 1 with an accelerated twin in the response module (src/dt_catgard/response/stand_context.py).

The loop is `src/dt_catgard/pipeline/closed_loop.py`, run by `stand/scripts/closed_loop.py`; `stand/scripts/closed_loop_eval.py` evaluates the paired runs. The rest of the experiments, the installation and the use are described on branch `main`.

Run records, data sets and trained models are not included. Without testbed records the unit tests pass. One of them no longer expects the testbed notes (`stand/README.md`), which are not included, and in three configurations of the parameter study of the response module the first comment line was shortened. Some comments and messages are in Russian, and some refer to internal notes (ЗАПУСК.md, stand/README.md) that are not part of this release.

The code is under the MIT license (`LICENSE`).
