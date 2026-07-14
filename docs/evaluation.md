# Evaluation

The evaluation harness answers the question the whole project rests on: **does a policy beat the
baselines on cost per successful task, and how far is it from the oracle?** It compares the router
against the SPEC §22 baselines (always-cheapest, always-strongest, random, prompt-length threshold,
task rules) and the oracle upper bound, on a dataset with a ground-truth per-model outcome matrix.

> **Synthetic-fixture caveat.** The committed dataset (`benchmarks/eval_fixture.jsonl`) is
> *synthetic*: each case's per-model success labels are generated from a competence table, not
> measured from real models. It exercises the harness machinery and demonstrates the routing
> behavior; it is **not** a claim about any real model's quality. Real labels need graders and live
> model calls (the LiteLLM adapter and grader work are on the roadmap).

## Run it

```bash
uv run python scripts/gen_eval_fixture.py    # (re)generate the deterministic fixture
tokenrouter evaluate benchmarks/eval_fixture.jsonl \
    --models configs/models.example.yaml \
    --rules configs/policies.example.yaml \
    --priors configs/priors.example.yaml \
    --replay
```

Sample output:

```text
policy                  success%    $/success     total$   escal%     regret
----------------------------------------------------------------------------
always_cheapest            40.0%     0.000146    0.00233     0.0%  -0.002523
always_strongest           97.5%     0.022453    0.87565     0.0%   0.019784
random                     77.5%     0.009212    0.28556     0.0%   0.006543
prompt_length              82.5%     0.015752    0.51982     0.0%   0.013084
router                    100.0%     0.005015    0.20060    20.0%   0.002347
oracle                    100.0%     0.002668    0.10673     0.0%   0.000000
task_rules                 60.0%     0.007905    0.18973     0.0%   0.005237

Replay (router learning from realized outcomes):
  cold pass  success=97.5%  total=$0.24539  $/success=0.006292
  warm pass  success=97.5%  total=$0.22501  $/success=0.005770
```

## How to read it

- **Cost per successful task is the headline** (SPEC §11, §23), but read it *with* the success rate.
  A policy can score a low `$/success` by only succeeding on cheap easy tasks and giving up on the
  rest — note `always_cheapest` above: 40% success and a `$/success` *below the oracle* (negative
  regret). That is exactly why SPEC §22 mandates a Pareto view over one aggregate number.
- **The router is the only deployable policy that matches the oracle's success rate** (100%), at
  roughly a quarter of always-strongest's total cost. It is dominated only by the oracle, which is an
  analytical upper bound, not a deployable policy. That gap (its `regret`) is the room a learned
  predictor (v0.2b) has to close.
- **Replay shows the feedback loop working.** The warm pass — after the router has recorded the cold
  pass's outcomes — completes at lower total cost for the same success rate, because per-(model,
  family) estimates have moved toward reality.

## Dataset format

One `EvalCase` per JSONL line: a canonical request plus `model_success` (the ground-truth outcome of
*every* candidate model) and optional `model_quality`. The complete outcome matrix is what lets the
harness compute the oracle and every baseline offline, with no network.

## Metrics (offline-computable subset)

`cost_per_successful_task`, `success_rate`, `total_cost_usd`, `regret_vs_oracle`, `escalation_rate`,
and `route_entropy`. Calibration (ECE/Brier) and reliability families arrive with later phases (see
[roadmap](roadmap.md)).
