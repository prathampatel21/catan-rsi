---
qualia: writeup
---

# Sequential 1v1 policy run: preflight blocked

The requested run is limited to one-on-one Catan games; four-player evaluation is outside its scope.

On December 1, 2026, `git pull --ff-only origin llm-run` reported that the local branch was up to date at commit `24670d13ca741edd7b10c8fa6b4ba114d1c3cf33`. The pulled branch and workspace do not contain the requested `policy.collect`, `policy.train`, or `policy.quick_eval` modules. The existing untracked `policy/player.py` belongs to a different local implementation with 1,037 features and 377 actions, rather than the requested 614-feature, 332-action pipeline. [[claim:C-2abd823286db]]

Because the instructions require using the tested pipeline as-is, no substitute pipeline was created and no requested BC, DAgger, gate, or sealed-evaluation command was run. No seed range was reserved for this sequential run, no new data or checkpoint was produced, and no claim of policy improvement or bot strength is supported.

To resume this exact run, the tested 614-feature, 332-action `policy/player.py`, `policy/collect.py`, `policy/train.py`, and `policy/quick_eval.py` must be made available on `llm-run`, along with any required dependencies or compatible checkpoint/evaluation interface. Preserve the existing shared seed ledger and uncommitted local policy files when integrating them. The original hard compute cutoff and final-evaluation reserve remain in force.
