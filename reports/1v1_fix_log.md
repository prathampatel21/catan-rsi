---
qualia: writeup
---

# Sequential 1v1 pipeline fixes

## Hidden opponent resources

The original 614-feature observation included five bank-resource counts. In sampled 1v1 states, those counts and the acting player's own resource cards reconstructed the opponent's hidden resource composition exactly. [[claim:C-c071b764bcec]] The fix sets those five feature positions to zero, retains the 614-feature and 332-action dimensions, and rejects friendly-robber games because their legal mask can expose hidden victory points. The feature fingerprint now includes the redaction version, so pre-fix shards and checkpoints do not match the corrected schema.

The revised observation and legal mask passed targeted opponent-hand perturbations, and the frozen action mapping agreed with the simulator across a sampled trajectory. This is a targeted check, not proof that all possible side channels have been excluded. [[claim:C-af15a70cf3f4]] A separate ten-game corrected collector pilot produced 500 decisions and passed shard-schema, legal-label and bank-redaction checks. [[claim:C-089676d3d422]]

The first BC collection was stopped after it reported at least 1,200 completed games. [[claim:C-ffe46ede2b35]] Its shards and the original pilot are retained locally under `data/quarantine_unredacted/` and must not be used for training or committed. The complete originally reserved 8,000-seed range remains burned; a new collection uses fresh seeds.

## Unledgered schema setup

The original policy called Catanatron's feature-order helper on import, which created a setup game without an explicitly reserved seed. Earlier setup seeds cannot be recovered. [[claim:C-2948aa73d9a3]] The revised policy loads frozen schema metadata instead of constructing a setup game or random map at import. The schema was generated using separately reserved setup seeds and checked against the original feature and action hashes; the action ordering is unchanged. [[claim:C-d750a562501a]]

## Trainer safeguards

The original masked-loss function returned a nonfinite loss for a nonfinite legal logit. [[claim:C-64c7e97ca3d4]] It now rejects invalid masks, illegal targets and nonfinite legal logits or loss; the training loop also checks gradients, parameters and optimizer state, and preserves an atomic last-valid checkpoint. Deterministic unit checks passed for the loss and optimizer-state guards. [[claim:C-9ca26f2682a3]] Per-epoch training and held-out teacher-agreement metrics, their loss gap, learning rate, epoch time and throughput are streamed to a runtime table, and checkpoints are size-checked against the 50 MB limit. A full GPU training smoke test is still required.

## Training input loading

The full training run spent several minutes reading shards serially on the L4 host before reaching its first epoch. A small order-balanced read probe favored six-thread loading, and the ordered parallel loader reproduced the serial tensors and split counts on the real ten-game pilot. [[claim:C-466f3b47ff20]] [[claim:C-1bac3261955d]] The serial run was interrupted before training; its reserved torch seed remains burned. A new seed is used for the restarted run.

## DAgger label-query side effect

A ValueFunction teacher query advanced the live game's RNG in a sampled robber state. The BC phase uses the teacher as the actual actor, but a DAgger label query must not alter the champion's random stream. The recorder now restores the game RNG after a label-only query; a fresh real-state regression preserved the teacher label and actor choice as well as the RNG state. [[claim:C-d41aefdca28e]] No DAgger data has yet been generated.

## Checkpoint loading randomness

Constructing the network while loading a checkpoint originally advanced PyTorch's RNG even though the random initial weights were immediately replaced. The loader now constructs parameters on the meta device and assigns the checkpoint tensors directly. A targeted regression preserved the RNG state and reproduced the original model's outputs. [[claim:C-94b49883d95d]]

## One-on-one sealed plan

The original sealed manifest required four opponent specifications and rejected the requested two-opponent plan. It now accepts two or four opponent specifications while retaining disjoint seeds, balanced seats and the earlier one-on-one value-versus-alpha-beta reference arm; a mocked-seed regression passed, and no real final seeds or sealed games were generated. [[claim:C-4fa94bca66f5]] A separate launch command enforces the 10 AM Eastern opening, checks frozen artifact hashes, records individual game starts, and runs the four requested policy arms before the reference arm. Its mock integration test completed and finalized all five arms without allocating real final seeds. [[claim:C-cf242a0ad896]]

## Development evaluation runner

The evaluation journal provided seed reservation and statistical comparisons but exposed only a smoke-test command. A 1v1 development runner now uses the same journal to reserve disjoint arm seeds, claim games before execution, save results, and apply the one-sided independent-proportions test. Mocked integration tests cover successful completion and refusal to replay an interrupted game; a real-checkpoint smoke test is still required. [[claim:C-2d41b2ab085c]]

## Scope

This is a small neural policy trained from simulator decisions, not LLM post-training. The requested evaluation scope is 1v1 only. No four-player evaluation is planned for this run, and no training or sealed-evaluation result is claimed in this note.
