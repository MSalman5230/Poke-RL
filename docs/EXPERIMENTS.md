# Experiment log

Detailed measurements from each review cycle, newest first. For a summary of the results, see the [README](../README.md). For commands and options, see the [training guide](TRAINING.md).

## V8 regression fixes and the next decision

The public parser now tracks uncertainty about the active opponent's identity separately from previously revealed abilities. A real Corviknight's earlier Pressure reveal no longer rules out a later Zoroark disguise. The simulator regression switches Corviknight out, brings in a disguised Zoroark, then verifies that the legal return to real Corviknight remains representable by the opponent-action head. Masked auxiliary targets raise an error; PPO logs policy, public-value, private-value, and opponent losses separately.

Preview features include the potential Illusion disguise target, and preview search keeps reserve orders that produce different disguises. Simulator tests verify `[Zoroark, Corviknight, Tyranitar]` versus `[Zoroark, Tyranitar, Corviknight]`. The migration copies compatible v7 weights explicitly, initializes the new inputs neutrally, and transfers no optimizer. Earlier demonstrations are rebuilt from their public observations; their original files remain intact. The small correction corpus holds out every fifth correction game in chronological order, with an explicit whole-game partition; the original datasets retain their historical hash split.

The agreed promotion targets are **at least 60% of decisive pairs won on both broad teams and held-out cores, at least 60% head-to-head against the strongest available frozen policy, and no saved-team regression**, with uncertainty reported. A decisive pair is a 2-0 sweep or a 0-2 loss. Reports retain 1-1 splits, draws, errors, and overall win rate; a split does not establish that team luck caused the result. The historical `acceptance` field still describes the older v6 gate and is not sufficient for v8 promotion.

Evaluation supports a different frozen implementation for each neural opponent:

```powershell
.\.venv\Scripts\python.exe -m champions_rl evaluate --checkpoint runtime_data\v8_pilot_warm_start.pt --opponents frozen_v6 --frozen-opponent frozen_v6=runtime_data/candidates/v6_2m_review/policy.pt --frozen-opponent-runtime frozen_v6=runtime_data/baselines/v6_3cc5468 --games 256 --workers 2 --deterministic --output runtime_data\v8_vs_v6
```

The saved-team reference regression is still under investigation. Frozen v6, v7 imitation, the v7 neural pilot, and the paused later policy all choose Gholdengo / Volcarona / Garchomp in the same order in that mirror preview. A changed preview choice does not explain the drop from 126/128 to 110/128. The correction collection therefore queries frozen v6 on positions from fresh losses by the v7 pilot against the strict reference bot. Its demonstrated teaching advantage applies to this saved-roster matchup. These are public-state teacher preferences, not counterfactual proofs that each alternative wins; value targets retain the actual learner outcomes.

The bounded collection completed 128 games, including 19 learner losses, with no invalid games in the resumed collection. It reviewed 160 positions and retained 15 teacher disagreements from 11 games: nine training decisions and six decisions in two held-out games. Ten disagreements were Garchomp choosing Earthquake where v6 preferred Outrage against Volcarona. This is a narrow retention dataset, not broad tactical coverage or 160 verified mistakes. An earlier reference timeout was rejected, and its 26 completed games were preserved during recovery.

`tools/correction_experiment.py` prepares a fixed-budget comparison without training by default. The review decisions, corpus limits, test results, and agreed targets are recorded in [the v8 protocol](../benchmarks/2026-10-30-v8-correction-protocol.json). The control retains the rebuilt original demonstrations; the treatment adds the new disagreement labels at 5% sampling mass. Both use the same v8 start, 400 imitation updates, seed, learning rate, batch size, and 25% identity dropout. Evaluation uses their final weights, avoiding different checkpoint-selection rules. The primary schedule contains 2,048 direct games (1,024 seat-swapped pairs); secondary schedules check broad teams, held-out cores, saved-roster mirrors, saved versus varied teams, the original reference, and the best completed v7 broad-validation checkpoint. Frozen v6 is reevaluated on the saved-team validation schedules as the retention anchor. That checkpoint is a practical comparison opponent, not a proven universal champion. No automatic promotion or prospective `test_v7` evaluation occurs.

Terminal search expansion, evidence-conditioned beliefs, human replay imitation, an independently trained exploiter, public-value representation gradients, dropout ablation, a larger model, and a 10M-decision run remain separate experiments. The current correction comparison changes none of them. Search has not earned teaching status, and approximate replay masks must not be represented as exact legality.

## V7 representation and generalization experiments

V7 encodes each move with its own PP, reveal probability, and mechanical attributes, then pools the set independently of arbitrary slot order. Conversion retains its meaningful first-slot flag. Opponent switch predictions score each destination Pokemon with battle context and public eligibility masks. The actor and critic now receive public hit counts, cumulative faints, last move, and Stockpile/Perish state; the critic additionally receives the simulator's private state during training.

The fixed 208-position representation audit found zero changed legal choices under equivalent move reorderings, versus 29 for the frozen v6 model. Maximum remapped probability error was below `6e-7`; opponent switch scores followed permuted destinations. Rage Fist and cumulative faint changes now alter critic inputs. These tests establish representation correctness, not stronger play by themselves.

The v7 dropout imitation candidate scored 734/1,280 on broad validation and 144/256 on held-out cores, versus v6's 717/1,280 and 140/256. Paired differences were +1.3 points (95% interval -2.6 to +5.3) and +1.6 (-5.5 to +8.6). The matched no-dropout candidate scored 721/1,280 and 144/256. Neither the migration nor dropout has yet shown a statistically established battle improvement. `benchmarks/2026-10-30-v7-experiment-protocol.json` records the two 262,144-decision mixture pilots and promotion criteria before their results. The prospective `test_v7` schedule, seed 290731, remains unused.

Both pilots completed eight updates: 262,322 decisions for the 75% scripted / 10% self-play / 15% historical control, and 262,244 for the 50% / 25% / 25% alternative. The same frozen schedules gave:

| Validation schedule | Frozen v6 | V7 control | V7 neural-heavy mixture |
| --- | ---: | ---: | ---: |
| Five scripts, broad teams | 717/1,280 | 697/1,280 | 746/1,280 |
| Balanced, held-out cores | 140/256 | 147/256 | 141/256 |
| Balanced, saved mirror | 254/256 | 254/256 | 253/256 |
| Balanced, saved team versus varied teams | 220/256 | 220/256 | 234/256 |
| Frozen v7 imitation opponent, broad teams | Not measured | 113/256 | 131/256 |

All games in this table completed without errors, fallbacks, or truncations. Relative to the control, the neural-heavy mixture gained 3.8 points on broad teams (paired 95% interval +0.3 to +7.3) and 7.0 against the frozen imitation policy (+1.6 to +12.5), while cores changed by -2.3 points (-8.2 to +3.5). These are exploratory, single-training-seed results; the runs shared hardware and are not an isolated equal-compute comparison. Neither candidate established gains over v6 on both primary schedules, so neither was promoted. That continuation was paused by the user at 1,259,684 cumulative decisions (update 36); its original plan remains in `benchmarks/2026-10-30-v7-stage2-protocol.json`. It is not running, and v8 development does not resume it.

The neural-heavy pilot subsequently won **110/128 reference validation games (85.9%)**, with a Wilson interval of 78.9% to 90.9% and no errors, fallbacks, or truncations. Every audited original-bot decision used 32 trials. This exceeds 60% on the validation schedule but trails v6's historical 126/128 result; it does not pass the full independent-test gate or establish preserved reference strength. V6 remains the default frozen baseline. Details are in `benchmarks/2026-10-30-v7-neural-reference-validation.json`.

On 256 held-out games, the neural-heavy pilot's public/private value explained variance was +0.181/+0.228; sampled play gave +0.172/+0.223 on a separate 256-game trajectory audit. The private head's paired advantage intervals still included zero in both modes. PPO therefore keeps public advantages, and search remains experimental. `tools/audit_value_calibration.py` resamples entire seed blocks when comparing heads. `tools/summarize_validation_families.py` reports descriptive weaknesses by opponent and learner/enemy team family without treating repeated turns or seeds as independent evidence.

The terminal preview-search experiment samples 16 public-compatible worlds and runs all top-three distinct trio/lead options to completion using the frozen policy on both sides. It uses no value head; a failed/capped continuation cancels the comparison. A paired margin is required to override the base choice. On the initial 32-game core trial it won 16 games, exactly matching the plain policy (paired difference interval -9.4 to +9.4 points), despite five overrides and 1,536 continuation games. It stays off, with no search labels added to training. The separate simulator-verified immediate-endgame diagnostic was solved in all three fixtures; this small result is not a battle-strength benchmark.

`python -m champions_rl.replays --input replay.json --output runtime_data/replays` imports offline `gen9championsbssregmc` protocol logs through the existing public-state parser. Ordinary spectator replays yield public evidence and observed action records, but lack full own sets and trustworthy legal masks for policy imitation. A SHA-bound `--companion` can supply independently captured decision frames and explicit complete teams. Only verified move-phase frames become imitation samples; unseen enemy choices remain unlabeled, and observed replies are targets only. Nothing is added to training automatically. Parser/importer fingerprints prevent reuse of stale imports. Beyond simulator-generated regression tests, an initial three-public-replay probe imported 45 observed-action records with zero parser errors, zero complete teams, and zero imitation samples. Its sources and hashes are in `benchmarks/2026-10-30-v7-human-replay-probe.json`; these records have not been used for training.

## Completed V6 run

The run in `runtime_data/ppo_v6_full` completed **2,001,783 policy decisions in 57 PPO updates**. Every update used 100% of the actor and critic samples for four epochs. The representative KL guard remained enabled; no update triggered it. Frozen paired validation ran every ten updates, and the final checkpoint received the same suite. These are observed outcomes, not an isolated causal ablation of each fix.

| Validation schedule | Starting imitation policy | Final PPO policy |
| --- | ---: | ---: |
| Original reference, saved roster | 63/128 (49.2%) | 126/128 (98.4%) |
| Balanced script, saved roster | 29/256 (11.3%) | 254/256 (99.2%) |
| Five scripts, broad team mix | 646/1,280 (50.5%) | 717/1,280 (56.0%) |
| Five scripts, competitive teams | 648/1,280 (50.6%) | 928/1,280 (72.5%) |
| Balanced script, excluded team cores | 110/256 (43.0%) | 140/256 (54.7%) |

The final evaluations above had no errors, fallbacks, or truncations. Paired bootstrap differences were +49.2 points against the reference, +5.5 on broad teams, +21.9 on competitive teams, and +11.7 on excluded cores. The corresponding 95% intervals were +43.0 to +55.5, +1.6 to +9.6, +17.2 to +26.7, and +4.3 to +19.1. Blocks retain both seats and all opponents. Repeated validation selected the candidate; it is not an independent test claim. Reference performance is specifically the saved-roster mirror, and broad-team generalization remains much weaker.

The final actor was frozen at `runtime_data/candidates/v6_2m_review/policy.pt` before independent testing. Its selection and new-seed test plan were committed in `9c30b11` and recorded in `benchmarks/2026-10-30-v6-candidate-selection.json`. At 1.41M decisions, deterministic play beat sampled play by 4.2 points on the competitive schedule (interval +1.2 to +7.3), so deterministic play was retained.

The independent test used seed 190731, disjoint from the validation schedule, with the frozen weights and action mode:

| Opponent | Wins / games | Win rate |
| --- | ---: | ---: |
| Original reference, saved roster | 255/256 | 99.6% |
| Balanced, varied teams | 129/256 | 50.4% |
| Hyperoffense, varied teams | 139/256 | 54.3% |
| Setup sweeper, varied teams | 139/256 | 54.3% |
| Attrition, varied teams | 152/256 | 59.4% |
| Pivot, varied teams | 133/256 | 52.0% |

The reference's 95% Wilson lower bound is 97.8%, passing the reference target. **The full acceptance gate failed** because four styles did not reach 55%. All 1,536 scheduled games completed with zero errors or fallbacks; one attrition game reached the turn cap and remains a draw in the denominator. All 2,484 audited reference decisions used 32 trials. The candidate remains marked `reference_target_met_generalization_gate_failed`; it was not promoted as a generally strong agent. The complete result and hashes are in `benchmarks/2026-10-30-v6-independent-test.json`. No policy changes were made after viewing this test; later model selection must use validation and reserve a fresh independent test.

Search remains disabled. The final 256-game value audit gave public/private explained variance of +0.127/-0.274 on unseen teams. Whole-game cross-fitted shrinkage reduced the private critic's overconfidence but left explained variance at -0.021; no transform was deployed. Audits default to deterministic play; `--no-deterministic` measures the sampled policy used in training. A separate sampled audit also failed to justify search. Low training loss does not establish reliable ranking of alternative continuations, and no search-distillation labels were added.

The rebuilt v6 demonstrations contain 13,337 decisions from 1,175 valid games, including 1,545 reference decisions. Varied expert own teams supplied 55 valid games; nine strict preview failures were excluded. Re-encoding corrected 36 scripted labels. Balanced held-out imitation loss improved from 2.462 at step zero to 1.453 at the selected step 201. Teacher agreement alone was never treated as battle promotion; the failed correction-overweighting experiment is described above.

The final training phase averaged 339 decisions per awake second with 16 CPU workers and four PPO epochs. Short earlier cold-cache probes measured 358/410/441 decisions/s with 12/16/24 workers and two epochs (about 407/s including full process time at the fastest setting). Those probes preceded the final faint-counter fix and ran without concurrent validation; they are not a controlled caching ablation. The **1,000 decisions/s target remains unmet**. Battle collection and feature preparation still dominate learning time.

Windows idle sleep interrupted two earlier reference decisions and inflated one rollout's wall time by about 45 minutes. Original attempts and event evidence remain in `benchmarks/2026-10-30-sleep-interruption.json`. Recovery reruns only invalid or missing scheduled games, preserving valid losses. Training/evaluation now hold temporary power requests; older wall timing is not relabeled as measured awake time. Full experiment provenance and limits are in `benchmarks/2026-10-29-v6-review.json`.

## Historical feature-v2 speed measurements

These archived results predate native tactical features and the private critic; they are not current throughput claims. Measured on 2026-10-29 with an i9-13900K and RTX 4070, using the same 512,833-parameter starting checkpoint. Each entry is the median of two sequential runs with different seeds; each run requests 20,000 decisions for 64 battles or 40,000 for 128 battles (rounded up to a complete rollout):

| Trainer | CPU workers | Fast battles | Background reference workers | Learning decisions/s |
| --- | ---: | ---: | ---: | ---: |
| Serial | 1 | 64 | 0 | 357 |
| Parallel | 1 | 64 | 0 | 477 |
| Parallel | 2 | 64 | 0 | 777 |
| Parallel | 4 | 64 | 0 | 1,097 |
| Parallel | 8 | 64 | 0 | 1,467 |
| Parallel | 8 | 128 | 1 | 1,675 |
| Parallel | 12 | 128 | 1 | 1,868 |
| Parallel | 16 | 128 | 1 | 2,025 |

Eight workers with 64 battles provide **4.1×** the serial training throughput, or **3.6×** when process startup and shutdown are included. The 16-worker / 128-battle configuration is the fastest tested, including a concurrent full reference opponent. These are short runs; throughput changes with battle lengths, retained snapshots, PPO early stopping, and other machine activity. Full results and provenance are saved in [64-battle measurements](../benchmarks/2026-10-29-workers64.json) and [128-battle measurements with reference games](../benchmarks/2026-10-29-workers128-reference.json).

A [longer integration run](../benchmarks/2026-10-29-sustained-reference.json) resumed from 160,070 fast-training decisions and added 204,211 in 96.14 seconds (about 2,124 decisions/s). It successfully retained 12 league snapshots after creating 18, and its two phases completed 17 full reference games with 161 audited 32-trial decisions, no fallbacks, and no errors. That legacy checkpoint remains archived at `runtime_data/parallel_reference_smoke/latest.pt`; continuing it requires its frozen feature-v2 implementation.

Speed is the improvement established here. A separate deterministic validation of that checkpoint ran 200 held-out games per style: damage 48.5%, balanced 49%, setup 51.5%, defensive 50%, stochastic 56%, with zero errors or truncations. The report is retained in `runtime_data/validation_parallel_fast/`. This does not establish the 60% original-bot target or superiority to Jaxcalibur. Reference training-game wins are not a substitute for an independent frozen evaluation.

Run one benchmark suite at a time, with other training/evaluation jobs stopped:

```powershell
.\.venv\Scripts\python.exe tools\benchmark_training.py --initial runtime_data\v8_pilot_warm_start.pt --output runtime_data\speed_check --steps 32768 --workers 12,16,24 --envs 256 --repeats 2
```

Each run starts a fresh process from the same weights. `report.json` records source/checkpoint hashes, seeds, hardware, training throughput, whole-process time, inference batch sizes, and rollout/optimization time. The output folder must be new so previous measurements cannot be mixed into a run. Add `--reference-workers 1` to measure concurrent original-bot work. Use an existing compatible checkpoint for `--initial` if the local experiment checkpoint is unavailable.

Parallel self-play supplies two learner trajectories; the serial trainer supplies one. Their default opponent mixtures differ, so this compares training systems, not identical battle trajectories or playing strength. `--workers` controls CPU processes; `--envs` is the total number of concurrent fast battles across those processes. Increasing workers indefinitely can reduce performance through smaller inference batches and contention. GPU learning remains centralized, and no CUDA toolkit reinstall is needed to change these settings.
