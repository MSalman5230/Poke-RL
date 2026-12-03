# Training guide

The full reference for training, evaluating and checking Poke-RL. For an overview, see the [README](../README.md). Results from each review cycle are in the [experiment log](EXPERIMENTS.md).

## Checkpoints and feature versions

`play` writes a complete public Showdown protocol log and a JSON result to `runtime_data/play/`. Generated files under `runtime_data/` are ignored by Git. A neural policy receives only its own player-visible state. An opponent's actual moveset, items, selected trio, and pending action are not inputs.

The source now uses **feature version 8**. The tested v6 policy requires the hash-verified frozen runtime `--legacy-runtime runtime_data/baselines/v6_3cc5468`; v7 weights require `--legacy-runtime runtime_data/baselines/v7_e3e2d8a`. Neither version is silently loaded into a different encoder. `runtime_data/v8_pilot_warm_start.pt` is a compatible migration for experiments, not a promoted policy. Its new disguise-order weights start at zero and need training.

**Training is paused.** The saved user instruction in `runtime_data/PAUSED_BY_USER.json` requires explicit permission to resume training; a general continuation does not suffice. `runtime_data/STOP` remains in place. The longer v7 run stopped at 1,259,684 cumulative decisions, update 36. Its checkpoint and optimizer state are preserved; do not resume that state into the v8 encoder.

The completed run is `runtime_data/ppo_v6_full/`. `latest.pt` is an inference checkpoint; `trainer_state.pt` also includes both optimizers, RNG streams, and the frozen opponent league. The candidate folder preserves the tested policy and its result separately. Training logs contain **training** win rates, which are not benchmark results.

## Human play options

The server binds to **0.0.0.0:8765** by default, so another computer on the same LAN can open **http://YOUR-PC-LAN-IP:8765/**. Use the IPv4 address shown by `ipconfig` for your connected Ethernet or Wi-Fi adapter. The browser connects to that same host automatically. To allow the port through Windows Firewall, run `.\tools\enable_human_play_lan.ps1` once in an **Administrator PowerShell**; it allows Node on TCP 8765 from the local subnet on Private networks. This guest-nickname server is intended for a trusted LAN. Use `--host 127.0.0.1` for access from this PC only.

By default the human-play launcher (`python -m champions_rl.human_play`) loads `runtime_data/ppo_v7_generalization/latest.pt`: **1,259,684 decisions, update 36**, using its hash-verified frozen v7 encoder. It is the latest trained policy, not a newly promoted champion. The bot uses the saved reference six, deterministic actions, and only its player-visible observation. Human play performs inference only and does not clear the training pause. `--sampled` enables stochastic actions; `--checkpoint PATH` selects a different checkpoint, with `--legacy-runtime PATH` when needed. `--port 8766` selects another port if the default is occupied; pass the same `-Port 8766` to the firewall helper when using LAN play.

For a fresh checkout, first run `tools/setup_human_play.ps1`. This downloads and builds the [official Showdown client](https://github.com/smogon/pokemon-showdown-client) at the pinned revision into `runtime_data/showdown_client`. The launcher copies the installed pinned simulator into `runtime_data/human_showdown`; it leaves the installed simulator and other Showdown checkouts unchanged. Battles and inference run locally; the client still loads some graphics and reference assets from Showdown's website. `runtime_data/human_play/server.log` contains connection diagnostics.

## Reproduce installation

Prerequisites: Windows, Node.js 22.18+ and `uv` on PATH. Run:

```powershell
.\tools\setup.ps1
```

The script creates this project's `.venv`, installs the pinned Python packages including CUDA 12.8 PyTorch, and installs/builds the pinned simulator. The installed configuration was checked with Python 3.12 and an RTX 4070 12 GB. PyTorch includes the required CUDA runtime; a separate system CUDA toolkit is not needed. The simulator and feature extraction run on the CPU; the network trains on the GPU.

All battles and training run offline after installation. The copied reference policy is self-contained in `opponents/autoplay_reference/`; the original `Poke-Champ-AutoPlay` checkout is not needed at runtime.

## Full training process

1. **Prepare facts and legal sets.** Already generated and included. Rebuild after deliberately changing the pinned format or simulator:

   ```powershell
   .\.venv\Scripts\python.exe -m champions_rl prepare
   ```

   `data/knowledge.json` contains the restricted species, legal learnsets, abilities, items, types, natures, and move properties. `data/sets.json` contains 2,189 simulator-validated example sets covering all 269 selectable species/forms in this snapshot. There are 366 forms including battle-only transformations, representing 231 National Dex numbers, and 511 learnable/forced moves. These are all **eligible facts**, not an exhaustive enumeration of every possible legal competitive set.

   The library includes 50 authored complete strategy templates. The v7 `diverse` generator selects usage-teammate compositions 60% of the time, the earlier mixed generator 20%, broad species coverage 10%, and usage-ranked teams 10%. It keeps complete sets intact, checks item/species constraints, and accounts for weather dependencies and team coverage. These are synthetic plausible teams, not recovered tournament rosters. Team identities ignore roster and move-slot permutations. Train/validation/test contain 128/64/128 disjoint compositions; `validation_competitive` adds 64 curated-mixture compositions. The separate `test_v7` manifest reserves 128 fresh teams for a future frozen candidate. Existing benchmark manifests survive `prepare`. Individual species and sets can overlap; held-out three-Pokemon cores are excluded from new training compositions.

2. **Collect demonstrations from several policies.** Each completed game is a durable shard. The current feature schema is v8. Its fingerprint covers the knowledge, set priors, encoder, public-state parser, and native damage implementation. Older encoded vectors are incompatible. Use the rebuilt `runtime_data/demos_v8` or collect fresh data:

   ```powershell
   .\.venv\Scripts\python.exe -m champions_rl collect --teacher balanced --games 1000 --seed 101 --output runtime_data\my_demos
   .\.venv\Scripts\python.exe -m champions_rl collect --teacher setup --games 1000 --seed 201 --output runtime_data\my_demos
   .\.venv\Scripts\python.exe -m champions_rl collect --teacher defensive --games 500 --seed 301 --output runtime_data\my_demos
   .\.venv\Scripts\python.exe -m champions_rl collect --teacher reference --games 100 --seed 401 --output runtime_data\my_demos
   ```

   The reference teacher uses the original scoring, opponent predictions, 32 seeded simulations, and prepared damage/speed preview cache. Its demonstrations use its saved six on both sides. Other teachers use diverse teams. Reference collection is much slower than the simple opponents; degraded fallback decisions are rejected, not silently counted as the original bot.

3. **Load domain knowledge and imitate.** The first phase learns species→types and move→properties in the embedding tables. Behavior cloning then learns legal actions from the demonstrations, giving reference examples 50% of the sampling mass when both expert and scripted data exist. Whole games are held out. Step zero is a candidate, and checkpoint selection uses the same 50/50 reference-versus-other weighting in validation. Per-teacher losses and agreement are reported. A better imitation score still requires paired battle validation before promotion:

   ```powershell
   .\.venv\Scripts\python.exe -m champions_rl pretrain --data runtime_data\my_demos --output runtime_data\my_bc.pt --steps 5000
   ```

4. **Improve through battles.** The v8 transformer has **629,949 parameters** (two layers, width 128, four attention heads), with policy, public-value, and semantic opponent-move/switch heads. A separate **435,369-parameter critic** sees both actual teams only during training. Its weights and private inputs are excluded from deployed policy checkpoints. PPO uses legal-action masking, undiscounted match rewards, GAE, and entropy regularization. Use the parallel trainer:

   ```powershell
   .\.venv\Scripts\python.exe -m champions_rl train-fast --initial runtime_data\my_bc.pt --steps 2000000 --workers 16 --envs 256 --horizon 16 --rollout-decisions 32768 --batch-size 512 --learning-rate 0.00003 --output runtime_data\my_run
   ```

   The central learner batches neural decisions from parallel CPU battle workers. It freezes policy weights while accumulating at least 32,768 decisions per update (configurable with `--rollout-decisions`; the final requested batch may be smaller). Defaults are 10% current-policy self-play, 10% snapshots, and 80% scripted opponents. Sampling shifts toward difficult scripted styles while retaining coverage. The league keeps the imitation anchor, difficult older opponents, and four recent snapshots rather than only the latest 12. These difficulty estimates come from training matches, not an independent strength ranking.

   The current recipe uses the public value head for PPO advantages by default. The private critic trains separately at learning rate `1e-4` for two passes, using bootstrapped targets. Logs include both heads' pre-update explained variance on completed-game returns. Private training loss alone does not justify switching the baseline. Training-only identity dropout masks 25% of species/move/item/ability identities consistently within each observation; PPO records retain the exact masked input used to sample the action and old probability. Inference uses all available identities.

   Current-policy self-play learns from **both players' decisions**, with separate observations, rewards, and advantage calculations for each seat. Waiting phases contribute value targets and rewards but no policy loss. `--steps` counts actual learning-player decisions, not games or waiting phases; the final rollout can round it up. A self-play win rate is not a strength metric and is not included in opponent win-rate summaries.

   Actor and critic have independent optimizers. Actor KL protection uses up to 4,096 representative positions; stopping the actor does not stop the critic from learning from every rollout record. Defaults are 512-position minibatches, four epochs, actor learning rate 3e-5 and critic learning rate 3e-4. Logs include unique sample coverage, completed epochs, and the triggering KL. Completed games supply terminal-result targets to the value heads; unfinished games retain bootstrap targets. GAE still supplies policy advantages.

   The fast script pool contains balanced, hyperoffense, setup_sweeper, attrition, pivot, and a small random fraction. Near-duplicate legacy styles remain available for old benchmarks. Repeat `--league-checkpoint PATH` to seed the league with compatible frozen policies. Every ten updates, a separate validation process runs 256 paired games per style and against the frozen starting policy, plus 256 saved-roster games. Numbered `critic_*.pt` files match numbered actor checkpoints. Queued evaluations survive trainer restarts and preserve interrupted reports.

   An optional separate `--reference-workers 1 --reference-weight 0.1` process plays the full original 32-trial bot using its saved roster. Its model is refreshed between complete games; fast workers never wait for these games. Completed games enter a bounded replay buffer and train a small additional [self-imitation learning loss (Oh et al., 2018)](https://proceedings.mlr.press/v80/oh18b.html), reinforcing the learner’s own actions whose returns exceed its value estimate. This is not expert teaching; it defaults off in the new training recipe. These delayed episodes are **off-policy** and never enter the fresh PPO ratio calculation. Truncated reference games do not supply Monte Carlo targets. `--reference-weight 0.1` controls this loss; `--reference-workers 0` disables new reference games. The number of reference games depends on their throughput, rather than being a fixed fraction of fast games. Their training wins are not an independent benchmark.

   In the fast pool, 15% of battles use the familiar saved roster against other styles or neural opponents. For the rest, 80% of team selections are freshly generated legal compositions and 20% come from the training manifest; exact held-out compositions and three designated team cores are excluded. `validation_cores` contains 72 teams around those cores. This exclusion applies prospectively: transferred older weights may have encountered similar cores previously. Species, moves, items, abilities, natures, and stat-point spreads vary through the legal set library described above. The earlier serial `train` command remains available for old experiments.

   `--heuristic-weight 2` optionally adds a fixed tactical logit prior and learns a residual policy around it. Both rollout action probabilities and PPO updates include the same prior, and checkpoints record its strength. This is an experimental hybrid variant, not a proven improvement over the pure neural policy.

   To stop cleanly, create the configured stop file. After explicit permission to resume, remove it and load a feature-compatible trainer state. The current v7 pause must not be cleared implicitly:

   ```powershell
   New-Item -ItemType File runtime_data\STOP
   Remove-Item -LiteralPath runtime_data\STOP
   .\.venv\Scripts\python.exe -m champions_rl train-fast --resume runtime_data\my_run\trainer_state.pt --steps 1000000 --workers 16 --envs 128 --output runtime_data\my_run
   ```

   New trainer states preserve weights, optimizer, RNG streams, and the frozen opponent league, then start fresh battles. Keep the output directory to reload its durable reference replay shards. In-progress games are not restored, so this is not a bit-for-bit continuation. Changing the worker count starts new worker RNG streams. Early experiment checkpoints predate league/RNG persistence and restart those components from the supplied seed. `--steps` on resume means **additional** decisions. A STOP file applies to all trainers using that path; use distinct `--stop-file` paths for separate runs. New models preserve public move order, actor identity, PP use, status progress, and effect ages. Feature-v2 weights remain archived and require their frozen implementation. New checkpoints and demonstration shards fingerprint the knowledge and set-prior snapshots. Writes flush data before atomic replacement to reduce loss after a restart.

   On Windows, parallel training and battle evaluation hold a [temporary system power request](https://learn.microsoft.com/en-us/windows/desktop/api/winbase/nf-winbase-setthreadexecutionstate) while running, then restore the calling thread's state. This prevents automatic idle sleep without changing the power plan or keeping the display on; explicit user sleep still works. New training phases report both wall time and system-awake time, since sleep can invalidate reference deadlines and distort throughput. Earlier phases did not measure awake time separately.

5. **Select using validation only.** Evaluate immutable numbered checkpoints; compare stochastic and deterministic play on validation before choosing deployment settings:

   ```powershell
   .\.venv\Scripts\python.exe -m champions_rl evaluate --checkpoint runtime_data\my_run\latest.pt --opponents balanced,hyperoffense,setup_sweeper,attrition,pivot --games 256 --workers 4 --deterministic --split validation --output runtime_data\my_validation
   ```

   Add `--deterministic` to use the highest-probability legal action. Each report records the setting, checkpoint hash, source hash, teams, seeds, and policy provenance. `evaluated_model.pt` freezes the exact evaluated weights. Do not use test results to repeatedly tune the model.

   Run at least 128 reference games separately. Repeat script evaluations with `--roster saved` to isolate skill on the deployment roster, and with `--split validation_cores` to test the excluded team cores. `--frozen-opponent frozen_NAME=PATH` adds a frozen model named in `--opponents`. Compare completed identical schedules with `tools/compare_evaluations.py --baseline FOLDER --candidate FOLDER --output FILE`; its bootstrap keeps both seats and all opponents within each seed block.

6. **Run the final frozen benchmark.** Once validation is good enough:

   ```powershell
   .\.venv\Scripts\python.exe -m champions_rl evaluate --checkpoint runtime_data\my_validation\evaluated_model.pt --opponents reference,balanced,hyperoffense,setup_sweeper,attrition,pivot --games 256 --workers 4 --deterministic --split test --seed 190731 --output runtime_data\final_test
   ```

   This suite includes the original reference and five distinct scripted styles. Against the original, both players use its saved six, so a counter-team does not manufacture an advantage. Seats alternate and matchup seeds are paired. Other styles use the held-out team manifest. Original-roster results generalize to that roster and matchup distribution; they do not prove superiority on every possible team.

   Parallel evaluation assigns disjoint game IDs to independent processes and sums game counts. Each pair holds the teams and engine seed fixed while swapping the policies, so the learner controls each team once. Checkpoint/source/data hashes must agree across workers. Public logs, per-game reference trial audits, and a snapshot of the evaluated implementation are retained alongside reports. Four evaluation processes and the reference bot's four probe workers per process suit a many-core CPU; use `--workers 1` on a smaller machine. This does not reduce the reference policy's 32 trials.

   Passing requires at least 200 reference games, at least 60% wins **and a 95% Wilson lower bound of at least 60%**, at least four other styles with 200 games and 55% wins each, no adapter errors or reference fallbacks, and at most 1% truncations. A 60/100 result does not pass this stricter uncertainty check. Errors remain in the denominator; time limits are truncations, not invented wins. The final report explicitly records whether each condition passed.

Test evaluation defaults to seed 190731; validation defaults to 92341. The reference mirror uses the same saved teams in both splits, so a new split name alone does not make those battles independent. When supplying custom seeds, reserve non-overlapping seed ranges for validation and test, and freeze the candidate before inspecting test results.

## Expert corrections and optional search

The resumable collector saves each completed game independently, including compressed raw public observations, and records failed strict-reference attempts separately. Repeating the same command skips completed shards. Full reference decisions retain all 32 simulations; unsupported varied-team preview states are recorded as errors and never become labels. `--teams train` varies the reference expert's own team as well as its opponent; `--teams cross` keeps the expert's own team fixed. `python -m champions_rl.reencode` rebuilds features from recorded public states and recomputes scripted labels after mechanics changes. It preserves reference expert labels and the outcomes of the original behavior trajectories.

```powershell
.\.venv\Scripts\python.exe -m champions_rl.expert_data --output runtime_data\my_demos --games 2048 --teacher mixture --teams train --workers 6 --seed 91001
.\.venv\Scripts\python.exe -m champions_rl.expert_data --output runtime_data\my_demos --games 128 --teacher reference --teams saved --workers 4 --seed 51001
.\.venv\Scripts\python.exe -m champions_rl.expert_data --output runtime_data\my_demos --games 96 --teacher reference --teams saved --workers 4 --seed 81001 --student runtime_data\my_bc.pt --beta 0.25
.\.venv\Scripts\python.exe -m champions_rl pretrain --data runtime_data\my_demos --initial runtime_data\my_bc.pt --output runtime_data\my_dagger.pt
```

The third command follows [DAgger’s dataset aggregation approach](https://proceedings.mlr.press/v15/ross11a.html): the expert labels the learner's current position; the learner normally acts, with a 25% expert-action mixture. Stored labels are the expert's preferred action, even when the learner chooses differently. `--opponents reference` visits positions against the full original opponent too. Metadata records disagreements and the student checkpoint hash.

For a specific observed failure, the collector also accepts a script name such as `--opponents balanced` and `--student-deterministic`. Aggregate separate data folders with `pretrain --data ORIGINAL_FOLDER CORRECTION_FOLDER`. Optional `--correction-mass 0.25` assigns 25% of training and validation weight to teacher labels on learner-visited states; the remaining mass is divided equally between original reference and other demonstrations. It defaults to zero, retaining the earlier teacher mixture. This is a candidate experiment: correcting one roster can reduce performance elsewhere, so evaluate both before promotion.

The saved-roster balanced-only correction experiment demonstrated that risk: 25% correction mass raised wins against balanced from 29/256 to 102/256, but reduced reference wins from 63/128 to 21/128. Its paired reference difference was -32.8 points (95% interval -41.4 to -24.2). That checkpoint was rejected and never fed into the main PPO run. The interrupted reference evaluation was recovered on its original schedule, retaining invalid attempts; it is validation evidence, not a clean test certification.

`play` defaults to deterministic actions; `--no-deterministic` samples the policy. Evaluation requires an explicit `--deterministic` for that mode. Compare both on identical seeds and teams, including `--split validation_competitive`.

```powershell
.\.venv\Scripts\python.exe -m champions_rl.value_audit --checkpoint runtime_data\my_run\latest.pt --critic-state runtime_data\my_run\trainer_state.pt --output runtime_data\value_audit --games 256
.\.venv\Scripts\python.exe -m champions_rl evaluate --checkpoint runtime_data\my_run\latest.pt --critic-state runtime_data\my_run\trainer_state.pt --opponents balanced --games 256 --workers 4 --deterministic --search --output runtime_data\search_validation
```

Search remains off by default. It considers the top three options, 16 sampled hidden worlds, two semantic-head replies per world, and one simulated turn. The private critic scores each hypothetical complete state; it never receives the opponent's actual hidden state. Candidate comparisons use common random seeds and a paired confidence margin across complete sampled worlds, with a correction for multiple candidates. Uncertain comparisons keep the policy's choice. This confidence check does not establish a win-rate improvement.

Mechanics hydration is adapted from the frozen reference into `simulator/hypothetical.cjs`; the original snapshot is unchanged. Unknown durations and hidden trios remain hypotheses; unsupported states fall back to the policy with recorded diagnostics. Use matching actor and critic snapshots, first audit held-out terminal-result prediction by turn, then compare search against the plain policy on the same battle schedule. Search teaching is blocked without a certificate for the exact actor/critic hashes showing a positive paired improvement over at least 256 games. No such certificate has been established. The earlier value audit showed weak early-game predictions, so additional search distillation is deferred.

The recovered paired baseline is in `benchmarks/2026-10-29-scripted-round-robin.json`: 1,792 games using the saved-roster mirror, no invalid final games. The reference ranked first, then defensive. This measures that matchup distribution and seed sensitivity, not a universal luck ceiling. Recovery preserved invalid attempts and reran the same interrupted seeds.

## Knowledge, features, and rewards

`data/feature_schema.json` lists every input. Entity features include species/type, known own stats, estimated enemy stats with knowledge flags, HP, status, boosts, PP, revealed moves/items/abilities, field conditions, and recent public move history. Candidate features include approximate damage, KO margin, accuracy, priority, recovery, setup, hazards, switches, Mega options, and preview coverage. Contextual Pokémon embeddings connect each candidate to its actor and selected team.

Unknown opponents use compatible complete-set hypotheses weighted by usage, conditioned on revealed moves/items/abilities. Revealing one status move retains plausible unrevealed attacks; unknown stats use invested spreads and natures. Native tactical queries enumerate damage rolls for hypothetical sets and expose KO, survival-risk, and effective-order hints. Ordinary random critical hits are omitted, multi-hit rolls are correlated approximations, and survival/order features are not complete joint-turn probabilities. Public ages and unknown effect durations remain estimates. The native simulator resolves the actual battle. The full legacy catalog is retained only inside the isolated reference adapter for compatibility; the learned model's vocabulary is the restricted Champions export.

The native calculator restores public hit counters, cumulative faint counts, boosts, and supported effects. Tests compare actual simulator move resolution for Disguise, Rage Fist, Substitute, survival items/abilities, and conditional moves. Unsupported estimates carry a reliability flag. Compatible move queries share prepared matchup state; mutable state is restored between rolls. Raw distributions are cached without HP only where mechanics permit, and Python recomputes HP-dependent KO/survival summaries. HP-sensitive moves, abilities/items, multi-hit effects, Mega forms, and revival history retain their required dependencies. A switch reliability flag remains false because entry effects are not a full switch simulation.

Rewards are +1 for winning, -1 for losing, and 0 for a draw, plus `0.15 × (next_potential - current_potential)`. Potential measures visible HP and remaining Pokémon advantage and is zero at true terminal states. With gamma=1 the shaping terms telescope, preserving the completed-match objective instead of rewarding damage farming or excessive switching. Time caps bootstrap the value estimate and stop GAE from crossing into a reset game.
