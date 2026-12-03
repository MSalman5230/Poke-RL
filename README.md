<h1 align="center">Poke-RL</h1>

<p align="center">
  <b>A reinforcement learning bot that plays Pokémon Champions singles battles.</b><br>
  Regulation M-C · Battle Stadium Singles · Trains offline on a local Pokémon Showdown simulator
</p>

<p align="center">
  <img alt="Rank: Master" src="https://img.shields.io/badge/rank-Master-8a2be2">
  <img alt="Elo: 1680" src="https://img.shields.io/badge/Elo-1680-1f6feb">
  <img alt="Win rate: 60%" src="https://img.shields.io/badge/win%20rate-60%25-2da44e">
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776ab">
  <img alt="PyTorch with CUDA 12.8" src="https://img.shields.io/badge/PyTorch-CUDA%2012.8-ee4c2c">
</p>

Poke-RL plays complete battles by itself. It reads the six-Pokémon team preview, picks three and a lead, then chooses moves, switches, replacements and Mega Evolution every turn. It sees only what a human player would see. It first learned by copying other bots, then improved by playing millions of decisions against scripted opponents and earlier versions of itself.

## Results

| Milestone | Result |
| --- | --- |
| Ranked play | **Master rank**, **1680 Elo**, **60% win rate** |
| Against the original search-based bot (independent test) | **255 of 256 wins (99.6%)** |
| Against five scripted play styles on unseen teams | 50% to 59% wins |
| Main training run | 2,001,783 decisions over 57 PPO updates |

The 255/256 result used the original bot's saved team on both sides. Against scripted styles on teams it hasn't seen, the bot wins about half to three-fifths of its games, so generalising to new teams is the main thing still being improved. See [Detailed results](#detailed-results) for the full tables.

## Features

- **Plays the whole battle**: team preview, lead choice, moves, switches, forced replacements and Mega Evolution.
- **Plays fair**: the policy only receives its own player-visible state. The opponent's hidden moves, items, chosen trio and next action are never inputs.
- **Knows the game**: species, types, moves, abilities and items become structured inputs and pretrained embeddings. The data covers 269 species and forms, 511 moves and 2,189 legal example sets.
- **Trains in parallel**: 16 CPU battle workers feed a single GPU learner.
- **Measures carefully**: paired seeds, swapped seats, held-out teams, confidence intervals and hash-verified checkpoints.
- **Lets you play it**: a local Pokémon Showdown server lets you challenge the bot in your browser.

## How it works

```mermaid
flowchart LR
    A[Game data<br>species, moves, items] --> B[Knowledge<br>pretraining]
    B --> C[Imitation<br>learning]
    C --> D[PPO training<br>vs scripts and past selves]
    D --> E[Validation<br>pick a checkpoint]
    E --> F[Frozen test<br>fresh seeds]
```

1. **Prepare the game facts.** Legal species, learnsets, abilities, items and move properties are exported from the pinned Showdown simulator, together with 2,189 simulator-validated sets and separate training, validation and test teams.
2. **Learn the basics by imitation.** The embeddings first learn facts such as which types each species has. Behaviour cloning then copies decisions from several teacher bots, including the original bot, which runs 32 simulations per decision.
3. **Improve through battles.** Masked PPO trains the policy against a league of opponents: 80% scripted play styles, 10% self-play and 10% frozen snapshots of earlier versions. A separate critic sees both teams during training only, and is never shipped with the policy.
4. **Select and test honestly.** Checkpoints are chosen on validation games only. The chosen policy is then frozen and tested once on fresh seeds.

**Reward:** +1 for a win, −1 for a loss and 0 for a draw, plus a small bonus for HP and Pokémon advantage that cancels out over a full game. The bot is rewarded for winning, not for farming damage.

### Model at a glance

| Part | Details |
| --- | --- |
| Policy | Transformer with 629,949 parameters (2 layers, width 128, 4 attention heads) |
| Output heads | Action policy, value estimate, and opponent move and switch prediction |
| Critic | 435,369 parameters. Sees both full teams; used during training only |
| Algorithm | PPO with legal-action masking, GAE and entropy regularisation |
| Tested hardware | Intel i9-13900K and NVIDIA RTX 4070 12 GB |

## Quick start

**Requirements:** Windows, Node.js 22.18+, [`uv`](https://docs.astral.sh/uv/) and an NVIDIA GPU. PyTorch includes the CUDA runtime, so you don't need to install the CUDA toolkit.

```powershell
.\tools\setup.ps1                                   # creates .venv, installs PyTorch and the simulator
.\.venv\Scripts\python.exe -m champions_rl status   # checks the installation
```

Everything runs offline after setup.

### Play against the bot

```powershell
.\tools\setup_human_play.ps1                          # first time only: builds the Showdown client
.\.venv\Scripts\python.exe -m champions_rl.human_play
```

1. Open **http://127.0.0.1:8765/**, click **Choose name** and enter any nickname.
2. In **Teambuilder**, choose **New team → Import/Export**, paste `runtime_data/human_play/example_team.txt` (or any legal six), and click **Form**. Set the format to **[Gen 9 Champions] BSS Reg M-C**.
3. Go to **Home → Find a user**, enter **RLChampion** and challenge it in the same format.
4. Pick three Pokémon with your lead first, and play. The bot accepts rematches. Press **Ctrl+C** in the terminal to stop it.

Champions uses stat points instead of EVs (32 per stat, 66 in total). The example team stores them in the `EVs:` lines, so keep those values when you import it. To play from another computer on your network, or to load a different checkpoint, see [Human play options](docs/TRAINING.md#human-play-options).

### Watch it battle a scripted opponent

```powershell
.\.venv\Scripts\python.exe -m champions_rl play --checkpoint runtime_data\candidates\v6_2m_review\policy.pt --legacy-runtime runtime_data\baselines\v6_3cc5468 --opponent balanced
```

The full battle log and result are saved in `runtime_data/play/`.

### Use the Gym environment

```python
from champions_rl.environment import ChampionsEnv
import numpy as np

with ChampionsEnv(opponent="balanced") as env:
    observation, info = env.reset(seed=42)
    while True:
        action = int(np.flatnonzero(info["action_mask"])[0])  # replace with your policy
        observation, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
```

## Train your own policy

```powershell
$py = ".\.venv\Scripts\python.exe"

# 1. Build game facts and legal sets (already included; rerun only after changing the format or simulator)
& $py -m champions_rl prepare

# 2. Collect demonstrations from teacher bots
& $py -m champions_rl collect --teacher balanced  --games 1000 --seed 101 --output runtime_data\my_demos
& $py -m champions_rl collect --teacher setup     --games 1000 --seed 201 --output runtime_data\my_demos
& $py -m champions_rl collect --teacher defensive --games 500  --seed 301 --output runtime_data\my_demos
& $py -m champions_rl collect --teacher reference --games 100  --seed 401 --output runtime_data\my_demos

# 3. Pretrain by imitation
& $py -m champions_rl pretrain --data runtime_data\my_demos --output runtime_data\my_bc.pt --steps 5000

# 4. Improve with parallel PPO
& $py -m champions_rl train-fast --initial runtime_data\my_bc.pt --steps 2000000 --workers 16 --envs 256 --horizon 16 --rollout-decisions 32768 --batch-size 512 --learning-rate 0.00003 --output runtime_data\my_run

# 5. Choose a checkpoint on validation games
& $py -m champions_rl evaluate --checkpoint runtime_data\my_run\latest.pt --opponents balanced,hyperoffense,setup_sweeper,attrition,pivot --games 256 --workers 4 --deterministic --split validation --output runtime_data\my_validation

# 6. Run the final frozen test once
& $py -m champions_rl evaluate --checkpoint runtime_data\my_validation\evaluated_model.pt --opponents reference,balanced,hyperoffense,setup_sweeper,attrition,pivot --games 256 --workers 4 --deterministic --split test --seed 190731 --output runtime_data\final_test
```

To stop training cleanly, create `runtime_data\STOP`. The [training guide](docs/TRAINING.md) explains every option, including resuming, expert corrections, search, the input features and the acceptance gate.

## Detailed results

### Independent test

The frozen v6 policy (2M decisions) on fresh seeds, with deterministic actions:

| Opponent | Wins / games | Win rate |
| --- | ---: | ---: |
| Original reference bot, saved team | 255 / 256 | 99.6% |
| Balanced, varied teams | 129 / 256 | 50.4% |
| Hyperoffense, varied teams | 139 / 256 | 54.3% |
| Setup sweeper, varied teams | 139 / 256 | 54.3% |
| Attrition, varied teams | 152 / 256 | 59.4% |
| Pivot, varied teams | 133 / 256 | 52.0% |

All 1,536 games completed without errors. Against the reference bot, the 95% lower confidence bound is 97.8%. The full acceptance gate also asks for 55% against at least four scripted styles, and only one style reached it, so the gate is not yet passed.

### Before and after PPO

Validation games for the imitation-only starting policy and the final PPO policy:

| Validation schedule | Imitation only | After PPO |
| --- | ---: | ---: |
| Original reference bot, saved team | 63 / 128 (49.2%) | 126 / 128 (98.4%) |
| Balanced script, saved team | 29 / 256 (11.3%) | 254 / 256 (99.2%) |
| Five scripts, broad team mix | 646 / 1,280 (50.5%) | 717 / 1,280 (56.0%) |
| Five scripts, competitive teams | 648 / 1,280 (50.6%) | 928 / 1,280 (72.5%) |
| Balanced script, held-out team cores | 110 / 256 (43.0%) | 140 / 256 (54.7%) |

The [experiment log](docs/EXPERIMENTS.md) has the v7 and v8 experiments, confidence intervals and training speed measurements. Raw reports are in [`benchmarks/`](benchmarks/).

## Project status

- **Current baseline:** the v6 policy, frozen at `runtime_data/candidates/v6_2m_review/policy.pt`.
- **In progress:** v7 and v8 experiments on move representation, Zoroark's Illusion and generalising to new teams.
- **Training is paused.** Resuming needs explicit permission from the owner, as recorded in `runtime_data/PAUSED_BY_USER.json`. A general request to continue is not enough, and `runtime_data/STOP` stays in place until then.
- **Known limits:** four of the five scripted styles stayed below 55% on varied teams. Search is off because it hasn't shown a measured gain. Training runs at about 339 decisions per second, short of the 1,000 target.

## Repository layout

| Path | Contents |
| --- | --- |
| `champions_rl/` | Environment, features, model, training, evaluation and command line |
| `data/` | Game knowledge, legal sets, feature schema and team splits |
| `simulator/` | Node.js bridge to the pinned Pokémon Showdown simulator |
| `opponents/` | Self-contained copy of the original reference bot |
| `benchmarks/` | Saved evaluation reports and experiment plans |
| `tools/` | Setup, auditing, benchmarking and migration scripts |
| `tests/` | Python and Node.js tests |
| `docs/` | [Training guide](docs/TRAINING.md) and [experiment log](docs/EXPERIMENTS.md) |

Run the tests with `.\.venv\Scripts\python.exe -m pytest -q`. They cover legality of every generated set and team, hidden-information separation, action masks, deterministic replay, reward shaping, parallel training, checkpointing and the acceptance gate.

## Scope and credits

- The engine is Pokémon Showdown's Champions mod, pinned at [`c0845f3`](https://github.com/smogon/pokemon-showdown/tree/c0845f33d381402dfcb18ce324c20a94f18af075/data/mods/champions), format `gen9championsbssregmc`. See the [official Regulation M-C announcement](https://champions-news.pokemon-home.com/en/page/816.html). Don't substitute generic Gen 9 OU or Scarlet/Violet Battle Stadium rules.
- Champions rules: level 50, bring six and pick three, one Mega Evolution, and stat points instead of EVs (66 in total, 32 per stat). Tera, Z-Moves and Dynamax are not enabled. Showdown stores stat points in the `evs` field, so they aren't ordinary 252-EV spreads.
- Offline battles have turn caps, but cartridge decision clocks and total time limits aren't simulated. Accuracy depends on the pinned mod.
- The original reference bot is copied into `opponents/autoplay_reference/`; `SOURCE_MANIFEST.json` lists its source files and hashes. No OCR or device code is used, and `tools/import_reference.py` refreshes the copy only when run explicitly.
- [Jaxcalibur](https://jaxcalibur.github.io/) inspired the entity transformer, battle history, opponent-action prediction, league training and evaluation approach. It targets a different format at a much larger scale. This project uses a CPU Showdown simulator with GPU learning and none of Jaxcalibur's code, simulator, search or weights. Beating Jaxcalibur has not been demonstrated.
