# Verified Experience Reuse for Efficient Closed-Loop Robotic Agents

**验证经验驱动的机器人智能体：闭环恢复与高效决策**

When a language-generated robot program fails, repeated model replanning can be expensive even when a previously verified recovery is sufficient. This project studies a bounded execution loop that verifies physical effects, reuses admitted recovery experience, and falls back to the model when the recovery does not satisfy the current state.

## Technical contribution

- **Execution contracts:** validate grasp/place arguments and enforce action, round and model-call budgets. Record requests, actual dispatches, rejections and physical effects separately.
- **Verified experience reuse:** admit successful learning traces into a frozen library; ground the pending intent against the current object state; verify the outcome again. A failed reuse returns control to the language model.
- **Controlled cost evaluation:** pair initial simulator states, freeze the library and controller, and retain every failure. Model calls and physical robot actions are separate quantities.

```mermaid
flowchart LR
  A[Language instruction] --> B[Code-as-Policies plan]
  B --> C[Contract-checked execution]
  C --> D{Physical postconditions}
  D -->|pass| E[Complete]
  D -->|fail| F[Ground verified recovery]
  F --> G{Verify current state}
  G -->|fail| B
  G -->|pass| E
```

## Results

Six fixed task families, ten fresh layout seeds, natural execution plus three prespecified fault conditions, and two policies: **480 episodes / 240 paired conditions**.

| Condition | Feedback replanning | Verified experience |
|---|---:|---:|
| Natural success | 60/60 | 60/60 |
| Stress success | 174/180 | 178/180 |
| Stress model calls | 489 | 296 |
| Stress input tokens | 1,589,563 | 778,725 |

Model calls decrease **39.47%** in the stress conditions. This is an efficiency result on the declared tasks, not a general success-rate or real-robot claim. A 24-trace learning set produces one parameterized retry program with four signatures; it is not open-ended skill discovery. Observations are simulator object states. Asynchronous simulation can produce different trajectories despite matched starting states.

## Code and execution

Start with `src/recovery_harness.py`, then `src/experience.py`, `src/harness_optimized.py`, and the physical checker in `src/run_harness_case.py`.

```bash
python scripts/summarize_results.py
python -m pip install -r requirements.txt
cd src
python -m unittest test_experience test_optimization test_integrated -v
cd ..
python scripts/fetch_assets.py
# Copy service.example.json to service.json and configure your own inference server.
# Store its key in a local api_key.txt file; both paths are ignored by Git.
python scripts/run_confirmation.py --output runs/confirmation-v1   --service service.json --key-file api_key.txt --workers 4
```

Use Linux/Python 3.10 and a compatible self-hosted Qwen chat-completion endpoint. The execution harness checks robot contracts; it is not a general Python security sandbox. Run model-generated programs in an isolated environment without unrelated credentials. Robot assets and model weights are downloaded from their upstream distributors separately.

## Scope and negative findings

A program-repair candidate was evaluated on 192 development episodes but triggered zero repairs; it was not promoted. A 32-episode gripper-timing diagnostic improved repetition consistency while reducing task success; it was not merged. These observations motivated retaining the simpler verified-recovery loop.

The original Code as Policies planner, simulation and robot controller are credited in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md). See [release scope](docs/RELEASE.md).
