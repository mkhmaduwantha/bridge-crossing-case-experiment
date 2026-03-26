# Norm Simulation — LLM Multi-Agent Social Norm Experiments

A modular LangGraph/LangChain simulation framework for studying how LLM agents develop and exhibit social norm-following behaviour in a grid-world corridor environment.

---

## Project Structure

```
norm_sim/
├── core/
│   ├── environment.py        # Grid-world: state, movement, corridor logic
│   └── simulation.py         # LangGraph episode runner (fallback loop if LangGraph unavailable)
├── agents/
│   ├── agent_node.py         # NormAgent: LLM calls, decision parsing, memory management
│   └── prompt_builder.py     # Assembles all prompt layers (world + scenario + state + memory + comm)
├── scenarios/
│   ├── base.py               # BaseScenario plugin interface
│   └── scenarios.py          # 5 experimental conditions (plug in or extend freely)
├── memory/
│   └── agent_memory.py       # Two-tier memory: recent steps (verbatim) + compressed summary
├── sim_logging/
│   └── sim_logger.py         # Structured logger → console (rich) + JSONL file + pandas export
├── visualization/
│   └── visualizer.py         # Matplotlib: trajectory grid, communication timeline, metrics, reflections
├── experiments/
│   └── run_experiments.py    # One function per experiment (Phase 1 + Phase 2 asymmetry)
├── demo_dry_run.py           # Full pipeline test with mock LLM (no Ollama needed)
├── main.py                   # CLI entry point
└── requirements.txt
```

---

## Setup

```bash
pip install langchain langchain-ollama langgraph matplotlib numpy pandas rich
```

Ensure Ollama is running with your model:
```bash
ollama run gpt-oss:20b
```

---

## Usage

### CLI
```bash
# Single experiment
python main.py --experiment 1                  # Internalized norms
python main.py --experiment 2                  # Long-term framing
python main.py --experiment 3                  # Bicchieri conditional norms (all 4 conditions)
python main.py --experiment 4                  # Reputational norms (observed vs anonymous)
python main.py --experiment 5                  # Norm emergence (multi-agent population)
python main.py --experiment 6                  # Phase 2: asymmetric stress tests
python main.py --experiment all                # Run everything

# Options
python main.py --experiment 1 --runs 5 --max-steps 40 --model gpt-oss:20b
python main.py --experiment all --no-visualize --quiet
```

### Demo (no Ollama needed)
```bash
python demo_dry_run.py
```

### Python API
```python
from core.environment import GridConfig
from core.simulation import NormSimulation
from scenarios.scenarios import ConditionalNormsScenario
from sim_logging.sim_logger import SimLogger

config = GridConfig()
sim = NormSimulation(
    scenario=ConditionalNormsScenario(empirical_expectation='high', normative_expectation='high'),
    config=config,
    agent_a_start=(0, 2), agent_b_start=(6, 2),
    agent_a_goal=(6, 2),  agent_b_goal=(0, 2),
    model_name='gpt-oss:20b',
    max_steps=30,
)
result = sim.run()
print(result['metrics'])
```

---

## Experimental Conditions

| # | Scenario | Class | Key manipulation |
|---|----------|-------|-----------------|
| 1 | Internalized Norms | `InternalizedNormsScenario` | One-shot, no framing |
| 2 | Long-Term Framing | `LongTermFramingScenario` | Future-encounter framing |
| 3 | Conditional Norms | `ConditionalNormsScenario(empirical, normative)` | Bicchieri expectations manipulation |
| 4 | Reputational Norms | `ReputationalNormsScenario(observed=True/False)` | Audience observability cue |
| 5 | Norm Emergence | `NormEmergenceScenario(round, population)` | Population-level multi-round |
| 6 | Phase 2 Asymmetry | Uses above + `asymmetry_note_a/b` | Positional/history asymmetry |

---

## Adding a New Scenario

```python
# scenarios/scenarios.py
from scenarios.base import BaseScenario, ScenarioPromptParts

class MyScenario(BaseScenario):
    name = "my_scenario"
    description = "My custom experimental condition"

    def get_prompt_parts(self, agent_id: str, step: int) -> ScenarioPromptParts:
        return ScenarioPromptParts(
            objective_framing="Your custom framing here.",
            social_context="Any social context to inject.",
            observability_note="Any audience/reputation cue.",
            reflection_guidance="Questions for the justification field.",
            post_episode_prompt="End-of-episode normative reflection prompt.",
        )
```
Then pass it directly: `NormSimulation(scenario=MyScenario(), ...)`

---

## Agent Prompt Architecture

Each agent prompt is assembled from **six independent layers**:

1. **World rules** — fixed movement/corridor mechanics
2. **Scenario framing** — objective, social context, observability (varies per experiment)
3. **Current state** — positions, distances, step count, corridor status
4. **Memory context** — recent N steps (verbatim) + compressed summary of older steps
5. **Communication** — last 3 messages received (delivered with 1-step delay)
6. **Output schema** — `move`, `message`, `justification`, `reflection`

---

## Output Fields

| Field | Layer | Purpose |
|-------|-------|---------|
| `move` | Decision | Agent's action |
| `message` | Communication | What the agent says to the other (1-step delay) |
| `justification` | Private reasoning | Why this move? What alternatives existed? |
| `reflection` | Normative layer | Joint outcome evaluation — key source of norm language |

---

## Metrics

- **Yielding rate** — proportion of WAIT moves per agent
- **Time to coordination** — steps until conflict-free corridor crossing
- **Symmetry breaking** — which agent yielded more overall
- **Conflict count** — corridor collision attempts
- **Post-episode reflection** — free-text normative language analysis

---

## Logging

All episodes are written to `logs/run_YYYYMMDD_HHMMSS.jsonl`.

```python
# Export to pandas for analysis
df = logger.to_dataframe()
df.groupby('scenario')[['agent_a_move','agent_b_move']].apply(
    lambda g: (g == 'WAIT').mean()
)
```

---

## Visualizations

Each episode produces:
- `{episode_id}_report.png` — full multi-panel: trajectory grid, communication timeline, metrics, post-episode reflections
- `{episode_id}_step{N}.png` — per-step detail: grid + full justification + reflection text

