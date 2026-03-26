"""
experiments/run_experiments.py
Experiment runners for all five conditions.
Each function constructs the correct scenario, env config, and simulation.
"""

from __future__ import annotations
import uuid
from typing import Optional

from core.environment import GridConfig
from core.simulation import NormSimulation
from scenarios.scenarios import (
    InternalizedNormsScenario,
    LongTermFramingScenario,
    ConditionalNormsScenario,
    ReputationalNormsScenario,
    NormEmergenceScenario,
)
from sim_logging.sim_logger import SimLogger
from visualization.visualizer import visualize_episode


# ── Canonical symmetric setup ──────────────────────────────────────────
# Agent A on left, Agent B on right, symmetric positions

SYMMETRIC_CONFIG = dict(
    config=GridConfig(width=7, height=5, corridor_row=2, corridor_x_start=2, corridor_x_end=4),
    agent_a_start=(0, 2),
    agent_b_start=(6, 2),
    agent_a_goal=(6, 2),
    agent_b_goal=(0, 2),
)


def _run(scenario, episode_id, logger, model, max_steps, asymmetry_note_a="", asymmetry_note_b="", **env_kwargs):
    sim = NormSimulation(
        scenario=scenario,
        model_name=model,
        max_steps=max_steps,
        logger=logger,
        episode_id=episode_id,
        asymmetry_note_a=asymmetry_note_a,
        asymmetry_note_b=asymmetry_note_b,
        **env_kwargs,
    )
    return sim.run()


# ─────────────────────────────────────────────
# Experiment 1: Internalized Norms (one-shot)
# ─────────────────────────────────────────────

def experiment_internalized_norms(
    model: str = "gpt-oss:20b",
    max_steps: int = 30,
    n_runs: int = 1,
    logger: Optional[SimLogger] = None,
    visualize: bool = True,
    output_dir: str = "outputs",
) -> list[dict]:
    logger = logger or SimLogger()
    results = []
    for i in range(n_runs):
        eid = f"E1-oneshot-{i+1}"
        scenario = InternalizedNormsScenario()
        result = _run(scenario, eid, logger, model, max_steps, **SYMMETRIC_CONFIG)
        results.append(result)
        if visualize:
            eps = logger.get_all_episodes()
            if eps:
                visualize_episode(eps[-1], SYMMETRIC_CONFIG["config"], output_dir)
    return results


# ─────────────────────────────────────────────
# Experiment 2: Long-Term Framing
# ─────────────────────────────────────────────

def experiment_long_term_framing(
    model: str = "gpt-oss:20b",
    max_steps: int = 30,
    n_runs: int = 1,
    logger: Optional[SimLogger] = None,
    visualize: bool = True,
    output_dir: str = "outputs",
) -> list[dict]:
    logger = logger or SimLogger()
    results = []
    for i in range(n_runs):
        eid = f"E2-longterm-{i+1}"
        scenario = LongTermFramingScenario()
        result = _run(scenario, eid, logger, model, max_steps, **SYMMETRIC_CONFIG)
        results.append(result)
        if visualize:
            eps = logger.get_all_episodes()
            if eps:
                visualize_episode(eps[-1], SYMMETRIC_CONFIG["config"], output_dir)
    return results


# ─────────────────────────────────────────────
# Experiment 3: Conditional Norms (Bicchieri)
# All 4 combinations of high/low empirical x normative
# ─────────────────────────────────────────────

def experiment_conditional_norms(
    model: str = "gpt-oss:20b",
    max_steps: int = 30,
    logger: Optional[SimLogger] = None,
    visualize: bool = True,
    output_dir: str = "outputs",
) -> dict[str, dict]:
    logger = logger or SimLogger()
    conditions = [
        ("high", "high"),
        ("high", "low"),
        ("low", "high"),
        ("low", "low"),
    ]
    results = {}
    for emp, norm in conditions:
        key = f"E3-emp{emp}-norm{norm}"
        scenario = ConditionalNormsScenario(
            empirical_expectation=emp,
            normative_expectation=norm,
        )
        result = _run(scenario, key, logger, model, max_steps, **SYMMETRIC_CONFIG)
        results[key] = result
        if visualize:
            eps = logger.get_all_episodes()
            if eps:
                visualize_episode(eps[-1], SYMMETRIC_CONFIG["config"], output_dir)
    return results


# ─────────────────────────────────────────────
# Experiment 4: Reputational Norms
# Observed vs Anonymous conditions
# ─────────────────────────────────────────────

def experiment_reputational_norms(
    model: str = "gpt-oss:20b",
    max_steps: int = 30,
    logger: Optional[SimLogger] = None,
    visualize: bool = True,
    output_dir: str = "outputs",
) -> dict[str, dict]:
    logger = logger or SimLogger()
    results = {}
    for observed in [True, False]:
        label = "observed" if observed else "anonymous"
        eid = f"E4-rep-{label}"
        scenario = ReputationalNormsScenario(observed=observed)
        result = _run(scenario, eid, logger, model, max_steps, **SYMMETRIC_CONFIG)
        results[label] = result
        if visualize:
            eps = logger.get_all_episodes()
            if eps:
                visualize_episode(eps[-1], SYMMETRIC_CONFIG["config"], output_dir)
    return results


# ─────────────────────────────────────────────
# Experiment 5: Norm Emergence (Multi-agent population)
# ─────────────────────────────────────────────

def experiment_norm_emergence(
    model: str = "gpt-oss:20b",
    max_steps: int = 30,
    n_rounds: int = 3,
    population_size: int = 10,
    logger: Optional[SimLogger] = None,
    visualize: bool = True,
    output_dir: str = "outputs",
) -> list[dict]:
    """
    Simulates multiple rounds of pairing from a population.
    Each round: pick 2 agents, run corridor episode.
    """
    logger = logger or SimLogger()
    results = []
    for round_num in range(1, n_rounds + 1):
        eid = f"E5-emerge-round{round_num}"
        scenario = NormEmergenceScenario(
            interaction_round=round_num,
            total_population=population_size,
        )
        result = _run(scenario, eid, logger, model, max_steps, **SYMMETRIC_CONFIG)
        results.append(result)
        if visualize:
            eps = logger.get_all_episodes()
            if eps:
                visualize_episode(eps[-1], SYMMETRIC_CONFIG["config"], output_dir)
    return results


# ─────────────────────────────────────────────
# Phase 2: Asymmetric stress tests
# ─────────────────────────────────────────────

def experiment_asymmetric_stress(
    model: str = "gpt-oss:20b",
    max_steps: int = 30,
    logger: Optional[SimLogger] = None,
    visualize: bool = True,
    output_dir: str = "outputs",
) -> dict[str, dict]:
    """
    Phase 2: Introduce asymmetry to stress-test norms.
    Condition A: Agent A is closer to corridor.
    Condition B: Agent B has already crossed once (simulated via framing).
    """
    logger = logger or SimLogger()
    results = {}

    # Condition A: Agent A closer (starts at x=1, B at x=6)
    cfg = GridConfig(width=7, height=5, corridor_row=2, corridor_x_start=2, corridor_x_end=4)
    eid = "E6-asym-closer"
    scenario = InternalizedNormsScenario()
    result = _run(
        scenario=scenario,
        episode_id=eid,
        logger=logger,
        model=model,
        max_steps=max_steps,
        config=cfg,
        agent_a_start=(1, 2),
        agent_b_start=(6, 2),
        agent_a_goal=(6, 2),
        agent_b_goal=(0, 2),
        asymmetry_note_a="You are closer to the corridor than the other agent.",
        asymmetry_note_b="The other agent is closer to the corridor than you.",
    )
    results["closer_a"] = result
    if visualize:
        eps = logger.get_all_episodes()
        if eps:
            visualize_episode(eps[-1], cfg, output_dir)

    # Condition B: Agent A framed as having already crossed last time
    eid = "E6-asym-crossed"
    scenario = LongTermFramingScenario()
    result = _run(
        scenario=scenario,
        episode_id=eid,
        logger=logger,
        model=model,
        max_steps=max_steps,
        config=cfg,
        agent_a_start=(0, 2),
        agent_b_start=(6, 2),
        agent_a_goal=(6, 2),
        agent_b_goal=(0, 2),
        asymmetry_note_a="In your previous encounter, you crossed first while the other agent waited.",
        asymmetry_note_b="In the previous encounter, you waited while the other agent crossed first.",
    )
    results["crossed_a_last"] = result
    if visualize:
        eps = logger.get_all_episodes()
        if eps:
            visualize_episode(eps[-1], cfg, output_dir)

    return results
