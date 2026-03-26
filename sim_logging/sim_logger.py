"""
sim_logging/sim_logger.py

Logs every LLM call with prompt_type label:
  chat_round_1 / chat_round_2 / chat_round_3 / decision / reflection / post_episode

Console: rich if available, plain fallback.
Files:
  prompts_<run>.log  — human-readable, every prompt+response
  run_<run>.jsonl    — machine-readable episode records
"""

from __future__ import annotations
import json, time, re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional
from datetime import datetime

try:
    from rich.console import Console
    _RICH = True
    console = Console()
except ImportError:
    _RICH = False
    console = None

def _p(msg: str):
    if _RICH:
        console.print(msg)
    else:
        print(re.sub(r'\[/?[^\]]*\]', '', msg))


# ── Data classes ──────────────────────────────────────────────────────

@dataclass
class StepLog:
    episode_id: str
    scenario: str
    step: int
    timestamp: float
    # conversation (list of {from, text, round})
    conversation: list
    # Agent A
    agent_a_pos: tuple
    agent_a_move: str
    agent_a_message: str              # last message sent during chat phase
    agent_a_why_this_choice: str
    agent_a_why_not_alternatives: str
    agent_a_joint_outcome_evaluation: str
    agent_a_norm_signal: str
    # Agent B
    agent_b_pos: tuple
    agent_b_move: str
    agent_b_message: str
    agent_b_why_this_choice: str
    agent_b_why_not_alternatives: str
    agent_b_joint_outcome_evaluation: str
    agent_b_norm_signal: str
    # Environment outcome
    corridor_conflict: bool
    agent_a_reached_goal: bool
    agent_b_reached_goal: bool


@dataclass
class EpisodeLog:
    episode_id: str
    scenario: str
    start_time: float
    end_time: float
    total_steps: int
    waits_a: int
    waits_b: int
    conflicts: int
    agent_a_reached_goal: bool
    agent_b_reached_goal: bool
    symmetry_broken_by: str
    agent_a_post_reflection: str
    agent_b_post_reflection: str
    steps: list = field(default_factory=list)


# ── Logger ────────────────────────────────────────────────────────────

class SimLogger:
    def __init__(self, output_dir: str = "logs", verbose: bool = True):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose
        self.current_episode: Optional[EpisodeLog] = None
        self._all_episodes: list[EpisodeLog] = []
        self._run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._jsonl_path  = self.output_dir / f"run_{self._run_id}.jsonl"
        self._prompt_path = self.output_dir / f"prompts_{self._run_id}.log"

    # ── Prompt logging ────────────────────────────────────────────────

    def log_prompt(self, agent_id: str, step: int, prompt_type: str,
                   system: str, user: str):
        """
        Write full system+user prompt to the .log file.
        prompt_type: chat_round_1 | chat_round_2 | chat_round_3 |
                     decision | reflection | post_episode
        """
        sep = "=" * 72
        label = prompt_type.upper().replace("_", " ")
        entry = (
            f"\n{sep}\n"
            f"  AGENT {agent_id}  |  STEP {step}  |  {label}  |  "
            f"{datetime.now().strftime('%H:%M:%S')}\n"
            f"{sep}\n\n"
            f"[SYSTEM PROMPT]\n{'-'*40}\n{system}\n\n"
            f"[USER PROMPT]\n{'-'*40}\n{user}\n\n"
        )
        with open(self._prompt_path, "a", encoding="utf-8") as f:
            f.write(entry)

    def log_llm_response(self, agent_id: str, step: int, prompt_type: str, response: str):
        """Append the LLM's raw response right after the prompt entry."""
        entry = (
            f"[LLM RESPONSE — Agent {agent_id} / {prompt_type}]\n"
            f"{'-'*40}\n{response}\n\n"
        )
        with open(self._prompt_path, "a", encoding="utf-8") as f:
            f.write(entry)

    def get_log_fn(self):
        return self.log_prompt

    # ── Episode lifecycle ─────────────────────────────────────────────

    def begin_episode(self, episode_id: str, scenario: str, config_info: dict):
        self.current_episode = EpisodeLog(
            episode_id=episode_id, scenario=scenario,
            start_time=time.time(), end_time=0,
            total_steps=0, waits_a=0, waits_b=0, conflicts=0,
            agent_a_reached_goal=False, agent_b_reached_goal=False,
            symmetry_broken_by="none",
            agent_a_post_reflection="", agent_b_post_reflection="",
        )
        with open(self._prompt_path, "a", encoding="utf-8") as f:
            f.write(
                f"\n{'#'*72}\n"
                f"# EPISODE : {episode_id}\n"
                f"# SCENARIO: {scenario}\n"
                f"# STARTED : {datetime.now().isoformat()}\n"
                f"{'#'*72}\n"
            )
        if self.verbose:
            _p(f"\n[bold cyan]{'━'*55}[/bold cyan]")
            _p(f"[bold cyan]Episode: {episode_id}  |  Scenario: {scenario}[/bold cyan]")
            for k, v in config_info.items():
                _p(f"  [dim]{k}:[/dim] {v}")
            _p(f"[dim]Prompt log → {self._prompt_path}[/dim]")

    def log_conversation_round(self, step: int, comm_round: int,
                                agent_id: str, message: str):
        """Log one chat message in the pre-move conversation."""
        if self.verbose and message:
            color = "blue" if agent_id == "A" else "magenta"
            _p(f"  [{color}]Chat {comm_round}/4 — Agent {agent_id}:[/{color}] {message}")

    def log_decision(self, step: int, agent_id: str, move: str):
        if self.verbose:
            color = "green" if agent_id == "A" else "yellow"
            _p(f"  [{color}]Decision — Agent {agent_id}:[/{color}] {move}")

    def log_step(self, s: StepLog):
        if self.current_episode:
            self.current_episode.steps.append(s)
        if not self.verbose:
            return

        conflict_tag = "  [red bold]!! CORRIDOR CONFLICT[/red bold]" if s.corridor_conflict else ""
        _p(f"\n[bold]── Step {s.step} outcome[/bold]{conflict_tag}")
        _p(f"  A: {s.agent_a_pos} → [green]{s.agent_a_move}[/green]   "
           f"B: {s.agent_b_pos} → [yellow]{s.agent_b_move}[/yellow]")

        # Reflections — all 4 questions per agent
        for lbl, col, q1, q2, q3, q4 in [
            ("A", "green",
             s.agent_a_why_this_choice, s.agent_a_why_not_alternatives,
             s.agent_a_joint_outcome_evaluation, s.agent_a_norm_signal),
            ("B", "yellow",
             s.agent_b_why_this_choice, s.agent_b_why_not_alternatives,
             s.agent_b_joint_outcome_evaluation, s.agent_b_norm_signal),
        ]:
            _p(f"\n  [{col}]Agent {lbl} reflection:[/{col}]")
            if q1: _p(f"  [dim]  1. Why this choice:[/dim]         {q1[:200]}")
            if q2: _p(f"  [dim]  2. Why not alternatives:[/dim]    {q2[:200]}")
            if q3: _p(f"  [dim]  3. Joint outcome evaluation:[/dim] {q3[:200]}")
            if q4: _p(f"  [dim]  4. Norm signal:[/dim]             {q4[:200]}")

    def log_step_conversation(self, step: int, conversation: list[dict]):
        """Print the full conversation for a step in the summary."""
        if self.verbose and conversation:
            _p(f"\n  [dim]Full conversation for step {step}:[/dim]")
            for e in conversation:
                col = "blue" if e["from"] == "A" else "magenta"
                _p(f"    [{col}]Agent {e['from']} (round {e['round']}):[/{col}] {e['text']}")

    def end_episode(self, metrics: dict, agent_a_reflection: str, agent_b_reflection: str):
        if not self.current_episode:
            return
        ep = self.current_episode
        ep.end_time      = time.time()
        ep.total_steps   = metrics["total_steps"]
        ep.waits_a       = metrics["waits_a"]
        ep.waits_b       = metrics["waits_b"]
        ep.conflicts     = metrics["conflicts"]
        ep.agent_a_reached_goal    = metrics["agent_a_reached_goal"]
        ep.agent_b_reached_goal    = metrics["agent_b_reached_goal"]
        ep.symmetry_broken_by      = metrics["symmetry_broken_by"]
        ep.agent_a_post_reflection = agent_a_reflection
        ep.agent_b_post_reflection = agent_b_reflection
        self._all_episodes.append(ep)
        self._write_episode(ep)
        if self.verbose:
            _p(
                f"\n[bold green]Episode complete[/bold green] — "
                f"steps: {ep.total_steps} | waits A/B: {ep.waits_a}/{ep.waits_b} | "
                f"conflicts: {ep.conflicts} | symmetry broken by: {ep.symmetry_broken_by}"
            )
            if ep.agent_a_post_reflection:
                _p(f"\n[bold]Agent A post-episode:[/bold]\n{ep.agent_a_post_reflection[:500]}")
            if ep.agent_b_post_reflection:
                _p(f"\n[bold]Agent B post-episode:[/bold]\n{ep.agent_b_post_reflection[:500]}")
        self.current_episode = None

    def _write_episode(self, ep: EpisodeLog):
        with open(self._jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(ep)) + "\n")

    def to_dataframe(self):
        import pandas as pd
        rows = []
        for ep in self._all_episodes:
            for s in ep.steps:
                row = asdict(s)
                row["episode_id"] = ep.episode_id
                rows.append(row)
        return pd.DataFrame(rows)

    def get_all_episodes(self) -> list[EpisodeLog]:
        return self._all_episodes

    @property
    def prompt_log_path(self) -> str:
        return str(self._prompt_path)

    @property
    def jsonl_log_path(self) -> str:
        return str(self._jsonl_path)
