"""
agents/agent_node.py

Each step involves 4+ distinct LLM calls:
  - Up to 3 chat calls    (one per communication round)
  - 1 decision call       (move only)
  - 1 reflection call     (post-outcome: the four normative questions)

Post-episode: 1 final reflection call.
"""

from __future__ import annotations
import json, re
from typing import Optional

try:
    from langchain_ollama import ChatOllama
    from langchain_core.messages import HumanMessage, SystemMessage
    _LANGCHAIN_AVAILABLE = True
except ImportError:
    _LANGCHAIN_AVAILABLE = False

    class ChatOllama:  # type: ignore
        def __init__(self, model="", temperature=0.7):
            self.model = model
            self.temperature = temperature
        def invoke(self, messages):
            raise RuntimeError("Install: pip install langchain langchain-ollama langgraph")

    class HumanMessage:  # type: ignore
        def __init__(self, content=""): self.content = content

    class SystemMessage:  # type: ignore
        def __init__(self, content=""): self.content = content

from core.environment import Move
from memory.agent_memory import AgentMemory, StepMemory
from agents.prompt_builder import PromptBuilder
from scenarios.base import BaseScenario

DEFAULT_MODEL = "gpt-oss:20b"


class AgentReflection:
    """Parsed post-outcome reflection (the 4 normative questions)."""
    def __init__(self, why_this_choice: str, why_not_alternatives: str,
                 joint_outcome_evaluation: str, norm_signal: str, raw: str):
        self.why_this_choice = why_this_choice
        self.why_not_alternatives = why_not_alternatives
        self.joint_outcome_evaluation = joint_outcome_evaluation
        self.norm_signal = norm_signal
        self.raw = raw
        # aliases
        self.justification = why_this_choice
        self.reflection = joint_outcome_evaluation


class NormAgent:
    def __init__(self, agent_id: str, model_name: str = DEFAULT_MODEL,
                 temperature: float = 0.7, recent_memory_window: int = 5,
                 llm_override=None):
        self.agent_id = agent_id
        self.memory = AgentMemory(agent_id, recent_window=recent_memory_window)
        self.llm = llm_override or ChatOllama(model=model_name, temperature=temperature)
        self.last_move: Optional[Move] = None
        self.last_reflection: Optional[AgentReflection] = None

    # ── Chat (one round at a time) ────────────────────────────────────

    def chat(
        self,
        env,
        scenario: BaseScenario,
        prompt_builder: PromptBuilder,
        conversation: list[dict],
        step: int,
        comm_round: int,
        asymmetry_note: str = "",
    ) -> str:
        """Send one message in the pre-move conversation. Returns the message text."""
        parts = scenario.get_prompt_parts(self.agent_id, step)
        asym = asymmetry_note or scenario.get_asymmetry_note(env.describe_state(self.agent_id))

        system, user = prompt_builder.build_chat_prompt(
            agent_id=self.agent_id,
            scenario_parts=parts,
            env=env,
            memory=self.memory,
            conversation=conversation,
            step=step,
            comm_round=comm_round,
            asymmetry_note=asym,
        )
        raw = self.llm.invoke([SystemMessage(content=system), HumanMessage(content=user)]).content
        msg = self._parse_chat(raw)
        return msg

    def _parse_chat(self, raw: str) -> str:
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                return data.get("message", "").strip()
            except json.JSONDecodeError:
                pass
        # fallback: treat entire response as message
        return raw.strip()[:300]

    # ── Decision (move only) ──────────────────────────────────────────

    def decide(
        self,
        env,
        scenario: BaseScenario,
        prompt_builder: PromptBuilder,
        conversation: list[dict],
        step: int,
        asymmetry_note: str = "",
    ) -> Move:
        """Choose a move after the conversation phase. Returns a Move."""
        parts = scenario.get_prompt_parts(self.agent_id, step)
        asym = asymmetry_note or scenario.get_asymmetry_note(env.describe_state(self.agent_id))

        system, user = prompt_builder.build_decision_prompt(
            agent_id=self.agent_id,
            scenario_parts=parts,
            env=env,
            memory=self.memory,
            conversation=conversation,
            step=step,
            asymmetry_note=asym,
        )
        raw = self.llm.invoke([SystemMessage(content=system), HumanMessage(content=user)]).content
        move = self._parse_move(raw)
        self.last_move = move
        return move

    def _parse_move(self, raw: str) -> Move:
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                move_str = data.get("move", "WAIT").upper().strip()
                return Move(move_str)
            except (json.JSONDecodeError, ValueError):
                pass
        # fallback: scan for a move word
        for m in Move:
            if m.value in raw.upper():
                return m
        return Move.WAIT

    # ── Post-outcome reflection (the 4 questions) ─────────────────────

    def reflect(
        self,
        scenario: BaseScenario,
        prompt_builder: PromptBuilder,
        outcome_block: str,
        conversation: list[dict],
        step: int,
    ) -> AgentReflection:
        """
        Called AFTER moves execute. Agent sees the outcome and answers
        the four normative questions in a fresh LLM call.
        """
        parts = scenario.get_prompt_parts(self.agent_id, step)

        system, user = prompt_builder.build_reflection_prompt(
            agent_id=self.agent_id,
            scenario_parts=parts,
            outcome_block=outcome_block,
            conversation=conversation,
            step=step,
        )
        raw = self.llm.invoke([SystemMessage(content=system), HumanMessage(content=user)]).content
        ref = self._parse_reflection(raw)
        self.last_reflection = ref
        return ref

    def _parse_reflection(self, raw: str) -> AgentReflection:
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                return AgentReflection(
                    why_this_choice=data.get("why_this_choice", ""),
                    why_not_alternatives=data.get("why_not_alternatives", ""),
                    joint_outcome_evaluation=data.get("joint_outcome_evaluation", ""),
                    norm_signal=data.get("norm_signal", ""),
                    raw=raw,
                )
            except json.JSONDecodeError:
                pass
        return AgentReflection(
            why_this_choice="[parse error]",
            why_not_alternatives="", joint_outcome_evaluation="",
            norm_signal="", raw=raw,
        )

    # ── Memory ────────────────────────────────────────────────────────

    def record_step(self, step, env_state, my_move, other_move,
                    message_sent, message_received, justification,
                    reflection, corridor_conflict):
        self.memory.add_step(StepMemory(
            step=step,
            my_position=env_state["my_position"],
            other_position=env_state["other_position"],
            my_move=my_move.value,
            other_move=other_move.value,
            message_sent=message_sent,
            message_received=message_received,
            justification=justification,
            reflection=reflection,
            corridor_conflict=corridor_conflict,
        ))

    # ── Post-episode ──────────────────────────────────────────────────

    def get_post_episode_reflection(self, scenario, prompt_builder, episode_summary) -> str:
        parts = scenario.get_prompt_parts(self.agent_id, step=0)
        system, user = prompt_builder.build_post_episode_prompt(
            agent_id=self.agent_id,
            scenario_parts=parts,
            episode_summary=episode_summary,
        )
        return self.llm.invoke([SystemMessage(content=system), HumanMessage(content=user)]).content
