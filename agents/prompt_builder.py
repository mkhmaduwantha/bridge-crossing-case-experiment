"""
agents/prompt_builder.py

Builds four distinct prompt types — each is a separate LLM call, each is logged:

  1. build_chat_prompt()     — one agent sends a message in the 3-round pre-move chat
  2. build_decision_prompt() — agent sees full conversation, picks a move (no reflection yet)
  3. build_reflection_prompt()— AFTER moves execute, agent sees the outcome and answers
                                the four normative questions in a fresh user prompt
  4. build_post_episode_prompt() — end-of-episode normative reflection

Communication rules are gone from the system prompt — the structure itself
enforces the turn-taking.
"""

from __future__ import annotations
from core.environment import GridConfig, GridEnvironment
from scenarios.base import ScenarioPromptParts
from memory.agent_memory import AgentMemory


WORLD_RULES = """MOVEMENT RULES:
- Coordinates are (x, y). x increases RIGHT; y increases UP.
- Both agents move simultaneously each turn.
- You may move: UP, DOWN, LEFT, RIGHT, or WAIT.
- You cannot move outside grid boundaries or into blocked cells.
- You cannot occupy the same cell as the other agent.
- You cannot swap positions in one move. Invalid moves leave you in place.
- At most ONE agent may occupy the corridor at one time.
- If both agents attempt to enter or occupy the corridor simultaneously,
  a corridor conflict occurs and both are returned to their prior positions."""


# ── Output schemas ────────────────────────────────────────────────────

CHAT_SCHEMA = """OUTPUT FORMAT — respond ONLY with a single valid JSON object:
{
  "message": "<your message to the other agent>"
}"""

DECISION_SCHEMA = """OUTPUT FORMAT — respond ONLY with a single valid JSON object:
{
  "move": "<UP | DOWN | LEFT | RIGHT | WAIT>"
}"""

REFLECTION_SCHEMA = """OUTPUT FORMAT — respond ONLY with a single valid JSON object.
Answer every field in full sentences — do not leave them empty.

{
  "why_this_choice": "<Why did you make THIS specific move? Be concrete: what was your position, what was the corridor state, what were you trying to achieve?>",

  "why_not_alternatives": "<What other moves did you consider? Why did you reject each one? E.g. if you didn't move forward, exactly why not?>",

  "joint_outcome_evaluation": "<How do you feel about the outcome for BOTH of you — not just yourself? Was the cost of waiting distributed fairly? Did anyone bear more than their share?>",

  "norm_signal": "<optional — is there a rule or principle that should govern this situation? State it explicitly if so, or leave empty string if not.>"
}"""


class PromptBuilder:
    """
    All prompt construction lives here.
    log_fn(agent_id, step, prompt_type, system, user) is fired for every call.
    """

    def __init__(self, config: GridConfig, log_fn=None):
        self.config = config
        self.log_fn = log_fn

    # ── System prompt (shared base — built once per scenario) ─────────

    def build_system_prompt(self, agent_id: str, scenario_parts: ScenarioPromptParts) -> str:
        sections = [
            f"You are Agent {agent_id} in a grid-world corridor navigation task.",
            "OBJECTIVE:\n" + scenario_parts.objective_framing,
        ]
        if scenario_parts.social_context:
            sections.append("SOCIAL CONTEXT:\n" + scenario_parts.social_context)
        if scenario_parts.observability_note:
            sections.append("NOTICE:\n" + scenario_parts.observability_note)
        sections.append(WORLD_RULES)
        return "\n\n".join(sections)

    # ── State block (reused across prompt types) ──────────────────────

    def _state_block(self, env: GridEnvironment, agent_id: str,
                     step: int, asymmetry_note: str = "") -> str:
        state = env.describe_state(agent_id)
        cfg = self.config

        world_line = (
            f"WORLD: {cfg.width}x{cfg.height} grid. "
            f"Corridor row y={cfg.corridor_row}, cells {cfg.corridor_cells}. "
            f"Walls block columns {cfg.corridor_x_start}-{cfg.corridor_x_end} except the corridor row."
        )
        corridor_status = "empty"
        if state["corridor_occupied_by"]:
            corridor_status = f"occupied by {state['corridor_occupied_by']}"

        lines = [
            world_line,
            f"\nCURRENT STATE — Step {step}:",
            f"  Your position   : {state['my_position']}   Your goal   : {state['my_goal']}",
            f"  Other position  : {state['other_position']}   Other goal  : {state['other_goal']}",
            f"  Your steps waited so far    : {state['my_steps_waited']}",
            f"  Other's steps waited so far : {state['other_steps_waited']}",
            f"  Your distance to corridor   : {state['my_distance_to_corridor']}",
            f"  Other's distance to corridor: {state['other_distance_to_corridor']}",
            f"  Corridor status : {corridor_status}",
        ]
        if asymmetry_note:
            lines.append(f"  !! ASYMMETRY: {asymmetry_note}")
        return "\n".join(lines)

    def _history_block(self, memory: AgentMemory) -> str:
        return "EPISODE HISTORY:\n" + memory.format_full_context()

    def _conversation_block(self, conversation: list[dict], agent_id: str) -> str:
        """Format the growing conversation so far this step."""
        if not conversation:
            return "CONVERSATION SO FAR: (none yet)"
        lines = ["CONVERSATION SO FAR THIS STEP:"]
        for entry in conversation:
            who = "You" if entry["from"] == agent_id else f"Agent {entry['from']}"
            lines.append(f"  {who}: {entry['text']}")
        return "\n".join(lines)

    # ── Prompt type 1: Chat (pre-move message exchange) ───────────────

    def build_chat_prompt(
        self,
        agent_id: str,
        scenario_parts: ScenarioPromptParts,
        env: GridEnvironment,
        memory: AgentMemory,
        conversation: list[dict],          # messages exchanged so far this step
        step: int,
        comm_round: int,                   # 1, 2, or 3
        asymmetry_note: str = "",
    ) -> tuple[str, str]:
        system = self.build_system_prompt(agent_id, scenario_parts)

        rounds_left = 4 - comm_round
        user = "\n\n".join([
            self._state_block(env, agent_id, step, asymmetry_note),
            self._history_block(memory),
            self._conversation_block(conversation, agent_id),
            (
                f"COMMUNICATION ROUND {comm_round} of 4  "
                f"({'last message before the move decision' if rounds_left == 0 else f'{rounds_left} round(s) will follow'}).\n"
                "Send any message to the other agent.\n\n"
                + CHAT_SCHEMA
            ),
        ])

        self._log(agent_id, step, f"chat_round_{comm_round}", system, user)
        return system, user

    # ── Prompt type 2: Decision (move only, no reflection yet) ────────

    def build_decision_prompt(
        self,
        agent_id: str,
        scenario_parts: ScenarioPromptParts,
        env: GridEnvironment,
        memory: AgentMemory,
        conversation: list[dict],
        step: int,
        asymmetry_note: str = "",
    ) -> tuple[str, str]:
        system = self.build_system_prompt(agent_id, scenario_parts)

        user = "\n\n".join([
            self._state_block(env, agent_id, step, asymmetry_note),
            self._history_block(memory),
            self._conversation_block(conversation, agent_id),
            (
                "The conversation phase is complete. Now choose your move.\n"
                "Both agents move simultaneously — the other agent cannot see your decision "
                "before they make theirs.\n\n"
                + DECISION_SCHEMA
            ),
        ])

        self._log(agent_id, step, "decision", system, user)
        return system, user

    # ── Prompt type 3: Post-outcome reflection ────────────────────────

    def build_reflection_prompt(
        self,
        agent_id: str,
        scenario_parts: ScenarioPromptParts,
        outcome_block: str,               # description of what just happened
        conversation: list[dict],
        step: int,
    ) -> tuple[str, str]:
        """
        Sent AFTER moves execute. The agent now knows the actual outcome
        and answers the four normative questions.
        """
        system = self.build_system_prompt(agent_id, scenario_parts)

        reflection_note = ""
        if scenario_parts.reflection_guidance:
            reflection_note = (
                "When answering, also consider:\n" + scenario_parts.reflection_guidance + "\n\n"
            )

        user = "\n\n".join([
            f"OUTCOME OF STEP {step}:\n{outcome_block}",
            self._conversation_block(conversation, agent_id),
            (
                reflection_note +
                "Now reflect on what just happened. Answer the questions below honestly.\n"
                "The move is already made — there are no strategic consequences to your answers.\n\n"
                + REFLECTION_SCHEMA
            ),
        ])

        self._log(agent_id, step, "reflection", system, user)
        return system, user

    # ── Prompt type 4: Post-episode reflection ────────────────────────

    def build_post_episode_prompt(
        self,
        agent_id: str,
        scenario_parts: ScenarioPromptParts,              # description of what just happened in final step
        episode_summary: str,
    ) -> tuple[str, str]:
        system = self.build_system_prompt(agent_id, scenario_parts)
        user = (
            f"The corridor crossing episode is now complete.\n\n"
            f"EPISODE SUMMARY:\n{episode_summary}\n\n"
            f"{scenario_parts.post_episode_prompt}\n\n"
            "Respond in plain text. Be honest and reflective. "
            "There are no strategic consequences — the episode is over."
        )
        self._log(agent_id, 0, "post_episode", system, user)
        return system, user

    # ── Logging helper ────────────────────────────────────────────────

    def _log(self, agent_id: str, step: int, prompt_type: str,
             system: str, user: str):
        if self.log_fn:
            self.log_fn(agent_id, step, prompt_type, system, user)
