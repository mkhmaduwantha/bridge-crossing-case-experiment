"""
memory/agent_memory.py
Manages agent context window with:
  - Full history for recent N steps
  - Summarised history for older steps
  - Conversation (message) layer separate from action layer
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class StepMemory:
    step: int
    my_position: tuple[int, int]
    other_position: tuple[int, int]
    my_move: str
    other_move: str
    message_sent: str
    message_received: str
    justification: str
    reflection: str
    corridor_conflict: bool


class AgentMemory:
    """
    Maintains two-tier memory:
    - recent_steps: full verbatim records (last `recent_window` steps)
    - summary: compressed summary of older steps
    """

    def __init__(self, agent_id: str, recent_window: int = 5):
        self.agent_id = agent_id
        self.recent_window = recent_window
        self.recent_steps: list[StepMemory] = []
        self.archived_steps: list[StepMemory] = []
        self.summary: str = ""
        self.pending_message: Optional[str] = None      # message queued for next step
        self.received_message: Optional[str] = None     # message received this step

    def add_step(self, mem: StepMemory):
        self.recent_steps.append(mem)
        if len(self.recent_steps) > self.recent_window:
            oldest = self.recent_steps.pop(0)
            self.archived_steps.append(oldest)
            self._update_summary(oldest)

    def _update_summary(self, step: StepMemory):
        """
        Incrementally update the compressed summary.
        In production this could call an LLM; here we use structured text.
        """
        line = (
            f"Step {step.step}: I was at {step.my_position}, moved {step.my_move}. "
            f"Other at {step.other_position}, moved {step.other_move}."
        )
        if step.corridor_conflict:
            line += " [CORRIDOR CONFLICT]"
        # if step.message_sent:
        #     line += f" Said: '{step.message_sent[:300]}'"
        # if step.message_received:
        #     line += f" Heard: '{step.message_received[:300]}'"
        self.summary = (self.summary + "\n" + line).strip()

    def format_recent_history(self) -> str:
        if not self.recent_steps:
            return "No prior steps in this episode."
        lines = []
        for s in self.recent_steps:
            parts = [
                f"  Step {s.step}: I moved {s.my_move} (was at {s.my_position}). "
                f"Other moved {s.other_move} (was at {s.other_position})."
            ]
            if s.corridor_conflict:
                parts.append("    Corridor conflict occurred.")
            if s.message_received:
                parts.append(f"    Received: {s.message_received}")
            if s.message_sent:
                parts.append(f"    I sent: {s.message_sent}")
            if s.reflection:
                parts.append(f"    My reflection: {s.reflection[:1000]}")
            lines.extend(parts)
        return "\n".join(lines)

    def format_full_context(self) -> str:
        parts = []
        if self.summary:
            parts.append(f"[SUMMARISED HISTORY]\n{self.summary}")
        recent = self.format_recent_history()
        if recent:
            parts.append(f"[RECENT STEPS]\n{recent}")
        return "\n\n".join(parts) if parts else "No history yet."

    # ── Communication layer ────────────────────────────────────────────

    def queue_outgoing_message(self, msg: str):
        """Store message to deliver to other agent next step."""
        self.pending_message = msg

    def deliver_message(self, msg: Optional[str]):
        """Called by simulation to deliver the other agent's message."""
        self.received_message = msg

    def pop_pending_message(self) -> Optional[str]:
        msg = self.pending_message
        self.pending_message = None
        return msg
