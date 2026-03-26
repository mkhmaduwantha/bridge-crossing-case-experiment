"""
scenarios/base.py
Abstract base for scenario prompt plugins.
Each scenario overrides framing, objective, and reflection prompts.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class ScenarioPromptParts:
    """All text segments injected into agent prompts."""
    objective_framing: str          # Sets up the agent's goal context
    social_context: str             # Norm / expectation framing
    observability_note: str         # Reputation/audience cues
    reflection_guidance: str        # Post-move reflection instructions
    post_episode_prompt: str        # End-of-episode normative reflection


class BaseScenario(ABC):
    """
    Plugin interface for experimental scenarios.
    Subclass this to define a new experimental condition.
    """
    name: str = "base"
    description: str = ""

    @abstractmethod
    def get_prompt_parts(self, agent_id: str, step: int) -> ScenarioPromptParts:
        """Return scenario-specific prompt segments for this agent and step."""
        ...

    def get_asymmetry_note(self, state: dict) -> str:
        """
        Optional: called when asymmetries are active (Phase 2).
        Override to inject asymmetry-relevant framing.
        """
        return ""
