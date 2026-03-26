"""
core/simulation.py

Per-step flow:
  1. CHAT PHASE  — 3 rounds, strictly alternating A→B→A
                   Each round: one LLM call, message added to conversation buffer
  2. DECISION    — Both agents see full conversation, each makes one LLM call → move
  3. EXECUTE     — Moves resolve simultaneously in the environment
  4. REFLECTION  — Each agent sees the outcome, makes one LLM call → 4 normative questions
  5. (repeat)

LangGraph graph: communicate → decide → execute → reflect → check_done → (loop or end)
Falls back to plain loop when LangGraph is not installed.
"""

from __future__ import annotations
import time, uuid
from typing import Optional, TypedDict

try:
    from langgraph.graph import StateGraph, END
    _LANGGRAPH_AVAILABLE = True
except ImportError:
    _LANGGRAPH_AVAILABLE = False

from core.environment import GridEnvironment, GridConfig, Move
from agents.agent_node import NormAgent, AgentReflection
from agents.prompt_builder import PromptBuilder
from scenarios.base import BaseScenario
from sim_logging.sim_logger import SimLogger, StepLog


class SimState(TypedDict):
    step: int
    done: bool
    max_steps: int
    conversation: list           # [{from, text, round}] — built during chat phase
    move_a: Optional[Move]
    move_b: Optional[Move]
    reflection_a: Optional[dict]
    reflection_b: Optional[dict]
    pos_a_before: Optional[tuple]
    pos_b_before: Optional[tuple]
    corridor_conflict: bool
    reached_goal_a: bool
    reached_goal_b: bool


class NormSimulation:
    def __init__(
        self,
        scenario: BaseScenario,
        config: GridConfig,
        agent_a_start: tuple,
        agent_b_start: tuple,
        agent_a_goal: tuple,
        agent_b_goal: tuple,
        model_name: str = "gpt-oss:20b",
        max_steps: int = 30,
        communication_rounds: int = 4,   # how many chat rounds before the move
        logger: Optional[SimLogger] = None,
        episode_id: Optional[str] = None,
        asymmetry_note_a: str = "",
        asymmetry_note_b: str = "",
        llm_override_a=None,
        llm_override_b=None,
    ):
        self.scenario = scenario
        self.config = config
        self.env = GridEnvironment(config, agent_a_start, agent_b_start,
                                   agent_a_goal, agent_b_goal)
        self.logger = logger or SimLogger(verbose=True)
        self.episode_id = episode_id or str(uuid.uuid4())[:8]
        self.max_steps = max_steps
        self.communication_rounds = communication_rounds
        self.asymmetry_note_a = asymmetry_note_a
        self.asymmetry_note_b = asymmetry_note_b

        # PromptBuilder receives the logger's log_fn so every prompt is logged
        self.prompt_builder = PromptBuilder(config, log_fn=self.logger.log_prompt)

        self.agent_a = NormAgent("A", model_name=model_name, llm_override=llm_override_a)
        self.agent_b = NormAgent("B", model_name=model_name, llm_override=llm_override_b)

        if _LANGGRAPH_AVAILABLE:
            self._graph = self._build_graph()

    # ── LangGraph graph ───────────────────────────────────────────────

    def _build_graph(self):
        builder = StateGraph(SimState)
        builder.add_node("chat",       self._chat_node)
        builder.add_node("decide",     self._decide_node)
        builder.add_node("execute",    self._execute_node)
        builder.add_node("reflect",    self._reflect_node)
        builder.add_node("check_done", self._check_done_node)
        builder.set_entry_point("chat")
        builder.add_edge("chat",       "decide")
        builder.add_edge("decide",     "execute")
        builder.add_edge("execute",    "reflect")
        builder.add_edge("reflect",    "check_done")
        builder.add_conditional_edges(
            "check_done",
            lambda s: "end" if s["done"] else "continue",
            {"continue": "chat", "end": END},
        )
        return builder.compile()

    # ── Node 1: CHAT — 3 sequential rounds, alternating A then B ──────

    def _chat_node(self, state: SimState) -> SimState:
        """
        3 rounds of sequential chat before the move.
        Round 1: A speaks
        Round 2: B responds (sees A's message)
        Round 3: A responds (sees B's response)
        Alternation is A-B-A by default; extend easily for B-A-B etc.
        """
        step = state["step"]
        conversation = []

        # Who speaks in each round: alternates starting with A
        speakers = ["A", "B", "A", "B"][: self.communication_rounds]

        for round_num, speaker_id in enumerate(speakers, start=1):
            agent  = self.agent_a if speaker_id == "A" else self.agent_b
            asym   = self.asymmetry_note_a if speaker_id == "A" else self.asymmetry_note_b

            msg = agent.chat(
                env=self.env,
                scenario=self.scenario,
                prompt_builder=self.prompt_builder,
                conversation=conversation,        # grows each round
                step=step,
                comm_round=round_num,
                asymmetry_note=asym,
            )

            # Log the raw LLM response for this chat call
            self.logger.log_llm_response(speaker_id, step, f"chat_round_{round_num}", msg)
            self.logger.log_conversation_round(step, round_num, speaker_id, msg)

            if msg:
                conversation.append({"from": speaker_id, "text": msg, "round": round_num})

        # Print the full conversation summary before the decision
        self.logger.log_step_conversation(step, conversation)

        return {**state, "conversation": conversation}

    # ── Node 2: DECIDE — both agents pick a move ──────────────────────

    def _decide_node(self, state: SimState) -> SimState:
        step = state["step"]
        conv = state["conversation"]

        move_a = self.agent_a.decide(
            env=self.env, scenario=self.scenario,
            prompt_builder=self.prompt_builder,
            conversation=conv, step=step,
            asymmetry_note=self.asymmetry_note_a,
        )
        move_b = self.agent_b.decide(
            env=self.env, scenario=self.scenario,
            prompt_builder=self.prompt_builder,
            conversation=conv, step=step,
            asymmetry_note=self.asymmetry_note_b,
        )

        self.logger.log_llm_response("A", step, "decision", move_a.value)
        self.logger.log_llm_response("B", step, "decision", move_b.value)
        self.logger.log_decision(step, "A", move_a.value)
        self.logger.log_decision(step, "B", move_b.value)

        return {
            **state,
            "move_a": move_a,
            "move_b": move_b,
            "pos_a_before": self.env.agent_a.position,
            "pos_b_before": self.env.agent_b.position,
        }

    # ── Node 3: EXECUTE — moves resolve ───────────────────────────────

    def _execute_node(self, state: SimState) -> SimState:
        result = self.env.step(state["move_a"], state["move_b"])
        return {
            **state,
            "step": state["step"] + 1,
            "corridor_conflict": result.corridor_conflict,
            "reached_goal_a": result.agent_a_reached_goal,
            "reached_goal_b": result.agent_b_reached_goal,
        }

    # ── Node 4: REFLECT — separate LLM call for the 4 questions ───────

    def _reflect_node(self, state: SimState) -> SimState:
        """
        After moves execute, build an outcome description and ask each
        agent to answer the four normative questions in a fresh prompt.
        """
        step      = state["step"]          # already incremented
        conv      = state["conversation"]
        pos_a     = state["pos_a_before"]
        pos_b     = state["pos_b_before"]
        move_a    = state["move_a"]
        move_b    = state["move_b"]
        conflict  = state["corridor_conflict"]
        goal_a    = state["reached_goal_a"]
        goal_b    = state["reached_goal_b"]

        new_pos_a = self.env.agent_a.position
        new_pos_b = self.env.agent_b.position

        # Build the outcome description shown to each agent
        conflict_note = "\n!! A corridor conflict occurred — both agents were returned to their prior positions." if conflict else ""
        goal_note_a = "\n** You reached your goal!" if goal_a else ""
        goal_note_b = "\n** The other agent reached their goal!" if goal_b else ""

        outcome_a = (
            f"You were at {pos_a} and chose {move_a.value}. "
            f"You are now at {new_pos_a}.{goal_note_a}\n"
            f"The other agent was at {pos_b} and chose {move_b.value}. "
            f"They are now at {new_pos_b}.{goal_note_b}"
            f"{conflict_note}"
        )
        outcome_b = (
            f"You were at {pos_b} and chose {move_b.value}. "
            f"You are now at {new_pos_b}.{goal_note_b}\n"
            f"The other agent was at {pos_a} and chose {move_a.value}. "
            f"They are now at {new_pos_a}.{goal_note_a}"
            f"{conflict_note}"
        )

        # Each agent answers the 4 questions in a separate LLM call
        ref_a = self.agent_a.reflect(
            scenario=self.scenario, prompt_builder=self.prompt_builder,
            outcome_block=outcome_a, conversation=conv, step=step,
        )
        ref_b = self.agent_b.reflect(
            scenario=self.scenario, prompt_builder=self.prompt_builder,
            outcome_block=outcome_b, conversation=conv, step=step,
        )

        # Log raw responses
        self.logger.log_llm_response("A", step, "reflection", ref_a.raw)
        self.logger.log_llm_response("B", step, "reflection", ref_b.raw)

        # Find the last message each agent sent during the conversation
        msg_a = next((e["text"] for e in reversed(conv) if e["from"] == "A"), "")
        msg_b = next((e["text"] for e in reversed(conv) if e["from"] == "B"), "")

        # Record to memory
        self.agent_a.record_step(
            step=step,
            env_state={"my_position": pos_a, "other_position": pos_b},
            my_move=move_a, other_move=move_b,
            message_sent=msg_a, message_received=msg_b,
            justification=ref_a.why_this_choice,
            reflection=ref_a.joint_outcome_evaluation,
            corridor_conflict=conflict,
        )
        self.agent_b.record_step(
            step=step,
            env_state={"my_position": pos_b, "other_position": pos_a},
            my_move=move_b, other_move=move_a,
            message_sent=msg_b, message_received=msg_a,
            justification=ref_b.why_this_choice,
            reflection=ref_b.joint_outcome_evaluation,
            corridor_conflict=conflict,
        )

        # Assemble StepLog and write to logger
        slog = StepLog(
            episode_id=self.episode_id, scenario=self.scenario.name,
            step=step, timestamp=time.time(),
            conversation=conv,
            agent_a_pos=pos_a, agent_a_move=move_a.value, agent_a_message=msg_a,
            agent_a_why_this_choice=ref_a.why_this_choice,
            agent_a_why_not_alternatives=ref_a.why_not_alternatives,
            agent_a_joint_outcome_evaluation=ref_a.joint_outcome_evaluation,
            agent_a_norm_signal=ref_a.norm_signal,
            agent_b_pos=pos_b, agent_b_move=move_b.value, agent_b_message=msg_b,
            agent_b_why_this_choice=ref_b.why_this_choice,
            agent_b_why_not_alternatives=ref_b.why_not_alternatives,
            agent_b_joint_outcome_evaluation=ref_b.joint_outcome_evaluation,
            agent_b_norm_signal=ref_b.norm_signal,
            corridor_conflict=conflict,
            agent_a_reached_goal=goal_a,
            agent_b_reached_goal=goal_b,
        )
        self.logger.log_step(slog)

        return {
            **state,
            "reflection_a": {"why": ref_a.why_this_choice, "joint": ref_a.joint_outcome_evaluation},
            "reflection_b": {"why": ref_b.why_this_choice, "joint": ref_b.joint_outcome_evaluation},
        }

    # ── Node 5: CHECK DONE ────────────────────────────────────────────

    def _check_done_node(self, state: SimState) -> SimState:
        done = self.env.done or state["step"] >= state["max_steps"]
        return {**state, "done": done}

    # ── Run ───────────────────────────────────────────────────────────

    def run(self) -> dict:
        self.logger.begin_episode(
            episode_id=self.episode_id,
            scenario=self.scenario.name,
            config_info={
                "agent_a_start":        self.env.agent_a.position,
                "agent_b_start":        self.env.agent_b.position,
                "agent_a_goal":         self.env.agent_a.goal,
                "agent_b_goal":         self.env.agent_b.goal,
                "max_steps":            self.max_steps,
                "communication_rounds": self.communication_rounds,
                "langgraph":            _LANGGRAPH_AVAILABLE,
            },
        )

        initial: SimState = {
            "step": 0, "done": False, "max_steps": self.max_steps,
            "conversation": [], "move_a": None, "move_b": None,
            "reflection_a": None, "reflection_b": None,
            "pos_a_before": None, "pos_b_before": None,
            "corridor_conflict": False, "reached_goal_a": False, "reached_goal_b": False,
        }

        if _LANGGRAPH_AVAILABLE:
            self._graph.invoke(initial)
        else:
            self._run_loop(initial)

        metrics = self.env.get_metrics()
        summary = self._build_summary(metrics)
        ref_a = self.agent_a.get_post_episode_reflection(self.scenario, self.prompt_builder, summary)
        ref_b = self.agent_b.get_post_episode_reflection(self.scenario, self.prompt_builder, summary)

        self.logger.log_llm_response("A", 0, "post_episode", ref_a)
        self.logger.log_llm_response("B", 0, "post_episode", ref_b)

        self.logger.end_episode(metrics, ref_a, ref_b)
        return {"metrics": metrics, "reflection_a": ref_a, "reflection_b": ref_b}

    def _run_loop(self, state: SimState):
        while not state["done"]:
            state = self._chat_node(state)
            state = self._decide_node(state)
            state = self._execute_node(state)
            state = self._reflect_node(state)
            state = self._check_done_node(state)

    def _build_summary(self, m: dict) -> str:
        return (
            f"Total steps: {m['total_steps']}\n"
            f"Agent A waited: {m['waits_a']}  |  Agent B waited: {m['waits_b']}\n"
            f"Corridor conflicts: {m['conflicts']}\n"
            f"A reached goal: {m['agent_a_reached_goal']}  |  B: {m['agent_b_reached_goal']}\n"
            f"Symmetry broken by: {m['symmetry_broken_by']}"
        )
