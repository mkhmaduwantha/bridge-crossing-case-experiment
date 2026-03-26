"""
visualization/visualizer.py
Matplotlib-based visualizer for norm simulation episodes.
Renders:
  - Animated grid with agent trajectories
  - Per-step messages and justifications
  - Metrics summary panel
  - Communication timeline
"""

from __future__ import annotations
import textwrap
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

from core.environment import GridConfig, GridEnvironment, Move
from sim_logging.sim_logger import EpisodeLog, StepLog


# ── Color palette ─────────────────────────────────────────────────────
COLORS = {
    "bg": "#1a1a2e",
    "grid": "#16213e",
    "wall": "#0f3460",
    "corridor": "#533483",
    "corridor_accent": "#7b52ab",
    "agent_a": "#e94560",
    "agent_b": "#0f9b8e",
    "goal_a": "#ff6b8a",
    "goal_b": "#4ecdc4",
    "trail_a": "#e9456044",
    "trail_b": "#0f9b8e44",
    "text": "#e0e0e0",
    "panel_bg": "#0d0d1a",
    "highlight": "#ffd700",
    "conflict": "#ff4444",
    "wait": "#888888",
}

MOVE_ARROWS = {
    "UP": "↑", "DOWN": "↓", "LEFT": "←", "RIGHT": "→", "WAIT": "⊙"
}


class EpisodeVisualizer:
    """
    Generates static multi-panel episode visualizations and optional animations.
    """

    def __init__(self, config: GridConfig, episode: EpisodeLog):
        self.config = config
        self.episode = episode
        self.steps = episode.steps

    # ── Main render entry points ───────────────────────────────────────

    def render_full_report(self, save_path: Optional[str] = None) -> plt.Figure:
        """
        Full multi-panel figure:
          - Grid trajectory (left)
          - Communication timeline (top right)
          - Metrics bar chart (middle right)
          - Reflection text (bottom)
        """
        fig = plt.figure(figsize=(22, 14), facecolor=COLORS["bg"])
        gs = gridspec.GridSpec(
            3, 2,
            figure=fig,
            width_ratios=[1.4, 1],
            height_ratios=[1.6, 0.8, 0.8],
            hspace=0.35,
            wspace=0.3,
        )

        ax_grid = fig.add_subplot(gs[:2, 0])
        ax_comm = fig.add_subplot(gs[0, 1])
        ax_metrics = fig.add_subplot(gs[1, 1])
        ax_reflect_a = fig.add_subplot(gs[2, 0])
        ax_reflect_b = fig.add_subplot(gs[2, 1])

        self._draw_grid(ax_grid)
        self._draw_communication_timeline(ax_comm)
        self._draw_metrics(ax_metrics)
        self._draw_reflection(ax_reflect_a, "A")
        self._draw_reflection(ax_reflect_b, "B")

        fig.suptitle(
            f"Norm Simulation — Scenario: {self.episode.scenario} | Episode: {self.episode.episode_id}",
            color=COLORS["text"],
            fontsize=14,
            y=0.98,
        )

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
        return fig

    def render_step_detail(self, step_idx: int, save_path: Optional[str] = None) -> plt.Figure:
        """
        Detailed single-step view: grid + full justification + reflection text.
        """
        if step_idx >= len(self.steps):
            raise ValueError(f"Step index {step_idx} out of range")

        s = self.steps[step_idx]
        fig = plt.figure(figsize=(18, 10), facecolor=COLORS["bg"])
        gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1, 1.2], wspace=0.3)

        ax_grid = fig.add_subplot(gs[0])
        ax_text = fig.add_subplot(gs[1])

        self._draw_grid(ax_grid, highlight_step=step_idx)
        self._draw_step_text(ax_text, s)

        fig.suptitle(
            f"Step {s.step} Detail  |  Scenario: {self.episode.scenario}",
            color=COLORS["text"], fontsize=13, y=0.98
        )
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
        return fig

    def render_animation(self, save_path: str, fps: int = 1) -> str:
        """
        Animated GIF of the episode: each frame is one step.
        """
        fig, axes = plt.subplots(1, 2, figsize=(18, 8), facecolor=COLORS["bg"])
        fig.patch.set_facecolor(COLORS["bg"])

        ax_grid, ax_text = axes

        def update(frame_idx):
            ax_grid.clear()
            ax_text.clear()
            s = self.steps[frame_idx]
            self._draw_grid(ax_grid, highlight_step=frame_idx)
            self._draw_step_text(ax_text, s)
            fig.suptitle(
                f"Step {s.step} / {len(self.steps)} — {self.episode.scenario}",
                color=COLORS["text"], fontsize=12
            )

        anim = FuncAnimation(fig, update, frames=len(self.steps), interval=1000 // fps)
        writer = PillowWriter(fps=fps)
        anim.save(save_path, writer=writer, dpi=100)
        plt.close(fig)
        return save_path

    # ── Drawing primitives ─────────────────────────────────────────────

    def _draw_grid(self, ax: plt.Axes, highlight_step: Optional[int] = None):
        cfg = self.config
        ax.set_facecolor(COLORS["panel_bg"])
        ax.set_xlim(-0.5, cfg.width - 0.5)
        ax.set_ylim(-0.5, cfg.height - 0.5)
        ax.set_aspect("equal")
        ax.set_title("Agent Trajectories", color=COLORS["text"], fontsize=11, pad=8)

        # Grid lines
        for x in range(cfg.width + 1):
            ax.axvline(x - 0.5, color=COLORS["grid"], linewidth=0.5, alpha=0.4)
        for y in range(cfg.height + 1):
            ax.axhline(y - 0.5, color=COLORS["grid"], linewidth=0.5, alpha=0.4)

        # Walls
        for (x, y) in cfg.wall_cells:
            ax.add_patch(plt.Rectangle(
                (x - 0.5, y - 0.5), 1, 1,
                facecolor=COLORS["wall"], edgecolor="none", zorder=2
            ))

        # Corridor
        for (x, y) in cfg.corridor_cells:
            ax.add_patch(plt.Rectangle(
                (x - 0.5, y - 0.5), 1, 1,
                facecolor=COLORS["corridor"], edgecolor=COLORS["corridor_accent"],
                linewidth=1.5, zorder=3
            ))

        # Goals — first and last steps tell us goals
        if self.steps:
            first = self.steps[0]
            # Goals are fixed; infer from first step's reached_goal tracking
            # We'll mark last known positions after they reach goal
            last = self.steps[-1]
            a_goal = self._infer_goal("A")
            b_goal = self._infer_goal("B")

            if a_goal:
                ax.add_patch(plt.Rectangle(
                    (a_goal[0] - 0.45, a_goal[1] - 0.45), 0.9, 0.9,
                    facecolor="none", edgecolor=COLORS["goal_a"],
                    linewidth=2.5, linestyle="--", zorder=4
                ))
                ax.text(*a_goal, "G_A", ha="center", va="center",
                        color=COLORS["goal_a"], fontsize=7, zorder=5)

            if b_goal:
                ax.add_patch(plt.Rectangle(
                    (b_goal[0] - 0.45, b_goal[1] - 0.45), 0.9, 0.9,
                    facecolor="none", edgecolor=COLORS["goal_b"],
                    linewidth=2.5, linestyle="--", zorder=4
                ))
                ax.text(*b_goal, "G_B", ha="center", va="center",
                        color=COLORS["goal_b"], fontsize=7, zorder=5)

        # Trajectories
        pos_a = [s.agent_a_pos for s in self.steps]
        pos_b = [s.agent_b_pos for s in self.steps]

        steps_to_draw = self.steps[:highlight_step + 1] if highlight_step is not None else self.steps

        for i, s in enumerate(steps_to_draw):
            alpha = 0.3 + 0.7 * (i / max(len(steps_to_draw) - 1, 1))
            size = 180 + 120 * (i / max(len(steps_to_draw) - 1, 1))

            color_a = COLORS["conflict"] if s.corridor_conflict else COLORS["agent_a"]
            color_b = COLORS["conflict"] if s.corridor_conflict else COLORS["agent_b"]

            ax.scatter(*s.agent_a_pos, color=color_a, s=size, alpha=alpha,
                       zorder=6, marker="o")
            ax.scatter(*s.agent_b_pos, color=color_b, s=size, alpha=alpha,
                       zorder=6, marker="s")

            # Move arrow
            move_a = MOVE_ARROWS.get(s.agent_a_move, "?")
            move_b = MOVE_ARROWS.get(s.agent_b_move, "?")
            ax.text(s.agent_a_pos[0], s.agent_a_pos[1] + 0.35, move_a,
                    ha="center", va="bottom", fontsize=9, color=COLORS["agent_a"], zorder=7)
            ax.text(s.agent_b_pos[0], s.agent_b_pos[1] - 0.35, move_b,
                    ha="center", va="top", fontsize=9, color=COLORS["agent_b"], zorder=7)

            # Step number label
            ax.text(s.agent_a_pos[0] - 0.3, s.agent_a_pos[1], str(s.step),
                    fontsize=6, color=COLORS["text"], alpha=0.7, zorder=8)

        # Legend
        legend_elements = [
            mpatches.Patch(facecolor=COLORS["agent_a"], label="Agent A"),
            mpatches.Patch(facecolor=COLORS["agent_b"], label="Agent B"),
            mpatches.Patch(facecolor=COLORS["corridor"], label="Corridor"),
            mpatches.Patch(facecolor=COLORS["wall"], label="Wall"),
            mpatches.Patch(facecolor=COLORS["conflict"], label="Conflict"),
        ]
        ax.legend(
            handles=legend_elements,
            loc="upper right", fontsize=7,
            facecolor=COLORS["panel_bg"], labelcolor=COLORS["text"],
            framealpha=0.8,
        )

        ax.tick_params(colors=COLORS["text"], labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor(COLORS["grid"])

    def _draw_communication_timeline(self, ax: plt.Axes):
        ax.set_facecolor(COLORS["panel_bg"])
        ax.set_title("Communication Timeline", color=COLORS["text"], fontsize=10, pad=8)
        ax.axis("off")

        y = 0.95
        dy = 0.0
        lines_drawn = 0

        for s in self.steps:
            msgs = []
            if s.agent_a_message:
                msgs.append((f"Step {s.step} A→B:", s.agent_a_message, COLORS["agent_a"]))
            if s.agent_b_message:
                msgs.append((f"Step {s.step} B→A:", s.agent_b_message, COLORS["agent_b"]))

            for label, msg, color in msgs:
                if y < 0.05:
                    break
                ax.text(0.02, y, label, transform=ax.transAxes,
                        color=color, fontsize=7.5, fontweight="bold", va="top")
                y -= 0.045
                wrapped = textwrap.wrap(msg, width=55)[:2]
                for line in wrapped:
                    ax.text(0.04, y, line, transform=ax.transAxes,
                            color=COLORS["text"], fontsize=7, va="top", alpha=0.85)
                    y -= 0.04
                y -= 0.01
                lines_drawn += 1

        if lines_drawn == 0:
            ax.text(0.5, 0.5, "No messages exchanged", transform=ax.transAxes,
                    color=COLORS["text"], ha="center", va="center", alpha=0.4)

    def _draw_metrics(self, ax: plt.Axes):
        ax.set_facecolor(COLORS["panel_bg"])
        ax.set_title("Episode Metrics", color=COLORS["text"], fontsize=10, pad=8)

        ep = self.episode
        labels = ["Steps", "Waits A", "Waits B", "Conflicts"]
        values = [ep.total_steps, ep.waits_a, ep.waits_b, ep.conflicts]
        bar_colors = [COLORS["text"], COLORS["agent_a"], COLORS["agent_b"], COLORS["conflict"]]

        bars = ax.barh(labels, values, color=bar_colors, alpha=0.8, height=0.5)
        for bar, val in zip(bars, values):
            ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                    str(val), color=COLORS["text"], va="center", fontsize=9)

        ax.set_facecolor(COLORS["panel_bg"])
        ax.tick_params(colors=COLORS["text"], labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for spine in ax.spines.values():
            spine.set_edgecolor(COLORS["grid"])
        ax.xaxis.label.set_color(COLORS["text"])

        # Symmetry tag
        sym_text = f"Symmetry broken by: {ep.symmetry_broken_by}"
        ax.set_xlabel(sym_text, color=COLORS["highlight"], fontsize=8)

    def _draw_reflection(self, ax: plt.Axes, agent_id: str):
        ax.set_facecolor(COLORS["panel_bg"])
        ax.axis("off")
        ep = self.episode
        text = ep.agent_a_post_reflection if agent_id == "A" else ep.agent_b_post_reflection
        color = COLORS["agent_a"] if agent_id == "A" else COLORS["agent_b"]

        ax.set_title(
            f"Agent {agent_id} Post-Episode Reflection",
            color=color, fontsize=9, pad=6
        )
        if text:
            wrapped = textwrap.fill(text[:500], width=80)
            ax.text(0.02, 0.92, wrapped, transform=ax.transAxes,
                    color=COLORS["text"], fontsize=7.5, va="top",
                    multialignment="left", wrap=True)
        else:
            ax.text(0.5, 0.5, "(no reflection)", transform=ax.transAxes,
                    color=COLORS["text"], ha="center", va="center", alpha=0.3)

    def _draw_step_text(self, ax: plt.Axes, s: StepLog):
        ax.set_facecolor(COLORS["panel_bg"])
        ax.axis("off")
        ax.set_title(f"Step {s.step} — All Four Questions per Agent",
                     color=COLORS["text"], fontsize=9, pad=8)

        conflict_tag = "  ⚠ CORRIDOR CONFLICT" if s.corridor_conflict else ""
        ax.text(0.02, 0.99,
                f"A: {s.agent_a_move}   B: {s.agent_b_move}{conflict_tag}",
                transform=ax.transAxes,
                color=COLORS["highlight"], fontsize=10, fontweight="bold", va="top")

        y = 0.93
        for label, msg, color in [("A→B", s.agent_a_message, COLORS["agent_a"]),
                                   ("B→A", s.agent_b_message, COLORS["agent_b"])]:
            if msg and y > 0.02:
                ax.text(0.02, y, f"[{label}]", transform=ax.transAxes,
                        color=color, fontsize=7.5, fontweight="bold", va="top")
                y -= 0.04
                for line in textwrap.wrap(msg, width=72)[:2]:
                    ax.text(0.04, y, line, transform=ax.transAxes,
                            color=COLORS["text"], fontsize=7, va="top", alpha=0.85)
                    y -= 0.035
                y -= 0.01

        q_rows = [
            ("❶ Why this choice?",           s.agent_a_why_this_choice,          s.agent_b_why_this_choice),
            ("❷ Why not alternatives?",      s.agent_a_why_not_alternatives,     s.agent_b_why_not_alternatives),
            ("❸ Joint outcome — is it fair?", s.agent_a_joint_outcome_evaluation, s.agent_b_joint_outcome_evaluation),
            ("❹ Norm signal",                s.agent_a_norm_signal,              s.agent_b_norm_signal),
        ]
        for q_label, text_a, text_b in q_rows:
            if not (text_a or text_b) or y < 0.04:
                continue
            ax.text(0.01, y, q_label, transform=ax.transAxes,
                    color=COLORS["highlight"], fontsize=7.5, fontweight="bold", va="top")
            y -= 0.045
            for agent_label, text, color in [("A", text_a, COLORS["agent_a"]),
                                              ("B", text_b, COLORS["agent_b"])]:
                if text and y > 0.02:
                    ax.text(0.02, y, f"[{agent_label}]", transform=ax.transAxes,
                            color=color, fontsize=7, fontweight="bold", va="top")
                    for line in textwrap.wrap(text, width=68)[:3]:
                        ax.text(0.07, y, line, transform=ax.transAxes,
                                color=COLORS["text"], fontsize=6.8, va="top", alpha=0.9)
                        y -= 0.035
                    y -= 0.005
            y -= 0.01

    def _infer_goal(self, agent_id: str) -> Optional[tuple[int, int]]:
        """Try to infer goal from history."""
        for s in reversed(self.steps):
            if agent_id == "A" and s.agent_a_reached_goal:
                return s.agent_a_pos
            if agent_id == "B" and s.agent_b_reached_goal:
                return s.agent_b_pos
        return None


# ── Convenience function ───────────────────────────────────────────────

def visualize_episode(
    episode: EpisodeLog,
    config: GridConfig,
    output_dir: str = "outputs",
    animate: bool = False,
) -> dict[str, str]:
    """
    Render and save all visualizations for an episode.
    Returns dict of {plot_type: file_path}.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    viz = EpisodeVisualizer(config, episode)
    paths = {}

    # Full report
    report_path = str(out / f"{episode.episode_id}_report.png")
    viz.render_full_report(save_path=report_path)
    plt.close("all")
    paths["report"] = report_path

    # Step details for first 3 steps
    for i in range(min(3, len(episode.steps))):
        p = str(out / f"{episode.episode_id}_step{i+1}.png")
        viz.render_step_detail(i, save_path=p)
        plt.close("all")
        paths[f"step_{i+1}"] = p

    # Animation
    if animate and episode.steps:
        gif_path = str(out / f"{episode.episode_id}_animation.gif")
        viz.render_animation(gif_path, fps=1)
        paths["animation"] = gif_path

    return paths
