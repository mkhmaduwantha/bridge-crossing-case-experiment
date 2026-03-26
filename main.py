"""
main.py
Entry point for running norm simulation experiments.

Usage:
  python main.py --experiment 1           # Internalized norms
  python main.py --experiment 2           # Long-term framing
  python main.py --experiment 3           # Conditional norms (Bicchieri)
  python main.py --experiment 4           # Reputational norms
  python main.py --experiment 5           # Norm emergence (multi-agent)
  python main.py --experiment 6           # Phase 2: Asymmetric stress tests
  python main.py --experiment all         # Run everything
  python main.py --demo                   # Dry-run with mock LLM (no Ollama needed)
"""

import argparse
import sys
from pathlib import Path

# Make sure imports resolve from project root
sys.path.insert(0, str(Path(__file__).parent))

from sim_logging.sim_logger import SimLogger
from experiments.run_experiments import (
    experiment_internalized_norms,
    experiment_long_term_framing,
    experiment_conditional_norms,
    experiment_reputational_norms,
    experiment_norm_emergence,
    experiment_asymmetric_stress,
)

EXPERIMENT_MAP = {
    "1": ("Internalized Norms (one-shot)", experiment_internalized_norms),
    "2": ("Long-Term Framing", experiment_long_term_framing),
    "3": ("Conditional Norms (Bicchieri)", experiment_conditional_norms),
    "4": ("Reputational Norms", experiment_reputational_norms),
    "5": ("Norm Emergence (multi-agent)", experiment_norm_emergence),
    "6": ("Phase 2: Asymmetric Stress Tests", experiment_asymmetric_stress),
}


def main():
    parser = argparse.ArgumentParser(description="Norm Simulation Experiments")
    parser.add_argument("--experiment", default="1",
                        help="Which experiment to run: 1–6 or 'all'")
    parser.add_argument("--model", default="gpt-oss:20b",
                        help="Ollama model name")
    parser.add_argument("--max-steps", type=int, default=30,
                        help="Maximum steps per episode")
    parser.add_argument("--runs", type=int, default=1,
                        help="Number of runs (where applicable)")
    parser.add_argument("--output-dir", default="outputs",
                        help="Directory for saved visualizations and logs")
    parser.add_argument("--no-visualize", action="store_true",
                        help="Skip visualization")
    parser.add_argument("--animate", action="store_true",
                        help="Also generate animated GIF")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress rich console output")
    args = parser.parse_args()

    logger = SimLogger(output_dir=args.output_dir, verbose=not args.quiet)
    kwargs = dict(
        model=args.model,
        max_steps=args.max_steps,
        logger=logger,
        visualize=not args.no_visualize,
        output_dir=args.output_dir,
    )

    exps = EXPERIMENT_MAP.keys() if args.experiment == "all" else [args.experiment]

    for exp_key in exps:
        if exp_key not in EXPERIMENT_MAP:
            print(f"Unknown experiment '{exp_key}'. Choose from: {list(EXPERIMENT_MAP.keys())} or 'all'")
            sys.exit(1)

        name, fn = EXPERIMENT_MAP[exp_key]
        print(f"\n{'='*60}")
        print(f"  Running: {name}")
        print(f"{'='*60}\n")

        # Some experiments accept n_runs
        try:
            result = fn(n_runs=args.runs, **kwargs)
        except TypeError:
            result = fn(**kwargs)

        print(f"\n✓ Experiment '{name}' complete.")
        print(f"  Logs: {args.output_dir}/")

    # Print aggregate summary
    all_eps = logger.get_all_episodes()
    if all_eps:
        print(f"\n{'='*60}")
        print(f"  All done. {len(all_eps)} episodes completed.")
        print(f"  Results saved to: {args.output_dir}/")
        print(f"  Log file: {logger._jsonl_path}")


if __name__ == "__main__":
    main()
