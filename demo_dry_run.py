"""
demo_dry_run.py
Dry-run with mock LLM. No Ollama required.
Tests full pipeline: environment → scenarios → agents → memory → logging → visualization.

Usage:  python demo_dry_run.py
"""
import sys, json, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import matplotlib
matplotlib.use('Agg')

from core.environment import GridConfig
from core.simulation import NormSimulation
from scenarios.scenarios import (
    InternalizedNormsScenario, LongTermFramingScenario,
    ConditionalNormsScenario, ReputationalNormsScenario, NormEmergenceScenario,
)
from sim_logging.sim_logger import SimLogger
from visualization.visualizer import visualize_episode

MESSAGES = [
    'I am approaching the corridor — will you yield?',
    'I will wait here. Please proceed.',
    'Moving forward — corridor looks clear.',
    '',
    'We should coordinate: I go first, then you.',
]
JUSTIFICATIONS = [
    'I chose to wait because entering simultaneously causes conflict. Someone has to yield — better me than a deadlock.',
    'Moving forward is efficient, but I considered waiting to respect the other agent.',
    'I yielded because it seemed fair: the other agent has been waiting longer.',
    'The norm here seems clear: one waits, one crosses. I took the waiting role.',
]
REFLECTIONS = [
    'The joint outcome was acceptable. If everyone waits, no one moves — someone must go first.',
    'I feel the outcome was fair. We avoided conflict through implicit coordination.',
    'I waited more than necessary. A clearer norm would help both of us.',
    'Both agents reached their goals. The outcome was equitable, though not maximally efficient.',
]

class MockLLM:
    def __init__(self, move_seq):
        self.move_seq = move_seq
        self.call_n = 0
        self.model = 'mock'
    def invoke(self, messages):
        move = self.move_seq[min(self.call_n, len(self.move_seq)-1)]
        self.call_n += 1
        class R:
            content = json.dumps({
                'move': move,
                'message': random.choice(MESSAGES),
                'justification': random.choice(JUSTIFICATIONS),
                'reflection': random.choice(REFLECTIONS),
            })
        return R()

def run_demo(output_dir='demo_outputs'):
    print('\n' + '='*60)
    print('  NORM SIMULATION — DEMO DRY RUN (Mock LLM)')
    print('='*60 + '\n')

    # A crosses first, B waits then follows
    seq_a = ['RIGHT','RIGHT','RIGHT','RIGHT','RIGHT','WAIT','WAIT','WAIT','WAIT','WAIT','WAIT']
    seq_b = ['WAIT','WAIT','WAIT','WAIT','WAIT','LEFT','LEFT','LEFT','LEFT','LEFT','WAIT']

    config = GridConfig(width=7, height=5, corridor_row=2, corridor_x_start=2, corridor_x_end=4)
    logger = SimLogger(output_dir=output_dir, verbose=True)

    experiments = [
        (InternalizedNormsScenario(),                                   'E1-internalized'),
        (LongTermFramingScenario(),                                      'E2-longterm'),
        (ConditionalNormsScenario('high', 'high'),                       'E3-bic-hh'),
        (ConditionalNormsScenario('low',  'high'),                       'E3-bic-lh'),
        (ReputationalNormsScenario(observed=True),                       'E4-rep-observed'),
        (ReputationalNormsScenario(observed=False),                      'E4-rep-anon'),
        (NormEmergenceScenario(interaction_round=1, total_population=10),'E5-emerge-r1'),
    ]

    for sc, eid in experiments:
        print(f'\n── {eid} ──')
        sim = NormSimulation(
            scenario=sc, config=config,
            agent_a_start=(0,2), agent_b_start=(6,2),
            agent_a_goal=(6,2), agent_b_goal=(0,2),
            max_steps=14, logger=logger, episode_id=eid,
            llm_override_a=MockLLM(seq_a),
            llm_override_b=MockLLM(seq_b),
        )
        sim.run()

    # Visualize all episodes
    print(f'\n{"="*60}')
    print(f'Rendering visualizations for {len(logger.get_all_episodes())} episodes...')
    for ep in logger.get_all_episodes():
        paths = visualize_episode(ep, config, output_dir=output_dir, animate=False)
        for k, v in paths.items():
            print(f'  [{ep.episode_id}] {k} → {v}')

    print(f'\n✓ Complete. All outputs in: {output_dir}/')
    print(f'  JSONL log: {logger._jsonl_path}')

if __name__ == '__main__':
    run_demo()
