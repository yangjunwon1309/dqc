#!/usr/bin/env python3
"""Nested, paired N=1/4 evaluation for a DQC robomimic checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from ml_collections import ConfigDict

from agents import agents
from utils.datasets import CSingleDataset, Dataset
from utils.flax_utils import restore_agent
from utils.robomimic import attach_bc_weights, attach_graph_targets, load_robomimic_fields, make_robomimic_env


def _candidate_batch(agent, observation, episode_idx: int, decision_idx: int, n: int):
    key = jax.random.PRNGKey(0)
    key = jax.random.fold_in(key, int(episode_idx))
    key = jax.random.fold_in(key, int(decision_idx))
    noises = jax.random.normal(key, (32, agent.config['ac_action_dim']))[:n]
    observations = jnp.asarray(observation, dtype=jnp.float32)
    obs_batch = jnp.broadcast_to(observations, (n, *observations.shape))
    actions = jnp.clip(agent.compute_flow_actions(obs_batch, noises), -1.0, 1.0)
    q_heads = agent.network.select('action_critic')(obs_batch, goals=None, actions=actions)
    if agent.config['q_agg'] == 'mean':
        scores = jnp.mean(q_heads, axis=0)
    elif agent.config['q_agg'] == 'min':
        scores = jnp.min(q_heads, axis=0)
    else:
        raise ValueError(f"unsupported DQC q_agg={agent.config['q_agg']!r}")
    return np.asarray(jax.device_get(actions)), np.asarray(jax.device_get(scores)).reshape(-1)


def evaluate_n(agent, env, *, n: int, episodes: int, action_dim: int, horizon: int) -> dict:
    episode_results = []
    for episode_idx in range(episodes):
        observation, _ = env.reset(options={'seed': episode_idx})
        action_queue = []
        decision_idx = 0
        done = False
        length = 0
        while not done:
            if not action_queue:
                actions, scores = _candidate_batch(agent, observation, episode_idx, decision_idx, n)
                selected = int(np.argmax(scores))
                action_queue.extend(actions[selected].reshape(horizon, action_dim))
                decision_idx += 1
            action = np.clip(action_queue.pop(0), -1.0, 1.0)
            observation, _, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            length += 1
        episode_results.append({
            'episode': episode_idx,
            'reset_seed': episode_idx,
            'success': bool(info.get('success', 0)),
            'length': int(length),
        })
        print(f"N={n} seed={episode_idx:02d} success={int(episode_results[-1]['success'])} length={length}", flush=True)

    successes = [row['success'] for row in episode_results]
    success_lengths = [row['length'] for row in episode_results if row['success']]
    return {
        'n': n,
        'episodes': len(episode_results),
        'successes': int(sum(successes)),
        'success_rate': float(np.mean(successes)),
        'success_episode_length_p50': float(np.percentile(success_lengths, 50)) if success_lengths else None,
        'episode_results': episode_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--checkpoint-step', type=int, required=True)
    parser.add_argument('--task', choices=('can', 'square'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--graph-targets', type=Path)
    parser.add_argument('--bc-weights', type=Path)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    flags = json.loads((run_dir / 'flags.json').read_text())
    config = ConfigDict(flags['agent'])
    config.critic_mode = flags['critic_mode']
    config['bc_weight_mode'] = config.get('bc_weight_mode', 'none')
    if flags['task_mode'] != 'robomimic' or flags['env_name'] != f'{args.task}-mh-low_dim':
        raise ValueError('run flags do not describe the requested robomimic task')

    protocol = flags.get('robomimic_protocol', 'legacy_next_observations')
    fields, data = load_robomimic_fields(
        args.task, flags.get('robomimic_dataset_path'), protocol=protocol
    )
    if flags['critic_mode'] == 'graph':
        if args.graph_targets is None:
            raise ValueError('graph evaluation requires --graph-targets')
        attach_graph_targets(fields, args.graph_targets, data.dataset_id,
                             horizon=int(config['backup_horizon']), gamma=float(config['discount']))
    if config.get('bc_weight_mode') == 'graph_adv':
        if args.bc_weights is None:
            raise ValueError('graph_adv evaluation requires --bc-weights for consistent batch construction')
        attach_bc_weights(fields, args.bc_weights, data.dataset_id)

    dataset = Dataset.create(**fields)
    training_view = CSingleDataset(
        dataset, config, robomimic_absorbing_goals=(protocol == 'absorbing_goal')
    )
    sample = training_view.sample(1, idxs=np.asarray([int(training_view.dataset.valid_idxs[0])], dtype=np.int64))
    agent = agents[config['agent_name']].create(0, sample, config)
    agent = restore_agent(agent, str(run_dir), args.checkpoint_step)
    env = make_robomimic_env(args.task, seed=0)
    outputs = [evaluate_n(agent, env, n=n, episodes=args.episodes,
                          action_dim=int(data.actions.shape[-1]),
                          horizon=int(config['policy_chunk_size'])) for n in (1, 4)]
    by_n = {str(row['n']): row for row in outputs}
    left = by_n['1']['episode_results']
    right = by_n['4']['episode_results']
    wins = sum(r['success'] and not l['success'] for l, r in zip(left, right))
    losses = sum(l['success'] and not r['success'] for l, r in zip(left, right))
    result = {
        'task': args.task,
        'method': flags['critic_mode'],
        'run_dir': str(run_dir),
        'checkpoint_step': args.checkpoint_step,
        'reset_seeds': list(range(args.episodes)),
        'candidate_prefixes_nested': True,
        'n_results': outputs,
        'paired_n4_vs_n1': {'wins': int(wins), 'losses': int(losses), 'ties': int(args.episodes - wins - losses)},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    close = getattr(env, 'close', None)
    if callable(close):
        close()
    print(json.dumps({k: v for k, v in result.items() if k != 'n_results'}, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
