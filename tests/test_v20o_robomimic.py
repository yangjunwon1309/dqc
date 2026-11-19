import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agents.dqc import DQCAgent
from main import _validate_graph_target_level
from utils.datasets import CSingleDataset, Dataset
from utils.robomimic import (
    array_content_sha256,
    attach_bc_weights,
    attach_graph_targets,
)


def _small_config(**overrides):
    config = {
        'lr': 1e-3,
        'value_hidden_dims': (8,),
        'actor_hidden_dims': (8,),
        'layer_norm': False,
        'actor_layer_norm': False,
        'num_qs': 2,
        'use_chunk_critic': False,
        'graph_target_level': 'action',
        'backup_horizon': 5,
        'policy_chunk_size': 5,
        'distill_method': 'expectile',
        'kappa_d': 0.5,
        'implicit_backup_type': 'quantile',
        'kappa_b': 0.9,
        'discount': 0.995,
        'tau': 0.005,
        'q_agg': 'mean',
        'flow_steps': 2,
        'best_of_n': 4,
        'critic_mode': 'graph',
        'bc_weight_mode': 'none',
    }
    config.update(overrides)
    return config


def _aligned_fields(n=24, action_dim=7):
    terminals = np.zeros(n, dtype=np.float32)
    terminals[-1] = 1.0
    return {
        'observations': np.arange(n * 3, dtype=np.float32).reshape(n, 3) / 100,
        'next_observations': np.arange(n * 3, dtype=np.float32).reshape(n, 3) / 100 + 0.01,
        'actions': np.arange(n * action_dim, dtype=np.float32).reshape(n, action_dim) / 1000,
        'rewards': np.zeros(n, dtype=np.float32),
        'terminals': terminals,
        'masks': np.ones(n, dtype=np.float32),
        'valids': np.ones(n, dtype=np.float32),
    }


def _target_artifact(path, fields):
    n = len(fields['observations'])
    y = np.full(n, 0.8, dtype=np.float32)
    valid = np.ones(n, dtype=np.bool_)
    loss_mask = valid.copy()
    np.savez(path, y=y, valid=valid, loss_mask=loss_mask)
    path.with_suffix('.json').write_text(json.dumps({
        'schema_version': 'robomimic_v20o_dqc_gamma_pow_v1',
        'dataset_id': 'fixture', 'row_count': n, 'h': 5, 'gamma': 0.995,
        'observations_content_sha256': array_content_sha256(fields['observations']),
        'actions_content_sha256': array_content_sha256(fields['actions']),
        'y_content_sha256': array_content_sha256(y),
        'valid_content_sha256': array_content_sha256(valid),
        'loss_mask_content_sha256': array_content_sha256(loss_mask),
    }))
    return y


def test_v20o_graph_target_row_alignment_and_hash_validation(tmp_path):
    fields = _aligned_fields()
    path = tmp_path / 'targets.npz'
    y = _target_artifact(path, fields)
    metadata = attach_graph_targets(fields, path, 'fixture', horizon=5, gamma=0.995)
    assert metadata['row_count'] == len(fields['observations'])
    np.testing.assert_array_equal(fields['graph_target'], y)
    bad_fields = dict(fields)
    bad_fields['actions'] = fields['actions'][::-1].copy()
    with pytest.raises(ValueError, match='actions row order/hash'):
        attach_graph_targets(bad_fields, path, 'fixture', horizon=5, gamma=0.995)


def test_v20o_awr_weights_validate_hash_and_load_v20l_schema(tmp_path):
    fields = _aligned_fields()
    weights = np.linspace(0, 1, len(fields['observations']), dtype=np.float32)
    path = tmp_path / 'weights.npy'
    np.save(path, weights)
    path.with_suffix('.json').write_text(json.dumps({
        'schema_version': 'robomimic_v20l_graph_adv_weights_v1',
        'dataset_id': 'fixture', 'row_count': len(weights),
        'qc_observations_content_sha256': array_content_sha256(fields['observations']),
        'weights_content_sha256': array_content_sha256(weights),
    }))
    attach_bc_weights(fields, path, 'fixture')
    np.testing.assert_array_equal(fields['bc_weight'], weights)
    fields['observations'] = fields['observations'][::-1].copy()
    with pytest.raises(ValueError, match='observation row order'):
        attach_bc_weights(fields, path, 'fixture')


def test_v20o_direct_graph_uses_five_step_action_critic_without_chunk_path():
    _validate_graph_target_level(_small_config(), 'graph', target_h=5)
    n = 24
    fields = _aligned_fields(n)
    fields.update({
        'graph_target': np.full(n, 0.8, dtype=np.float32),
        'graph_target_valid': np.ones(n, dtype=np.bool_),
        'graph_target_loss_mask': np.ones(n, dtype=np.bool_),
    })
    data = Dataset.create(**fields)
    view = CSingleDataset(data, {'backup_horizon': 5, 'discount': 0.995, 'critic_mode': 'graph'})
    batch = view.sample(2, idxs=np.asarray([0, 1], dtype=np.int64))
    agent = DQCAgent.create(0, batch, _small_config())
    assert 'modules_chunk_critic' not in agent.network.params
    loss, _ = agent.action_critic_loss(batch, agent.network.params, jax.random.PRNGKey(1))
    assert np.isfinite(float(loss))


def test_v20o_unweighted_actor_loss_matches_legacy_formula():
    n = 24
    fields = _aligned_fields(n)
    data = Dataset.create(**fields)
    view = CSingleDataset(data, {'backup_horizon': 5, 'discount': 0.995, 'critic_mode': 'td'})
    batch = view.sample(3, idxs=np.asarray([0, 1, 2], dtype=np.int64))
    config = _small_config(critic_mode='td', graph_target_level='chunk', bc_weight_mode='none')
    agent = DQCAgent.create(5, batch, config)
    rng = jax.random.PRNGKey(13)
    actual, _ = agent.actor_loss(batch, agent.network.params, rng)
    _, x_rng, t_rng, _ = jax.random.split(rng, 4)
    batch_size = batch['actions'].shape[0]
    x0 = jax.random.normal(x_rng, (batch_size, config['ac_action_dim']))
    x1 = batch['high_value_action_chunks'][..., :config['ac_action_dim']]
    t = jax.random.uniform(t_rng, (batch_size, 1))
    xt = (1 - t) * x0 + t * x1
    pred = agent.network.select('actor_bc')(batch['observations'], actions=xt, times=t, params=agent.network.params)
    expected = jnp.mean(jnp.mean(jnp.square(pred - (x1 - x0)), axis=-1) * batch['valids'][..., 4])
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)


def test_v20o_td_h25_policy_chunk5_uses_valid_mask_at_step_four():
    n = 60
    fields = _aligned_fields(n)
    fields['observations'] = np.zeros((n, 6), dtype=np.float32)
    fields['next_observations'] = np.zeros((n, 6), dtype=np.float32)
    fields['actions'] = np.zeros((n, 7), dtype=np.float32)
    data = Dataset.create(**fields)
    config = {
        **_small_config(critic_mode='td', graph_target_level='chunk', use_chunk_critic=True),
        'backup_horizon': 25,
        'policy_chunk_size': 5,
        'value_hidden_dims': (8,),
        'actor_hidden_dims': (8,),
    }
    view = CSingleDataset(data, {'backup_horizon': 25, 'discount': 0.995, 'critic_mode': 'td'})
    batch = view.sample(2, idxs=np.asarray([0, 1], dtype=np.int64))
    agent = DQCAgent.create(8, batch, config)
    assert batch['valids'].shape == (2, 25)
    updated, info = agent.update(batch)
    assert np.isfinite(float(info['actor/bc_flow_loss']))
    assert int(updated.network.step) > int(agent.network.step)
