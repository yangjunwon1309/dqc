from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from functools import partial

from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import GCValue, MLP, ActorVectorField, ActorAdaLNZeroVectorField


def actor_warmup_cosine_lr(step, peak_lr=3e-4, warmup_steps=500,
                           total_steps=300_000):
    """Linear warmup followed by cosine decay to zero, shared by actor and critic."""
    step = jnp.minimum(jnp.asarray(step, dtype=jnp.float32), float(total_steps))
    warmup = float(warmup_steps)
    total = float(total_steps)
    peak = float(peak_lr)
    return jnp.where(
        step < warmup,
        peak * step / warmup,
        peak * 0.5 * (1.0 + jnp.cos(jnp.pi * (step - warmup) / (total - warmup))),
    )


def _make_actor_critic_optimizer(params, config):
    """Build the DQC optimizer with independent opt-in actor and critic schedules."""
    actor_schedule_kind = config.get('actor_lr_schedule', 'constant')
    critic_schedule_kind = config.get('critic_lr_schedule', 'constant')
    if actor_schedule_kind not in ('constant', 'warmup_cosine_500_300000'):
        raise ValueError(
            "agent.actor_lr_schedule must be 'constant' or 'warmup_cosine_500_300000'"
        )
    if critic_schedule_kind not in ('constant', 'warmup_cosine'):
        raise ValueError(
            "agent.critic_lr_schedule must be 'constant' or 'warmup_cosine'"
        )
    if actor_schedule_kind == 'constant' and critic_schedule_kind == 'constant':
        return optax.adam(learning_rate=config['lr'])
    if 'modules_actor_bc' not in params:
        raise ValueError('scheduled DQC optimizer requires modules_actor_bc parameters')
    labels = jax.tree_util.tree_map(lambda _: 'critic', params)
    frozen_labels = isinstance(labels, flax.core.FrozenDict)
    if frozen_labels:
        labels = flax.core.unfreeze(labels)
    labels['modules_actor_bc'] = jax.tree_util.tree_map(
        lambda _: 'actor', params['modules_actor_bc']
    )
    if frozen_labels:
        labels = flax.core.freeze(labels)
    if actor_schedule_kind == 'warmup_cosine_500_300000':
        actor_lr = lambda count: actor_warmup_cosine_lr(
            count, peak_lr=float(config['lr']), warmup_steps=500, total_steps=300_000
        )
        actor_optimizer = optax.adam(learning_rate=actor_lr)
    else:
        actor_optimizer = optax.adam(learning_rate=config['lr'])
    if critic_schedule_kind == 'warmup_cosine':
        critic_lr = lambda count: actor_warmup_cosine_lr(
            count, peak_lr=float(config['lr']), warmup_steps=500, total_steps=300_000
        )
        critic_optimizer = optax.adam(learning_rate=critic_lr)
    else:
        critic_optimizer = optax.adam(learning_rate=config['lr'])
    return optax.multi_transform(
        {
            'actor': actor_optimizer,
            'critic': critic_optimizer,
        },
        labels,
    )

def apply_bfn(sample_fn, score_fn, n):
    def fn(rng):
        y = jax.vmap(sample_fn)(jax.random.split(rng, n))
        scores = jax.vmap(score_fn)(y)
        indices = jnp.argmax(scores, axis=0)
        y_reshaped = y.reshape((n, -1, y.shape[-1]))
        batch_size = y_reshaped.shape[1]
        indices_reshaped = indices.reshape(-1)
        y_out = y_reshaped[indices_reshaped, jnp.arange(batch_size)].reshape((y.shape[1:]))
        return y_out
    return fn


def _validate_agent_config(config):
    level = config.get('graph_target_level', 'chunk')
    if level not in ('chunk', 'action'):
        raise ValueError("agent.graph_target_level must be 'chunk' or 'action'")
    if level == 'action':
        if config.get('critic_mode', 'td') != 'graph':
            raise ValueError("agent.graph_target_level='action' requires --critic_mode=graph")
        if config.get('use_chunk_critic', True):
            raise ValueError("agent.graph_target_level='action' requires use_chunk_critic=False")
        if (int(config['backup_horizon']) != 5
                or int(config['policy_chunk_size']) != 5):
            raise ValueError(
                "agent.graph_target_level='action' requires "
                'backup_horizon=policy_chunk_size=5'
            )
    if config.get('critic_ema', False) and config.get('critic_mode', 'td') != 'graph':
        raise ValueError('agent.critic_ema=True currently requires critic_mode=graph')
    bc_weight_mode = config.get('bc_weight_mode', 'none')
    if bc_weight_mode not in ('none', 'graph_adv', 'external', 'gsr'):
        raise ValueError("agent.bc_weight_mode must be 'none', 'graph_adv', 'external', or 'gsr'")
    if bc_weight_mode == 'graph_adv' and config.get('critic_mode', 'td') != 'graph':
        raise ValueError("agent.bc_weight_mode='graph_adv' requires --critic_mode=graph")
    if bc_weight_mode == 'gsr' and config.get('critic_mode', 'td') != 'graph':
        raise ValueError("agent.bc_weight_mode='gsr' requires --critic_mode=graph")

class DQCAgent(flax.struct.PyTreeNode):
    """Decoupled Q-chunking"""

    rng: Any
    network: Any
    config: Any = nonpytree_field()
    ema_actor_params: Any = None
    ema_updates: Any = 0

    @staticmethod
    def ema_decay(n, update_after_step=0, inv_gamma=1.0, power=0.75,
                  min_value=0.0, max_value=0.9999):
        """Diffusion Policy's EMA warmup schedule, indexed from zero."""
        step = jnp.maximum(0, jnp.asarray(n) - update_after_step - 1)
        value = 1.0 - jnp.power(1.0 + step / inv_gamma, -power)
        return jnp.where(
            step <= 0,
            0.0,
            jnp.clip(value, min_value, max_value),
        )

    @staticmethod
    def sample_adaln_flow_times(rng, batch_size):
        u = jax.random.beta(rng, 1.5, 1.0, (batch_size, 1))
        return 0.999 * (1.0 - u)

    @staticmethod
    def bce_loss(pred_logit, target):
        """Compute the BCE loss."""
        log_pred = jax.nn.log_sigmoid(pred_logit)
        log_not_pred = jax.nn.log_sigmoid(-pred_logit)
        loss = -(log_pred * target + log_not_pred * (1 - target))
        return loss

    def chunk_critic_loss(self, batch, grad_params, rng):
        """Compute the chunk critic loss."""
        rng, _ = jax.random.split(rng)

        if self.config.get('critic_mode', 'td') == 'graph':
            if 'graph_target' not in batch:
                raise ValueError('graph-mode DQC batch is missing graph_target')
            target_v = jnp.asarray(batch['graph_target'], dtype=jnp.float32)
            mask = jnp.asarray(batch.get('graph_target_loss_mask', batch['graph_target_valid']), dtype=jnp.float32)
        else:
            next_v = self.network.select('value')(
                batch['high_value_next_observations'], goals=batch['high_value_goals']
            )
            next_v = jax.nn.sigmoid(next_v)
            target_v = batch['high_value_rewards'] + \
                (self.config['discount'] ** batch['high_value_backup_horizon']) * batch['high_value_masks'] * next_v
            target_v = jnp.clip(target_v, 0, 1)
            mask = jnp.ones_like(target_v)

        q_logit = self.network.select('chunk_critic')(
            batch['observations'], goals=batch['high_value_goals'], 
            actions=batch['high_value_action_chunks'], params=grad_params)
        q = jax.nn.sigmoid(q_logit)
        per_row_loss = self.bce_loss(q_logit, target_v)
        if self.config.get('critic_mode', 'td') == 'graph':
            mask = jnp.broadcast_to(mask, per_row_loss.shape)
            critic_loss = (per_row_loss * mask).sum() / jnp.maximum(mask.sum(), 1.0)
        elif 'high_value_critic_valids' in batch:
            mask = jnp.broadcast_to(
                jnp.asarray(batch['high_value_critic_valids'], dtype=jnp.float32),
                per_row_loss.shape,
            )
            critic_loss = (per_row_loss * mask).sum() / jnp.maximum(mask.sum(), 1.0)
        else:
            critic_loss = per_row_loss.mean()

        return critic_loss, {
            'critic_loss': critic_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
            'q_logit_mean': q_logit.mean(),
            'q_logit_max': q_logit.max(),
            'q_logit_min': q_logit.min(),
        }

    def action_critic_loss(self, batch, grad_params, rng):
        """Compute the action critic loss."""

        graph_action_target = (
            self.config.get('critic_mode', 'td') == 'graph'
            and self.config.get('graph_target_level', 'chunk') == 'action'
        )
        if graph_action_target:
            _validate_agent_config(self.config)
            if 'graph_target' not in batch or 'graph_target_loss_mask' not in batch:
                raise ValueError(
                    'action-level graph batch requires graph_target and graph_target_loss_mask'
                )
            target_v = jnp.asarray(batch['graph_target'], dtype=jnp.float32)
            mask = jnp.asarray(batch['graph_target_loss_mask'], dtype=jnp.float32)
            q_logit = self.network.select('action_critic')(
                batch['observations'],
                goals=batch['high_value_goals'],
                actions=batch['high_value_action_chunks'][..., :self.config['ac_action_dim']],
                params=grad_params,
            )
            q = jax.nn.sigmoid(q_logit)
            per_row_loss = self.bce_loss(q_logit, target_v)
            mask = jnp.broadcast_to(mask, per_row_loss.shape)
            critic_loss = (per_row_loss * mask).sum() / jnp.maximum(mask.sum(), 1.0)
            return critic_loss, {
                'critic_loss': critic_loss,
                'q_mean': q.mean(),
                'q_max': q.max(),
                'q_min': q.min(),
                'q_logit_mean': q_logit.mean(),
                'q_logit_max': q_logit.max(),
                'q_logit_min': q_logit.min(),
            }

        if self.config["use_chunk_critic"]:
            target_v = self.network.select('chunk_critic')(batch['observations'], goals=batch['high_value_goals'], actions=batch['high_value_action_chunks'])
            target_v = jax.nn.sigmoid(target_v)
        else:
            next_v = self.network.select('value')(batch['high_value_next_observations'], 
                goals=batch['high_value_goals'])
            next_v = jax.nn.sigmoid(next_v)
            
            target_v = batch['high_value_rewards'] + (self.config['discount'] ** batch['high_value_backup_horizon']) * batch['high_value_masks'] * next_v
            target_v = jnp.clip(target_v, 0, 1)

        q_logit = self.network.select('action_critic')(batch['observations'], goals=batch['high_value_goals'], 
            actions=batch['high_value_action_chunks'][..., :self.config["ac_action_dim"]], params=grad_params)
        
        q = jax.nn.sigmoid(q_logit)
        clipped_target_v = jnp.clip(target_v, 1e-5, 1. - 1e-5)
        target_v_logit = jnp.log(clipped_target_v) - jnp.log(1. - clipped_target_v)
        
        weight = jnp.where(target_v >= q, self.config['kappa_d'], (1 - self.config['kappa_d']))

        policy_valid = batch['valids'][..., self.config['policy_chunk_size'] - 1]
        if self.config["distill_method"] == "expectile":
            critic_loss = (weight * self.bce_loss(q_logit, target_v) * policy_valid).mean()
        elif self.config["distill_method"] == "quantile":
            critic_loss = (weight * jnp.abs(q_logit - target_v_logit) * policy_valid).mean()
        else:
            raise NotImplementedError

        total_loss = critic_loss
        info = {'critic_loss': critic_loss, 'q_mean': q.mean(), 'q_max': q.max(), 'q_min': q.min()}
        
        if self.config.get('critic_mode', 'td') == 'graph':
            return total_loss, info

        ex_actions = batch['high_value_action_chunks'][..., :self.config["ac_action_dim"]]
        
        ex_qs = self.network.select('target_action_critic')(batch['observations'], goals=batch['high_value_goals'], 
            actions=ex_actions)
        ex_qs = jax.nn.sigmoid(ex_qs)

        if self.config['q_agg'] == "mean":
            ex_q = ex_qs.mean(axis=0)
        else:
            ex_q = ex_qs.min(axis=0)

        ex_q_logit = jnp.log(ex_q) - jnp.log(1. - ex_q)

        v_logit = self.network.select('value')(batch["observations"], goals=batch["high_value_goals"], params=grad_params)

        v = jax.nn.sigmoid(v_logit)
        
        if self.config["implicit_backup_type"] == "expectile":
            weight = jnp.where(ex_q >= v, self.config['kappa_b'], (1 - self.config['kappa_b']))
            value_loss = (weight * self.bce_loss(v_logit, ex_q) * policy_valid).mean()

        elif self.config["implicit_backup_type"] == "quantile":
            weight = jnp.where(ex_q >= v, self.config['kappa_b'], (1 - self.config['kappa_b']))
            value_loss = (weight * jnp.abs(v_logit - ex_q_logit) * policy_valid).mean()
            
        else:
            raise NotImplementedError
        
        total_loss += value_loss
        info.update({"value_loss": value_loss, "adv": (ex_q - v).mean(), "v_mean": v.mean(), "v_max": v.max(), "v_min": v.min()})

        return total_loss, info

    def actor_loss(self, batch, grad_params, rng):
        batch_size, action_dim = batch['actions'].shape
        rng, x_rng, t_rng, _ = jax.random.split(rng, 4)
        
        # BC flow loss.
        actor_action_dim = int(self.config.get('actor_action_dim', self.config['ac_action_dim']))
        x_0 = jax.random.normal(x_rng, (batch_size, actor_action_dim))
        x_1 = batch['high_value_action_chunks'][..., :actor_action_dim]
        if self.config.get('actor_type', 'flow') == 'adaln_zero':
            t = self.sample_adaln_flow_times(t_rng, batch_size)
        else:
            t = jax.random.uniform(t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1
        vel = x_1 - x_0

        pred = self.network.select('actor_bc')(batch['observations'], actions=x_t, times=t, params=grad_params)
        if self.config.get('actor_type', 'flow') == 'adaln_zero':
            pred = pred.reshape((batch_size, int(self.config['actor_pred_horizon']), action_dim))
            vel = vel.reshape((batch_size, int(self.config['actor_pred_horizon']), action_dim))
            step_loss = jnp.mean(jnp.square(pred - vel), axis=-1)
            step_valid = jnp.asarray(
                batch.get('actor_action_valids', jnp.ones_like(step_loss)), dtype=jnp.float32
            )
            row_loss = jnp.mean(step_loss * step_valid, axis=-1)
        else:
            row_loss = jnp.mean(jnp.square(pred - vel), axis=-1)
        policy_valid = batch['valids'][..., self.config['policy_chunk_size'] - 1]
        weight_mode = self.config.get('bc_weight_mode', 'none')
        if weight_mode in ('graph_adv', 'external', 'gsr'):
            if 'bc_weight' not in batch:
                raise ValueError("graph_adv BC mode requires row-aligned 'bc_weight'")
            row_weight = jnp.asarray(batch['bc_weight'], dtype=jnp.float32)
        else:
            row_weight = jnp.ones_like(row_loss)
        bc_flow_loss = jnp.mean(row_loss * row_weight * policy_valid)
        
        return bc_flow_loss, {"bc_flow_loss": bc_flow_loss}

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Compute the total loss."""
        info = {}
        rng = rng if rng is not None else self.rng

        rng, actor_rng, action_critic_rng, chunk_critic_rng = jax.random.split(rng, 4)

        if self.config.get('critic_mode', 'td') == 'bc':
            actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
            for k, v in actor_info.items():
                info[f'actor/{k}'] = v
            return actor_loss, info

        if self.config["use_chunk_critic"]:
            chunk_critic_loss, chunk_critic_info = self.chunk_critic_loss(batch, grad_params, chunk_critic_rng)
            for k, v in chunk_critic_info.items():
                info[f'chunk_critic/{k}'] = v

        action_critic_loss, action_critic_info = self.action_critic_loss(batch, grad_params, action_critic_rng)
        for k, v in action_critic_info.items():
            info[f'action_critic/{k}'] = v

        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        for k, v in actor_info.items():
            info[f'actor/{k}'] = v

        loss = (chunk_critic_loss if self.config["use_chunk_critic"] else 0) + action_critic_loss + actor_loss
        return loss, info

    def target_update(self, network, module_name):
        """Update the target network."""
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @staticmethod
    def _update(self, batch):
        """Update the agent and return a new agent with information dictionary."""
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        if self.config.get('critic_mode', 'td') == 'td':
            self.target_update(new_network, 'action_critic')
        if self.config.get('critic_ema', False):
            # In graph mode the target action critic is not used by the loss. Reuse
            # its existing checkpointed parameter tree as the evaluation EMA so
            # legacy checkpoint structure remains compatible.
            was_frozen = isinstance(new_network.params, flax.core.FrozenDict)
            params = flax.core.unfreeze(new_network.params) if was_frozen else dict(new_network.params)
            current = params['modules_action_critic']
            ema = params['modules_target_action_critic']
            decay = self.ema_decay(new_network.step - 1)
            params['modules_target_action_critic'] = jax.tree_util.tree_map(
                lambda old, value: decay * old + (1.0 - decay) * value,
                ema,
                current,
            )
            new_network = new_network.replace(
                params=flax.core.freeze(params) if was_frozen else params
            )
            info['critic/ema_decay'] = decay
        ema_actor_params = self.ema_actor_params
        ema_updates = self.ema_updates
        if self.config.get('actor_type', 'flow') == 'adaln_zero':
            decay = self.ema_decay(ema_updates)
            current_actor_params = new_network.params['modules_actor_bc']
            if ema_actor_params is None:
                ema_actor_params = current_actor_params
            else:
                ema_actor_params = jax.tree_util.tree_map(
                    lambda ema, current: decay * ema + (1.0 - decay) * current,
                    ema_actor_params,
                    current_actor_params,
                )
            ema_updates = ema_updates + 1
            info['actor/ema_decay'] = decay

        return self.replace(
            network=new_network,
            rng=new_rng,
            ema_actor_params=ema_actor_params,
            ema_updates=ema_updates,
        ), info
    
    @jax.jit
    def update(self, batch):
        return self._update(self, batch)

    @jax.jit
    def batch_update(self, batch):
        """Update the agent and return a new agent with information dictionary."""
        # update_size = batch["observations"].shape[0]
        agent, infos = jax.lax.scan(self._update, self, batch)
        return agent, jax.tree_util.tree_map(lambda x: x.mean(), infos)

    @partial(jax.jit, static_argnames="best_of_n_override")
    def sample_actions(
        self,
        observations,
        goals=None,
        seed=None,
        best_of_n_override=None,
    ):

        """Sample actions from the actor."""
        actor_params = self.network.params
        if self.config.get('actor_type', 'flow') == 'adaln_zero':
            actor_params = {**self.network.params, 'modules_actor_bc': self.ema_actor_params}

        def sample_fn(key):
            noises = jax.random.normal(
                key,
                (*observations.shape[: -len(self.config['ob_dims'])],
                 int(self.config.get('actor_action_dim', self.config['ac_action_dim']))),
            )
            actions = self.compute_flow_actions(observations, noises, actor_params=actor_params)
            return actions

        if self.config.get('critic_mode', 'td') == 'bc':
            count = self.config["best_of_n"] if best_of_n_override is None else best_of_n_override
            keys = jax.random.split(seed, count)
            proposals = jax.vmap(sample_fn)(keys)
            return proposals[0][..., :self.config['ac_action_dim']]
        
        def score_fn(actions):
            actions = actions[..., :self.config['ac_action_dim']]
            if self.config["q_agg"] == "mean":
                q = self.network.select("action_critic")(observations, goals=goals, actions=actions).mean(axis=0)
            elif self.config["q_agg"] == "min":
                q = self.network.select("action_critic")(observations, goals=goals, actions=actions).min(axis=0)
            return q

        bfn_sample_fn = apply_bfn(sample_fn, score_fn, self.config["best_of_n"] if best_of_n_override is None else best_of_n_override)
        return bfn_sample_fn(seed)[..., :self.config['ac_action_dim']]

    @partial(jax.jit, static_argnames="best_of_n_override")
    def sample_actions_with_scores(
        self,
        observations,
        goals=None,
        seed=None,
        best_of_n_override=None,
    ):
        """Sample and select candidates, returning the scores used for selection."""
        actor_params = self.network.params
        if self.config.get('actor_type', 'flow') == 'adaln_zero':
            actor_params = {**self.network.params, 'modules_actor_bc': self.ema_actor_params}

        count = self.config['best_of_n'] if best_of_n_override is None else best_of_n_override
        action_dim = int(self.config['ac_action_dim'])

        def sample_fn(key):
            noises = jax.random.normal(
                key,
                (*observations.shape[: -len(self.config['ob_dims'])],
                 int(self.config.get('actor_action_dim', self.config['ac_action_dim']))),
            )
            return self.compute_flow_actions(observations, noises, actor_params=actor_params)

        keys = jax.random.split(seed, count)
        proposals = jax.vmap(sample_fn)(keys)
        candidate_prefixes = proposals[..., :action_dim]

        if self.config.get('critic_mode', 'td') == 'bc':
            scores = jnp.zeros((count, *proposals.shape[1:-1]))
            indices = jnp.zeros(proposals.shape[1:-1], dtype=jnp.int32)
        else:
            def score_fn(actions):
                actions = actions[..., :action_dim]
                logits = self.network.select('action_critic')(
                    observations, goals=goals, actions=actions
                )
                if self.config['q_agg'] == 'mean':
                    return logits.mean(axis=0)
                if self.config['q_agg'] == 'min':
                    return logits.min(axis=0)
                raise ValueError(f"unsupported q_agg: {self.config['q_agg']}")

            scores = jax.vmap(score_fn)(proposals)
            indices = jnp.argmax(scores, axis=0)

        # Match apply_bfn's candidate/batch flattening and gather order exactly.
        flat_proposals = proposals.reshape((count, -1, proposals.shape[-1]))
        flat_indices = indices.reshape(-1)
        batch_indices = jnp.arange(flat_proposals.shape[1])
        selected = flat_proposals[flat_indices, batch_indices].reshape(proposals.shape[1:])
        return selected[..., :action_dim], candidate_prefixes, scores, indices

    @partial(jax.jit, static_argnames="best_of_n_override")
    def sample_actions_with_scores_and_proposals(
        self,
        observations,
        goals=None,
        seed=None,
        best_of_n_override=None,
    ):
        """Return selected actions, scores, and full actor proposals.

        Sampling and critic scoring intentionally mirror
        ``sample_actions_with_scores`` so callers can use the full actor
        prediction while preserving its candidate and score ordering.
        """
        actor_params = self.network.params
        if self.config.get('actor_type', 'flow') == 'adaln_zero':
            actor_params = {**self.network.params, 'modules_actor_bc': self.ema_actor_params}

        count = self.config['best_of_n'] if best_of_n_override is None else best_of_n_override
        action_dim = int(self.config['ac_action_dim'])

        def sample_fn(key):
            noises = jax.random.normal(
                key,
                (*observations.shape[: -len(self.config['ob_dims'])],
                 int(self.config.get('actor_action_dim', self.config['ac_action_dim']))),
            )
            return self.compute_flow_actions(observations, noises, actor_params=actor_params)

        keys = jax.random.split(seed, count)
        proposals = jax.vmap(sample_fn)(keys)
        candidate_prefixes = proposals[..., :action_dim]

        if self.config.get('critic_mode', 'td') == 'bc':
            scores = jnp.zeros((count, *proposals.shape[1:-1]))
            indices = jnp.zeros(proposals.shape[1:-1], dtype=jnp.int32)
        else:
            def score_fn(actions):
                actions = actions[..., :action_dim]
                logits = self.network.select('action_critic')(
                    observations, goals=goals, actions=actions
                )
                if self.config['q_agg'] == 'mean':
                    return logits.mean(axis=0)
                if self.config['q_agg'] == 'min':
                    return logits.min(axis=0)
                raise ValueError(f"unsupported q_agg: {self.config['q_agg']}")

            scores = jax.vmap(score_fn)(proposals)
            indices = jnp.argmax(scores, axis=0)

        flat_proposals = proposals.reshape((count, -1, proposals.shape[-1]))
        flat_indices = indices.reshape(-1)
        batch_indices = jnp.arange(flat_proposals.shape[1])
        selected = flat_proposals[flat_indices, batch_indices].reshape(proposals.shape[1:])
        return selected[..., :action_dim], candidate_prefixes, scores, indices, proposals

    @jax.jit
    def compute_flow_actions(
        self,
        observations,
        noises,
        goals=None,
        actor_params=None,
    ):
        # assert goals is not None
        actions = noises
        for i in range(self.config['flow_steps']):
            t = jnp.full((*observations.shape[:-1], 1), i / self.config['flow_steps'])
            vels = self.network.select("actor_bc")(
                observations, actions=actions, goals=goals, times=t,
                is_encoded=True, params=actor_params,
            )
            actions = actions + vels / self.config['flow_steps']
        actions = jnp.clip(actions, -1, 1)
        return actions

    @classmethod
    def create(
        cls,
        seed,
        example_batch,
        config,
    ):
        """Create a new agent.

        Args:
            seed: Random seed.
            example_batch: Example batch.
            config: Configuration dictionary.
        """
        _validate_agent_config(config)
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_observations = example_batch['observations']
        ex_actions = example_batch['actions']
        ex_action_chunks = example_batch['high_value_action_chunks']
        ex_goals = example_batch['high_value_goals']
        ex_times = ex_actions[..., :1]
        ob_dims = ex_observations.shape[1:]
        action_dim = ex_actions.shape[-1]

        ac_action_dim = config["policy_chunk_size"] * action_dim
        ex_action_low_chunks = example_batch['high_value_action_chunks'][..., :ac_action_dim]
        actor_pred_horizon = int(config.get('actor_pred_horizon', config['policy_chunk_size']))
        actor_action_dim = actor_pred_horizon * action_dim
        ex_actor_action_chunks = example_batch['high_value_action_chunks'][..., :actor_action_dim]

        # Define critic and actor networks.
        chunk_critic_def = GCValue(
            hidden_dims=config['value_hidden_dims'],
            mlp_class=MLP,
            layer_norm=config['layer_norm'],
            num_ensembles=config['num_qs'],
        )

        value_def = GCValue(
            hidden_dims=config['value_hidden_dims'],
            mlp_class=MLP,
            layer_norm=config['layer_norm'],
            num_ensembles=1,
        )

        action_critic_def = GCValue(
            hidden_dims=config['value_hidden_dims'],
            mlp_class=MLP,
            layer_norm=config['layer_norm'],
            num_ensembles=config['num_qs'],
        )
        target_action_critic_def = GCValue(
            hidden_dims=config['value_hidden_dims'],
            mlp_class=MLP,
            layer_norm=config['layer_norm'],
            num_ensembles=config['num_qs'],
        )

        if config.get('actor_type', 'flow') == 'adaln_zero':
            if actor_pred_horizon < int(config['policy_chunk_size']):
                raise ValueError('actor_pred_horizon must be >= policy_chunk_size')
            actor_bc_flow_def = ActorAdaLNZeroVectorField(
                hidden_dim=int(config['actor_hidden_dims'][-1]),
                action_dim=actor_action_dim,
            )
        elif config.get('actor_type', 'flow') == 'flow':
            actor_bc_flow_def = ActorVectorField(
                hidden_dims=config['actor_hidden_dims'],
                action_dim=ac_action_dim,
                layer_norm=config['actor_layer_norm'],
            )
            actor_pred_horizon = int(config['policy_chunk_size'])
            actor_action_dim = ac_action_dim
        else:
            raise ValueError("agent.actor_type must be 'flow' or 'adaln_zero'")
        ex_actor_action_chunks = example_batch['high_value_action_chunks'][..., :actor_action_dim]

        network_info = dict(
            actor_bc=(actor_bc_flow_def, (ex_observations, None, ex_actor_action_chunks, ex_times)),  # unconditional BC
        )
        if config.get('critic_mode', 'td') != 'bc':
            network_info.update(dict(
                action_critic=(action_critic_def, (ex_observations, ex_goals, ex_action_low_chunks)),
                target_action_critic=(target_action_critic_def, (ex_observations, ex_goals, ex_action_low_chunks)),
            ))
            if config["use_chunk_critic"]:
                network_info.update(dict(chunk_critic=(chunk_critic_def, (ex_observations, ex_goals, ex_action_chunks))))
            network_info.update(dict(value=(value_def, (ex_observations, ex_goals))))

        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_params = network_def.init(init_rng, **network_args)['params']
        network_tx = _make_actor_critic_optimizer(network_params, config)
        network = TrainState.create(network_def, network_params, tx=network_tx)

        params = network.params

        if 'modules_action_critic' in params:
            params['modules_target_action_critic'] = params['modules_action_critic']
        
        config['ob_dims'] = ob_dims
        config["action_dim"] = action_dim
        config["ac_action_dim"] = ac_action_dim
        config["actor_pred_horizon"] = actor_pred_horizon
        config["actor_action_dim"] = actor_action_dim

        ema_actor_params = params['modules_actor_bc'] if config.get('actor_type', 'flow') == 'adaln_zero' else None
        return cls(
            rng,
            network=network,
            config=flax.core.FrozenDict(**config),
            ema_actor_params=ema_actor_params,
            ema_updates=0,
        )


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name='dqc',   # Agent name.
            lr=3e-4,            # Learning rate.
            
            ob_dims=ml_collections.config_dict.placeholder(list),   # Observation dimensions (will be set automatically).
            action_dim=ml_collections.config_dict.placeholder(int), # Action dimension (will be set automatically).
            
            batch_size=4096,  # Batch size.
            actor_hidden_dims=(1024, 1024, 1024, 1024),  # Policy network hidden dimensions.
            value_hidden_dims=(1024, 1024, 1024, 1024),  # Value network hidden dimensions.
            layer_norm=True,        # Whether to use layer normalization for the critic(s).
            actor_layer_norm=True,  # Whether to use layer normalization for the policy.
            
            discount=0.999, # Discount factor.
            tau=0.005,      # Target network update rate.
            num_qs=2,       # Number of Q ensembles.
            q_agg='mean',   # Aggregation function for Q values
            flow_steps=10,  # Number of flow steps for the policy.
            
            # Dataset hyperparameters.
            dataset_class='CGCDataset', # Dataset class name.
            value_p_curgoal=0.2,        # Probability of using the current state as the value goal.
            value_p_trajgoal=0.5,       # Probability of using a future state in the same trajectory as the value goal.
            value_p_randomgoal=0.3,     # Probability of using a random state as the value goal.
            value_geom_sample=False,    # Whether to use geometric sampling for future value goals.
            
            # DQC horizon parameters
            use_chunk_critic=True,      # Whether or not to use a separate chunked critic
            graph_target_level='chunk', # Graph target regresses chunk or action critic.
            backup_horizon=25,          # Backing up value from a couple of steps in the future. 
                                        #   Same as the critic chunk size if use_chunk_critic is True.
            policy_chunk_size=1,        # Policy chunk size.
            
            # DQC backup and distillation parameters
            distill_method="expectile",         # Implicit maximization loss for training the distilled critic
            kappa_d=0.5,                        # Implicit coefficient for distillation

            implicit_backup_type="quantile",    # Implicit maximization loss for implicit value backup
            kappa_b=0.9,                        # Implicit value backup coefficient

            best_of_n=32,                       # Best-of-N policy extraction
            bc_weight_mode='gsr',               # Default robomimic graph actor weights; AWR is explicit graph_adv.
            actor_type='flow',                  # Flow actor or AdaLN-Zero residual flow actor.
            actor_pred_horizon=0,               # 0 uses policy_chunk_size; AdaLN-Zero can predict longer chunks.
            actor_lr_schedule='constant',       # Optional actor schedule; independent of critic schedule.
            critic_lr_schedule='constant',      # Optional critic schedule: constant or warmup_cosine.
            critic_ema=False,                   # Store a graph-mode evaluation EMA in target_action_critic.
        )
    )
    return config
