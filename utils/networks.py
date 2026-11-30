from typing import Any, Optional, Sequence

import distrax
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp


def default_init(scale=1.0):
    """Default kernel initializer."""
    return nn.initializers.variance_scaling(scale, 'fan_avg', 'uniform')


def ensemblize(cls, num_qs, in_axes=None, out_axes=0, **kwargs):
    """Ensemblize a module."""
    return nn.vmap(
        cls,
        variable_axes={'params': 0, 'intermediates': 0},
        split_rngs={'params': True},
        in_axes=in_axes,
        out_axes=out_axes,
        axis_size=num_qs,
        **kwargs,
    )

class MLP(nn.Module):
    """Multi-layer perceptron.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        activations: Activation function.
        activate_final: Whether to apply activation to the final layer.
        kernel_init: Kernel initializer.
        layer_norm: Whether to apply layer normalization.
    """

    hidden_dims: Sequence[int]
    activations: Any = nn.gelu
    activate_final: bool = False
    kernel_init: Any = default_init()
    layer_norm: bool = False

    @nn.compact
    def __call__(self, x):
        for i, size in enumerate(self.hidden_dims):
            x = nn.Dense(size, kernel_init=self.kernel_init)(x)
            if i + 1 < len(self.hidden_dims) or self.activate_final:
                x = self.activations(x)
                if self.layer_norm:
                    x = nn.LayerNorm()(x)
            if i == len(self.hidden_dims) - 2:
                self.sow('intermediates', 'feature', x)
        return x

class GCValue(nn.Module):
    """Goal-conditioned value/critic function.

    This module can be used for both value V(s, g) and critic Q(s, a, g) functions.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        output_dim: Output dimension (set to None for scalar output).
        layer_norm: Whether to apply layer normalization.
        num_ensembles: Number of ensemble components.
        gc_encoder: Optional GCEncoder module to encode the inputs.
    """

    hidden_dims: Sequence[int]
    output_dim: int = None
    mlp_class: Any = MLP
    layer_norm: bool = True
    num_ensembles: int = 2
    gc_encoder: nn.Module = None

    def setup(self):
        mlp_class = self.mlp_class
        if self.num_ensembles > 1:
            mlp_class = ensemblize(mlp_class, self.num_ensembles)
        output_dim = self.output_dim if self.output_dim is not None else 1
        value_net = mlp_class((*self.hidden_dims, output_dim), activate_final=False, layer_norm=self.layer_norm)

        self.value_net = value_net

    def __call__(self, observations, goals=None, actions=None, is_encoded=False):
        """Return the value/critic function.

        Args:
            observations: Observations.
            goals: Goals (optional).
            actions: Actions (optional).
        """
        if not is_encoded and self.gc_encoder is not None:
            if goals is None:
                inputs = [self.gc_encoder(observations)]
            else:
                inputs = [self.gc_encoder(observations, goals)]
        else:
            inputs = [observations]
            if not is_encoded and goals is not None:
                inputs.append(goals)
        if actions is not None:
            inputs.append(actions)
        inputs = jnp.concatenate(inputs, axis=-1)

        v = self.value_net(inputs)
        if self.output_dim is None:
            v = v.squeeze(-1)

        return v



class ActorVectorField(nn.Module):
    hidden_dims: Sequence[int]
    action_dim: int
    mlp_class: Any = MLP
    activate_final: bool = False
    layer_norm: bool = False
    gc_encoder: nn.Module = None

    def setup(self) -> None:
        self.mlp = self.mlp_class((*self.hidden_dims, self.action_dim), activate_final=False, layer_norm=self.layer_norm)

    @nn.compact
    def __call__(self, observations, goals=None, actions=None, times=None, is_encoded=False):
        if not is_encoded and self.gc_encoder is not None:
            if goals is None:
                inputs = self.gc_encoder(observations)
            else:
                inputs = self.gc_encoder(observations, goals)
        else:
            if goals is None:
                inputs = observations
            else:
                inputs = jnp.concatenate([observations, goals], axis=-1)
        if times is None:
            inputs = jnp.concatenate([inputs, actions], axis=-1)
        else:
            inputs = jnp.concatenate([inputs, actions, times], axis=-1)

        v = self.mlp(inputs)

        return v


class ActorAdaLNZeroVectorField(nn.Module):
    """Flow vector field with an AdaLN-Zero residual MLP trunk."""

    hidden_dim: int
    action_dim: int

    @nn.compact
    def __call__(self, observations, goals=None, actions=None, times=None, is_encoded=False):
        if goals is not None:
            observations = jnp.concatenate([observations, goals], axis=-1)
        if actions is None or times is None:
            raise ValueError('AdaLN-Zero flow actor requires actions and times')

        # Continuous sinusoidal embedding: 64 frequencies, sin and cos pairs.
        freq_idx = jnp.arange(64, dtype=times.dtype)
        omega = jnp.power(jnp.asarray(10000.0, dtype=times.dtype), -freq_idx / 64.0)
        phase = 1000.0 * times * omega
        time_features = jnp.concatenate([jnp.sin(phase), jnp.cos(phase)], axis=-1)
        time_embed = nn.Dense(256, name='time_dense_0')(time_features)
        time_embed = nn.silu(time_embed)
        time_embed = nn.Dense(256, name='time_dense_1')(time_embed)
        condition = nn.Dense(256, name='condition_dense')(
            jnp.concatenate([observations, time_embed], axis=-1)
        )
        condition = nn.silu(condition)

        x = nn.Dense(self.hidden_dim, name='input_dense')(actions)
        zero_init = nn.initializers.zeros_init()
        for layer in range(4):
            normalized = nn.LayerNorm(use_bias=False, use_scale=False, name=f'block_{layer}_norm')(x)
            scale = nn.Dense(self.hidden_dim, kernel_init=zero_init, bias_init=zero_init,
                             name=f'block_{layer}_scale')(condition)
            bias = nn.Dense(self.hidden_dim, kernel_init=zero_init, bias_init=zero_init,
                            name=f'block_{layer}_bias')(condition)
            gate = nn.Dense(self.hidden_dim, kernel_init=zero_init, bias_init=zero_init,
                            name=f'block_{layer}_gate')(condition)
            hidden = (1.0 + scale) * normalized + bias
            hidden = nn.Dense(self.hidden_dim, name=f'block_{layer}_dense_0')(hidden)
            hidden = nn.gelu(hidden)
            hidden = nn.Dense(self.hidden_dim, name=f'block_{layer}_dense_1')(hidden)
            x = x + gate * hidden

        x = nn.LayerNorm(use_bias=False, use_scale=False, name='output_norm')(x)
        return nn.Dense(self.action_dim, name='output_dense')(x)
