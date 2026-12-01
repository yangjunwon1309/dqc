"""Fixed-task robomimic MH data and artifact adapters for DQC."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]


def default_graph_bc_weights_path(task: str) -> Path:
    """Return the v2.1b GSR weights used by robomimic graph mode by default."""
    if task == 'transport':
        return ROOT / 'outputs' / 'robomimic' / 'transport_mh' / 'v21t_gc' / 'graph' / 'gsr_retrieval_weights.npy'
    if task not in ('can', 'square'):
        raise ValueError("default GSR actor weights are defined for 'can', 'square', and v2.1t-gc Transport")
    return ROOT / 'outputs' / 'robomimic' / f'{task}_mh' / 'v21b' / 'graph' / 'gsr_retrieval_weights.npy'


def array_content_sha256(array) -> str:
    value = np.asarray(array)
    digest = hashlib.sha256()
    digest.update(value.dtype.str.encode() + b"\0")
    digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode() + b"\0")
    digest.update(memoryview(np.ascontiguousarray(value)).cast("B"))
    return digest.hexdigest()


def load_robomimic_fields(task: str, dataset_path: str | None = None, *,
                          protocol: str = 'absorbing_goal', dataset_type: str = 'mh',
                          cache_dir: str | None = None) -> tuple[dict, object]:
    """Load QC-ordered transitions under the selected robomimic data protocol."""
    if dataset_type == 'mg':
        from graphcritic.envs.robomimic import load_robomimic_mg
        data = load_robomimic_mg(task, dataset_path, cache_dir=cache_dir)
    elif dataset_type == 'mh':
        if task == 'transport':
            from graphcritic.envs.robomimic import load_robomimic_task
            data = load_robomimic_task(task, dataset_type, dataset_path, cache_dir=cache_dir)
        else:
            from graphcritic.envs.robomimic import load_robomimic_mh
            data = load_robomimic_mh(task, dataset_path)
    elif dataset_type == 'ph':
        from graphcritic.envs.robomimic import load_robomimic_task
        data = load_robomimic_task(task, dataset_type, dataset_path, cache_dir=cache_dir)
    else:
        raise ValueError("robomimic dataset_type must be 'mh', 'ph', or 'mg'")
    n = len(data.observations)
    base = {
        "observations": np.asarray(data.observations, dtype=np.float32),
        "actions": np.asarray(data.actions, dtype=np.float32),
        "rewards": np.asarray(data.rewards, dtype=np.float32),
    }
    if protocol == 'absorbing_goal':
        from graphcritic.envs.robomimic import make_dqc_absorbing_goal_arrays
        if dataset_type == 'mg':
            success_by_demo = np.asarray([
                np.any(np.asarray(data.rewards[int(lo):int(hi)]) > 0)
                for lo, hi in zip(data.demo_offsets[:-1], data.demo_offsets[1:])
            ], dtype=np.bool_)
            cached = {}
            if cache_dir is not None and all(
                (Path(cache_dir) / f"{key}.npy").is_file()
                for key in ("masks", "terminals", "valids")
            ):
                cached = {
                    key: np.load(Path(cache_dir) / f"{key}.npy", mmap_mode="r", allow_pickle=False)
                    for key in ("masks", "terminals", "valids")
                }
            converted = cached or make_dqc_absorbing_goal_arrays(
                data.rewards, data.demo_offsets, success_by_demo=success_by_demo
            )
        else:
            converted = make_dqc_absorbing_goal_arrays(data.rewards, data.demo_offsets)
        fields = {
            **base,
            'terminals': converted['terminals'],
            'masks': converted['masks'],
            'valids': converted['valids'],
        }
    elif protocol == 'legacy_next_observations':
        fields = {
            **base,
            'next_observations': np.asarray(data.next_observations, dtype=np.float32),
            'terminals': np.asarray(data.terminals, dtype=np.float32),
            'masks': (np.asarray(data.rewards) <= 0.0).astype(np.float32),
            'valids': np.ones(n, dtype=np.float32),
        }
    else:
        raise ValueError("robomimic protocol must be 'absorbing_goal' or 'legacy_next_observations'")
    if any(len(value) != n for value in fields.values()):
        raise ValueError("robomimic fields are not row aligned")
    return fields, data


def _load_sidecar(path: str | Path, schema: str | tuple[str, ...]) -> tuple[np.ndarray, dict]:
    selected = Path(path).expanduser().resolve()
    metadata_path = selected.with_suffix(".json")
    if not selected.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"artifact and JSON sidecar are required: {selected}")
    metadata = json.loads(metadata_path.read_text())
    allowed = (schema,) if isinstance(schema, str) else tuple(schema)
    if metadata.get("schema_version") not in allowed:
        raise ValueError(f"unsupported artifact schema {metadata.get('schema_version')!r}")
    array = np.load(selected, mmap_mode="r", allow_pickle=False)
    if array.dtype != np.float32 or array.ndim != 1:
        raise ValueError(f"{schema} array must be one-dimensional float32")
    return array, metadata


def attach_graph_targets(fields: dict, path: str | Path, dataset_id: str, *, horizon: int,
                         gamma: float) -> dict:
    """Attach full-row gamma-power graph labels after row/hash validation."""
    selected = Path(path).expanduser().resolve()
    metadata_path = selected.with_suffix(".json")
    if not selected.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"DQC graph targets and sidecar are required: {selected}")
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("schema_version") not in {
        "robomimic_v20o_dqc_gamma_pow_v1",
        "robomimic_v20s_dqc_gamma_pow_v1",
        "robomimic_v20w_can_mg_graph_targets_v1",
        "robomimic_v21_gsr_graph_targets_v1",
    }:
        raise ValueError("unsupported robomimic DQC target artifact")
    if metadata.get("dataset_id") != dataset_id:
        raise ValueError("DQC graph target dataset ID mismatch")
    if int(metadata.get("row_count", -1)) != len(fields["observations"]):
        raise ValueError("DQC graph target row count mismatch")
    if int(metadata.get("h", -1)) != int(horizon) or not np.isclose(metadata.get("gamma"), gamma):
        raise ValueError("DQC graph target horizon or gamma mismatch")
    for key in ("observations", "actions"):
        if metadata.get(f"{key}_content_sha256") != array_content_sha256(fields[key]):
            raise ValueError(f"DQC graph target {key} row order/hash mismatch")
    with np.load(selected, allow_pickle=False) as archive:
        required = {"y", "valid", "loss_mask"}
        if set(archive.files) != required:
            raise ValueError("DQC target file must contain y, valid, and loss_mask")
        y = np.asarray(archive["y"])
        valid = np.asarray(archive["valid"])
        loss_mask = np.asarray(archive["loss_mask"])
    if (y.dtype != np.float32 or valid.dtype != np.bool_ or loss_mask.dtype != np.bool_
            or y.shape != (len(fields["observations"]),)
            or valid.shape != y.shape or loss_mask.shape != y.shape):
        raise ValueError("DQC target arrays are not row aligned float32/bool vectors")
    if not np.all(np.isfinite(y)) or np.any((y < 0.0) | (y > 1.0)):
        raise ValueError("DQC gamma-power targets must be finite in [0,1]")
    for key, array in (("y", y), ("valid", valid), ("loss_mask", loss_mask)):
        if metadata.get(f"{key}_content_sha256") != array_content_sha256(array):
            raise ValueError(f"DQC graph target {key} content hash mismatch")
    if not np.array_equal(loss_mask & ~valid, np.zeros_like(valid)):
        raise ValueError("DQC graph target loss mask must be a subset of valid rows")
    fields["graph_target"] = y
    fields["graph_target_valid"] = valid.astype(bool, copy=False)
    fields["graph_target_loss_mask"] = loss_mask.astype(bool, copy=False)
    return metadata


def attach_bc_weights(fields: dict, path: str | Path, dataset_id: str) -> dict:
    weights, metadata = _load_sidecar(
        path, (
            "robomimic_v20g_graph_adv_weights_v1",
            "robomimic_v20l_graph_adv_weights_v1",
            "robomimic_v20s_graph_adv_weights_v1",
            "robomimic_v20w_can_mg_graph_adv_weights_v1",
            "robomimic_v20w_can_mg_filtered_bc_weights_v1",
            "robomimic_v21_gsr_graph_adv_weights_v1",
            "robomimic_v21_gsr_retrieval_weights_v1",
        )
    )
    if metadata.get("dataset_id") != dataset_id:
        raise ValueError("DQC AWR weight dataset ID mismatch")
    n = len(fields["observations"])
    if int(metadata.get("row_count", -1)) != n or weights.shape != (n,):
        raise ValueError("DQC AWR weights do not match the transition row count")
    if metadata.get("qc_observations_content_sha256") != array_content_sha256(fields["observations"]):
        raise ValueError("DQC AWR weights use a different observation row order")
    if metadata.get("weights_content_sha256") != array_content_sha256(weights):
        raise ValueError("DQC AWR weight content hash mismatch")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("DQC AWR weights must be finite and non-negative")
    fields["bc_weight"] = weights
    return metadata


def make_robomimic_env(task: str, seed: int = 0, *, dataset_type: str = 'mh',
                       dataset_path: str | None = None):
    """Create the same low-dimensional delta OSC environment used by QC."""
    path = ROOT / "third_party/qc/envs/robomimic_utils.py"
    spec = importlib.util.spec_from_file_location("_dqc_qc_robomimic_env", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load QC robomimic environment adapter: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if dataset_type == 'mh' and task in ('can', 'square'):
        return module.make_env(f"{task}-mh-low_dim", seed=seed)
    if dataset_type == 'mg':
        from robomimic.utils import env_utils as EnvUtils
        from robomimic.utils import file_utils as FileUtils
        selected = Path(dataset_path or Path.home() / '.robomimic' / task / 'mg' / 'low_dim_sparse_v15.hdf5')
        env_meta = FileUtils.get_env_metadata_from_dataset(str(selected))
        base = EnvUtils.create_env_from_metadata(
            env_meta=env_meta, render=False, render_offscreen=False
        )
        env = module.RobomimicLowdimWrapper(
            base, low_dim_keys=module.low_dim_keys_for_env(f"{task}-mg-low_dim"),
            max_episode_length=400,
        )
        env.seed(seed)
        return env
    from robomimic.utils import env_utils as EnvUtils
    from robomimic.utils import file_utils as FileUtils
    filename = 'low_dim_v15.hdf5'
    selected = Path(dataset_path or Path.home() / '.robomimic' / task / dataset_type / filename)
    env_meta = FileUtils.get_env_metadata_from_dataset(str(selected))
    base = EnvUtils.create_env_from_metadata(
        env_meta=env_meta, render=False, render_offscreen=False
    )
    env_name = f"{task}-{dataset_type}-low_dim"
    max_episode_length = module._get_max_episode_length(env_name)
    env = module.RobomimicLowdimWrapper(
        base, low_dim_keys=module.low_dim_keys_for_env(env_name),
        max_episode_length=max_episode_length,
    )
    env.seed(seed)
    return env

