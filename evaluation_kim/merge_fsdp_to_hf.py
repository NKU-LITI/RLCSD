#!/usr/bin/env python3
"""Merge a native veRL FSDP actor checkpoint into a Hugging Face model."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "hpt", ROOT / "hpt" / "verl"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from omegaconf import OmegaConf  # noqa: E402
from verl.single_controller.base.decorator import MAGIC_ATTR, Dispatch, Execute  # noqa: E402
from verl.workers.fsdp_workers import ActorRolloutRefWorker  # noqa: E402


def merge_register(dispatch_mode=Dispatch.ALL_TO_ALL, execute_mode=Execute.ALL, blocking=True):
    def decorator(func):
        setattr(
            func,
            MAGIC_ATTR,
            {"dispatch_mode": dispatch_mode, "execute_mode": execute_mode, "blocking": blocking},
        )
        return func

    return decorator


@dataclass(frozen=True)
class CheckpointSpec:
    path: Path
    model_path: Path
    world_size: int
    hf_config: dict[str, Any]


def resolve_fsdp_checkpoint(raw_path: str, base_model: str | None) -> CheckpointSpec:
    """Resolve a checkpoint root/global_step/actor path and validate its shards."""
    path = Path(raw_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {path}")

    latest_file = path / "latest_checkpointed_iteration.txt"
    if latest_file.is_file():
        step = latest_file.read_text(encoding="utf-8").strip()
        candidates = (path / f"global_step_{step}", path / step)
        path = next((candidate for candidate in candidates if candidate.is_dir()), candidates[0])
    if (path / "actor").is_dir():
        path = path / "actor"

    shards = sorted(path.glob("model_world_size_*_rank_*.pt"))
    if not shards:
        raise ValueError(f"No native veRL FSDP model shards found in: {path}")

    shard_pattern = re.compile(r"model_world_size_(\d+)_rank_(\d+)\.pt")
    parsed = [shard_pattern.fullmatch(shard.name) for shard in shards]
    if any(match is None for match in parsed):
        raise ValueError(f"Unrecognized native checkpoint shard in: {path}")
    world_sizes = {int(match.group(1)) for match in parsed if match is not None}
    if len(world_sizes) != 1:
        raise ValueError(f"Checkpoint contains mixed world sizes: {sorted(world_sizes)}")
    world_size = world_sizes.pop()
    ranks = {int(match.group(2)) for match in parsed if match is not None}
    expected_ranks = set(range(world_size))
    if ranks != expected_ranks:
        raise ValueError(
            f"Incomplete native checkpoint in {path}: expected ranks "
            f"0..{world_size - 1}, got {sorted(ranks)}"
        )

    metadata_path = path / "huggingface" / "config.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint model metadata: {metadata_path}")
    hf_config = json.loads(metadata_path.read_text(encoding="utf-8"))

    model_name = base_model or hf_config.get("_name_or_path")
    if not model_name:
        raise ValueError("Could not infer the base model; pass --base-model explicitly")
    model_path = Path(model_name).expanduser().resolve()
    if not model_path.exists():
        raise FileNotFoundError(
            f"Base model does not exist: {model_path}. Pass the correct path with --base-model."
        )
    return CheckpointSpec(path, model_path, world_size, hf_config)


class MergeFSDPWorker(ActorRolloutRefWorker):
    """FSDP-only worker that does not construct a rollout engine or optimizer."""

    @merge_register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self) -> None:
        from verl.utils.import_utils import import_external_libs

        import_external_libs(self.config.model.get("external_lib", None))
        override_model_config = OmegaConf.to_container(
            self.config.model.get("override_config", OmegaConf.create())
        )
        self.actor_module_fsdp, _, _, self.actor_model_config = self._build_model_optimizer(
            model_path=self.config.model.path,
            fsdp_config=self.config.actor.fsdp_config,
            optim_config=self.config.actor.optim,
            override_model_config=override_model_config,
            use_remove_padding=False,
            enable_gradient_checkpointing=False,
            trust_remote_code=self.config.model.get("trust_remote_code", False),
            role="ref",
        )
        self.actor_module = self.actor_module_fsdp._fsdp_wrapped_module

    @merge_register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_model_checkpoint(self, checkpoint_path: str) -> None:
        import torch
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from torch.distributed.fsdp import ShardedStateDictConfig, StateDictType

        shard = Path(checkpoint_path) / f"model_world_size_{self.world_size}_rank_{self.rank}.pt"
        if not shard.is_file():
            raise FileNotFoundError(f"Missing checkpoint shard for rank {self.rank}: {shard}")
        state = torch.load(shard, map_location="cpu", weights_only=False)
        cfg = ShardedStateDictConfig(offload_to_cpu=True)
        with FSDP.state_dict_type(self.actor_module_fsdp, StateDictType.SHARDED_STATE_DICT, cfg):
            self.actor_module_fsdp.load_state_dict(state)
        torch.distributed.barrier()
        del state
        torch.cuda.empty_cache()

    @merge_register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def restore_hf_config(self, hf_config: dict[str, Any]) -> None:
        # save_pretrained serializes this config, so restore the training-time
        # metadata instead of emitting the base model's possibly different config.
        self.actor_module.config.update(hf_config)

    @merge_register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_merged_hf_checkpoint(self, output_dir: str) -> None:
        import torch
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from torch.distributed.fsdp import FullStateDictConfig, StateDictType

        cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(self.actor_module_fsdp, StateDictType.FULL_STATE_DICT, cfg):
            state_dict = self.actor_module_fsdp.state_dict()

        if self.rank == 0:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            self.actor_module.save_pretrained(str(output_path), state_dict=state_dict)
            self.tokenizer.save_pretrained(str(output_path))
            print(f"Merged Hugging Face checkpoint saved to {output_path}", flush=True)

        torch.distributed.barrier()
        del state_dict
        torch.cuda.empty_cache()


def make_config(spec: CheckpointSpec, args: argparse.Namespace):
    max_position_embeddings = args.max_position_embeddings
    if max_position_embeddings is None:
        max_position_embeddings = spec.hf_config.get("max_position_embeddings")
    override_config = {}
    if max_position_embeddings is not None:
        override_config["max_position_embeddings"] = max_position_embeddings

    return OmegaConf.create(
        {
            "model": {
                "path": str(spec.model_path),
                "external_lib": None,
                "trust_remote_code": args.trust_remote_code,
                "override_config": override_config,
            },
            "actor": {
                "fsdp_config": {
                    "fsdp_size": -1,
                    "model_dtype": "fp32",
                    "dtype": "float32",
                    "reshard_after_forward": True,
                    "offload_policy": False,
                    "use_orig_params": False,
                },
                "strategy": "fsdp",
                "ulysses_sequence_parallel_size": 1,
                "optim": {
                    "lr": 1e-6,
                    "lr_warmup_steps_ratio": 0.0,
                    "min_lr_ratio": None,
                    "warmup_style": "constant",
                    "total_training_steps": -1,
                },
            },
            "rollout": {
                "name": "vllm",
                "n": 1,
                "log_prob_micro_batch_size": 1,
                "tensor_model_parallel_size": 1,
                "micro_batch_size": 1,
            },
        }
    )


def validate_merged_model(output_dir: Path, expected_context: int | None) -> None:
    config_path = output_dir / "config.json"
    weight_files = sorted(output_dir.glob("*.safetensors"))
    weight_files.extend(sorted(output_dir.glob("pytorch_model*.bin")))
    if not config_path.is_file() or not weight_files:
        raise RuntimeError(
            f"Merge finished but {output_dir} is not a complete HF model "
            "(config.json or model weights are missing)"
        )
    output_config = json.loads(config_path.read_text(encoding="utf-8"))
    if expected_context is not None and output_config.get("max_position_embeddings") != expected_context:
        raise RuntimeError(
            "Merged config does not preserve max_position_embeddings: "
            f"expected {expected_context}, got {output_config.get('max_position_embeddings')}"
        )
    total_size = sum(path.stat().st_size for path in weight_files)
    print(
        f"Validated HF model: {len(weight_files)} weight file(s), "
        f"{total_size / 1024**3:.2f} GiB",
        flush=True,
    )


def init_merge_ray(num_gpus: int, address: str, target_ip: str | None) -> str:
    import ray
    from ray._private.state import available_resources_per_node

    if ray.is_initialized():
        raise RuntimeError("请在新的 Python 进程中运行转换工具。")
    if address == "local":
        import torch

        visible_gpus = torch.cuda.device_count()
        if visible_gpus < num_gpus:
            raise RuntimeError(
                f"checkpoint 需要 {num_gpus} 张 GPU，当前 Python 仅能看到 {visible_gpus} 张；"
                "请检查 CUDA_VISIBLE_DEVICES 和 CUDA 环境。"
            )
    elif not target_ip:
        raise ValueError("连接远程 Ray 时必须通过 --target-ip 指定执行节点。")
    previous_address = os.environ.pop("RAY_ADDRESS", None)
    try:
        options = {"address": address}
        if address == "local":
            options["include_dashboard"] = False
        else:
            options["runtime_env"] = {
                "env_vars": {
                    "PYTHONPATH": f"{ROOT}/hpt:{ROOT}/hpt/verl:{ROOT}/evaluation",
                    "PYTHONUNBUFFERED": "1",
                }
            }
        ray.init(**options)
    finally:
        if previous_address is not None:
            os.environ["RAY_ADDRESS"] = previous_address
    available = available_resources_per_node()
    nodes = [node for node in ray.nodes() if node["Alive"]]
    if target_ip:
        nodes = [node for node in nodes if node["NodeManagerAddress"] == target_ip]
        if len(nodes) != 1:
            raise RuntimeError(f"未找到唯一存活的目标 Ray 节点：{target_ip}")
    for node in nodes:
        resources = available.get(node["NodeID"], {})
        if resources.get("GPU", 0) >= num_gpus and resources.get("CPU", 0) >= num_gpus:
            node_resource = f"node:{node['NodeManagerAddress']}"
            if node_resource not in node["Resources"]:
                raise RuntimeError(f"目标节点缺少 Ray 节点资源：{node_resource}")
            print(f"合并执行节点：{node['NodeManagerAddress']}，Ray 地址：{address}", flush=True)
            return node_resource
    raise RuntimeError(
        f"目标节点空闲资源不足：需要同一节点至少 {num_gpus} 张 GPU 和 {num_gpus} 个 CPU；"
        f"节点资源：{[(node['NodeManagerAddress'], available.get(node['NodeID'], {})) for node in nodes]}"
    )


def make_merge_pool(num_gpus: int, node_resource: str, timeout: float):
    import ray
    from ray.util.placement_group import placement_group, remove_placement_group
    from verl.single_controller.ray import RayResourcePool

    pool = RayResourcePool(process_on_nodes=[num_gpus], max_colocate_count=1)
    bundles = [{"CPU": 1, "GPU": 1, node_resource: 0.001} for _ in range(num_gpus)]
    pg = placement_group(bundles=bundles, strategy="STRICT_PACK")
    try:
        ray.get(pg.ready(), timeout=timeout)
    except Exception:
        remove_placement_group(pg)
        raise
    pool.pgs = [pg]
    return pool


def merge(args: argparse.Namespace) -> None:
    import ray
    from verl.single_controller.ray import RayClassWithInitArgs, RayWorkerGroup
    from ray.util.placement_group import remove_placement_group

    spec = resolve_fsdp_checkpoint(args.ckpt, args.base_model)
    num_gpus = args.num_gpus or spec.world_size
    if num_gpus != spec.world_size:
        raise ValueError(
            f"FSDP checkpoint world_size={spec.world_size}; --num-gpus must match it"
        )

    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output directory already exists: {output_dir}. Add --overwrite to replace it."
            )
        shutil.rmtree(output_dir)

    config = make_config(spec, args)
    print(f"Loading FSDP checkpoint: {spec.path}", flush=True)
    print(f"Base model: {spec.model_path}", flush=True)
    print(f"Output: {output_dir}", flush=True)
    output_hf_config = dict(spec.hf_config)
    if args.max_position_embeddings is not None:
        output_hf_config["max_position_embeddings"] = args.max_position_embeddings
    pool = None
    group = None
    try:
        node_resource = init_merge_ray(num_gpus, args.ray_address, args.target_ip)
        ray_cls = RayClassWithInitArgs(cls=ray.remote(MergeFSDPWorker), config=config, role="rollout")
        pool = make_merge_pool(num_gpus, node_resource, args.placement_timeout)
        group = RayWorkerGroup(resource_pool=pool, ray_cls_with_init=ray_cls)
        group.init_model()
        group.load_model_checkpoint(str(spec.path))
        group.restore_hf_config(output_hf_config)
        group.save_merged_hf_checkpoint(str(output_dir))
        expected_context = output_hf_config.get("max_position_embeddings")
        validate_merged_model(output_dir, expected_context)
    finally:
        try:
            if group is not None:
                for name in group.worker_names:
                    ray.kill(ray.get_actor(name), no_restart=True)
            if pool is not None:
                for pg in pool.pgs:
                    remove_placement_group(pg)
        finally:
            ray.shutdown()
    print("Done.", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True, help="Checkpoint root, global_step_* dir, or actor dir")
    parser.add_argument("--base-model", help="Base HF model path; inferred from checkpoint metadata by default")
    parser.add_argument("--output-dir", required=True, help="Output directory for the merged HF model")
    parser.add_argument("--num-gpus", type=int, help="Must match the FSDP checkpoint world size")
    parser.add_argument("--ray-address", default="local", help="Ray 地址，如 10.0.0.2:6379；默认 local")
    parser.add_argument("--target-ip", help="执行合并的 Ray 节点 IP，远程模式必须指定")
    parser.add_argument("--placement-timeout", type=float, default=120.0, help="等待目标节点资源的秒数")
    parser.add_argument(
        "--max-position-embeddings",
        type=int,
        help="Override context size; by default preserve the checkpoint value",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    merge(parse_args())
