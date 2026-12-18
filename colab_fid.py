"""Colab-friendly ImageNet-256 FID evaluation with preemption-safe shard checkpointing.

Designed to run on a Colab A100/L4 runtime via Colab MCP or CLI while keeping
partial progress durable on GCS (`gs://...`) or Google Drive (`/content/drive/...`).
"""

from __future__ import annotations

import argparse
import shutil
import signal
import subprocess
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import hydra
import torch
import yaml
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

import config as _config  # noqa: F401, registers structured config schema
from eval_imagenet import (
    CheckpointInfo,
    GenerationConfig,
    cleanfid_stats_path,
    compute_imagenet_fid,
    generate_imagenet_samples,
    load_checkpoint_weights,
    make_custom_fid_stats,
)
from ode_solvers import EulerSolver, HeunSolver, LatentODESolver

BEST_CHECKPOINT_URI = (
    "gs://nanoflow/runs/"
    "h1024d20-unmasked80-from-masked240-lr5e6-h100preflight-usca2-20260623-045341/"
    "unmasked_finetune_80_from_masked240_lr5e6/checkpoints/latest.pt"
)
BEST_EXPERIMENT = (
    "imagenet256_latent_dit_m2_moe_layerwise_h1024_d20_e16_c2_moew05_unmasked20"
)
RAW_VAL_URI = "gs://nanoflow/imagenet256/raw/kaggle-nguynhoitrung-imagenet256/val"
DEFAULT_STATS_NAME = "nanoflow_imagenet256_val_real_tf_legacy"
DEFAULT_STATS_GCS_URI = (
    "gs://nanoflow/eval/fid_stats/"
    "nanoflow_imagenet256_val_real_tf_legacy_legacy_tensorflow_custom_na.npz"
)

_CU_PER_HOUR_BY_GPU = {
    "a100": 11.5,
    "l4": 2.7,
    "h100": 18.0,
    "t4": 1.5,
}


def _repo_configs_dir() -> Path:
    return Path(__file__).resolve().parent / "configs"


def _resolve_solver(solver_name: str) -> LatentODESolver:
    key = solver_name.lower()
    if key == "euler":
        return EulerSolver()
    if key == "heun":
        return HeunSolver()
    raise ValueError(f"Unsupported solver {solver_name!r}; expected 'euler' or 'heun'")


def _is_gcs_uri(location: str | Path) -> bool:
    return str(location).startswith("gs://")


def _gcs_cli() -> list[str]:
    if shutil.which("gcloud"):
        return ["gcloud", "storage"]
    if shutil.which("gsutil"):
        return ["gsutil"]
    raise RuntimeError(
        "Neither `gcloud` nor `gsutil` was found on PATH for gs:// sync."
    )


def _estimate_cu_per_hour(device: str | torch.device) -> Optional[float]:
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    name = torch.cuda.get_device_name(dev).lower()
    for key, rate in _CU_PER_HOUR_BY_GPU.items():
        if key in name:
            return rate
    return None


@dataclass(frozen=True)
class ShardStore:
    """Durable remote store for eval shards and metadata (GCS URI or local/Drive dir)."""

    root: str

    @property
    def is_gcs(self) -> bool:
        return _is_gcs_uri(self.root)

    def _remote_path(self, name: str) -> str:
        return f"{self.root.rstrip('/')}/{name.lstrip('/')}"

    def upload_file(self, local_path: Path, remote_name: str) -> None:
        """Upload `local_path` atomically to `remote_name` under the store root."""
        local_path = Path(local_path)
        if not local_path.exists():
            raise FileNotFoundError(f"Cannot upload missing file: {local_path}")
        if self.is_gcs:
            cli = _gcs_cli()
            subprocess.run(
                [*cli, "cp", str(local_path), self._remote_path(remote_name)],
                check=True,
            )
            return
        dest = Path(self.root) / remote_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f".{dest.name}.tmp")
        shutil.copy2(local_path, tmp)
        tmp.replace(dest)

    def download_file(self, remote_name: str, local_path: Path) -> bool:
        """Download `remote_name` to `local_path`. Returns False if not found."""
        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        if self.is_gcs:
            cli = _gcs_cli()
            proc = subprocess.run(
                [*cli, "cp", self._remote_path(remote_name), str(local_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            return proc.returncode == 0 and local_path.exists()
        src = Path(self.root) / remote_name
        if not src.exists():
            return False
        tmp = local_path.with_name(f".{local_path.name}.tmp")
        shutil.copy2(src, tmp)
        tmp.replace(local_path)
        return True

    def list_shards(self) -> list[str]:
        """Return sorted `shards/shard_*.tar` relative paths in the store."""
        if self.is_gcs:
            cli = _gcs_cli()
            prefix = self._remote_path("shards/")
            proc = subprocess.run(
                [*cli, "ls", prefix],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                return []
            names = []
            for line in proc.stdout.splitlines():
                line = line.strip()
                if line.endswith(".tar"):
                    names.append(f"shards/{Path(line).name}")
            return sorted(set(names))
        shards_dir = Path(self.root) / "shards"
        if not shards_dir.exists():
            return []
        return sorted(f"shards/{p.name}" for p in shards_dir.glob("shard_*.tar"))


def pack_shard(output_dir: Path, indices: Sequence[int], tar_path: Path) -> int:
    """Pack generated PNGs for `indices` into an uncompressed tar archive.

    Args:
        output_dir: Directory containing `000000.png` style files.
        indices: Sample indices to pack.
        tar_path: Destination `.tar` path.

    Returns:
        Number of PNG files added to the archive.
    """
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = tar_path.with_name(f".{tar_path.name}.tmp")
    count = 0
    with tarfile.open(tmp_path, "w") as tar:
        for idx in sorted(set(indices)):
            png_path = output_dir / f"{idx:06d}.png"
            if png_path.exists():
                tar.add(png_path, arcname=png_path.name)
                count += 1
    tmp_path.replace(tar_path)
    return count


def restore_shards(store: ShardStore, output_dir: Path) -> int:
    """Restore previously synced metadata and PNG shards into `output_dir`.

    Args:
        store: Durable remote shard store (GCS or Drive/local dir).
        output_dir: Local working directory for `eval_imagenet`.

    Returns:
        Total number of PNG files extracted from restored shards.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    store.download_file("metadata.yaml", output_dir / "metadata.yaml")
    shard_names = store.list_shards()
    if not shard_names:
        return 0
    extracted = 0
    with tempfile.TemporaryDirectory(prefix="nanoflow_restore_") as tmp:
        tmp_dir = Path(tmp)
        for shard_rel in shard_names:
            local_tar = tmp_dir / Path(shard_rel).name
            if not store.download_file(shard_rel, local_tar):
                continue
            with tarfile.open(local_tar, "r") as tar:
                members = [
                    m for m in tar.getmembers() if m.isfile() and m.name.endswith(".png")
                ]
                for member in members:
                    member.name = Path(member.name).name
                    tar.extract(member, path=output_dir, filter="data")
                    extracted += 1
            local_tar.unlink(missing_ok=True)
    print(
        f"[colab_fid] Restored {extracted} PNGs from {len(shard_names)} shards in {store.root}",
        flush=True,
    )
    return extracted


def flush_shard(
    store: ShardStore,
    output_dir: Path,
    indices: Sequence[int],
) -> Optional[str]:
    """Pack `indices` from `output_dir` into a shard tar and upload to `store`."""
    unique = sorted(set(indices))
    if not unique:
        return None
    shard_name = f"shard_{unique[0]:06d}_{unique[-1]:06d}_{len(unique)}.tar"
    with tempfile.TemporaryDirectory(prefix="nanoflow_shard_") as tmp:
        tar_path = Path(tmp) / shard_name
        count = pack_shard(output_dir, unique, tar_path)
        if count == 0:
            return None
        store.upload_file(tar_path, f"shards/{shard_name}")
    metadata_path = output_dir / "metadata.yaml"
    if metadata_path.exists():
        store.upload_file(metadata_path, "metadata.yaml")
    print(
        f"[colab_fid] Synced {shard_name} ({count} PNGs) -> {store.root}",
        flush=True,
    )
    return shard_name


def ensure_fid_stats(
    *,
    custom_stats_name: str = DEFAULT_STATS_NAME,
    mode: str = "legacy_tensorflow",
    model_name: str = "inception_v3",
    stats_cache_uri: Optional[str] = None,
    real_val_dir: Optional[str | Path] = None,
    device: str = "cuda",
    batch_size: int = 64,
    num_workers: int = 4,
    metadata_path: Optional[str | Path] = None,
) -> Path:
    """Ensure Clean-FID custom stats exist locally, restoring from or saving to cache.

    Args:
        custom_stats_name: Clean-FID custom stats identifier.
        mode: Clean-FID resize/feature mode.
        model_name: Feature extractor name.
        stats_cache_uri: Optional GCS URI (`gs://...`) or local path to a cached `.npz`.
        real_val_dir: Local directory of real ImageNet-256 val images (used if cache misses).
        device: Torch device for Inception-v3 feature extraction.
        batch_size: Feature extraction batch size.
        num_workers: DataLoader workers for real image loading.
        metadata_path: Optional YAML path for `make_custom_fid_stats` metadata.

    Returns:
        Local path to the Clean-FID `.npz` stats file.
    """
    target = cleanfid_stats_path(custom_stats_name, mode, model_name=model_name)
    if target.exists():
        print(f"[colab_fid] Using existing Clean-FID stats: {target}", flush=True)
        return target

    if stats_cache_uri is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        if _is_gcs_uri(stats_cache_uri):
            cli = _gcs_cli()
            proc = subprocess.run(
                [*cli, "cp", stats_cache_uri, str(target)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if proc.returncode == 0 and target.exists():
                print(
                    f"[colab_fid] Restored Clean-FID stats from {stats_cache_uri}",
                    flush=True,
                )
                return target
        else:
            cache_path = Path(stats_cache_uri)
            if cache_path.exists():
                shutil.copy2(cache_path, target)
                print(
                    f"[colab_fid] Restored Clean-FID stats from {cache_path}",
                    flush=True,
                )
                return target

    if real_val_dir is None:
        raise FileNotFoundError(
            f"Clean-FID stats not found at {target} or cache {stats_cache_uri!r}, "
            "and real_val_dir was not provided to build them."
        )

    make_custom_fid_stats(
        real_val_dir,
        custom_stats_name=custom_stats_name,
        mode=mode,
        model_name=model_name,
        num_workers=num_workers,
        batch_size=batch_size,
        device=device,
        metadata_path=metadata_path,
    )

    if stats_cache_uri is not None and target.exists():
        if _is_gcs_uri(stats_cache_uri):
            cli = _gcs_cli()
            subprocess.run([*cli, "cp", str(target), stats_cache_uri], check=True)
            print(
                f"[colab_fid] Cached Clean-FID stats to {stats_cache_uri}",
                flush=True,
            )
        else:
            cache_path = Path(stats_cache_uri)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, cache_path)
            print(f"[colab_fid] Cached Clean-FID stats to {cache_path}", flush=True)

    return target


def load_model_and_vae(
    checkpoint_path: str | Path,
    *,
    experiment: str = BEST_EXPERIMENT,
    weights: str = "raw",
    device: str = "cuda",
    vae_dtype: str = "bf16",
    compile_model: bool = False,
    compile_mode: str = "reduce-overhead",
) -> tuple[torch.nn.Module, Any, CheckpointInfo, dict[str, Any], dict[str, Any]]:
    """Compose Hydra experiment config, load checkpoint weights, and instantiate VAE.

    Returns:
        Tuple of `(model, vae, checkpoint_info, model_config, vae_config)`.
    """
    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir=str(_repo_configs_dir()), version_base=None
    ):
        cfg = compose(
            config_name="eval_imagenet",
            overrides=[
                f"experiment={experiment}",
                f"device={device}",
                f"vae.torch_dtype={vae_dtype}",
            ],
        )

    model = hydra.utils.instantiate(cfg.model)
    checkpoint_info = load_checkpoint_weights(model, checkpoint_path, weights=weights)
    torch_device = torch.device(device)
    model.to(torch_device)
    model.eval()
    if compile_model:
        model = torch.compile(model, mode=compile_mode)
    vae = hydra.utils.instantiate(cfg.vae, device=str(torch_device))
    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    vae_cfg = OmegaConf.to_container(cfg.vae, resolve=True)
    return model, vae, checkpoint_info, dict(model_cfg), dict(vae_cfg)


def run_step_sweep(
    model: torch.nn.Module,
    vae: Any,
    *,
    output_dir: str | Path,
    checkpoint_info: Optional[CheckpointInfo] = None,
    model_config: Optional[dict[str, Any]] = None,
    vae_config: Optional[dict[str, Any]] = None,
    steps_list: Sequence[int] = (50, 100, 200),
    guidance_scale: float = 4.0,
    solver_name: str = "euler",
    num_samples: int = 16,
    batch_size: int = 16,
    precision: str = "bf16",
    batched_cfg: bool = True,
    seed: int = 0,
    device: str = "cuda",
    latent_shape: Sequence[int] = (4, 32, 32),
    num_classes: int = 1000,
    image_size: int = 256,
) -> list[dict[str, Any]]:
    """Generate small matched-seed grids across step counts and benchmark throughput.

    Args:
        model: Loaded flow model in eval mode.
        vae: Loaded VAE wrapper.
        output_dir: Base directory for per-step outputs and grids.
        steps_list: ODE step counts to compare.
        guidance_scale: CFG guidance scale.
        solver_name: `euler` or `heun`.
        num_samples: Samples per step count (e.g., 16 for a 4x4 grid).
        batch_size: Sampling batch size.
        precision: `fp32`, `bf16`, or `fp16`.
        batched_cfg: Whether to concatenate cond/uncond into one `[2B]` forward pass.
        seed: Base RNG seed (shared across step counts for visual comparison).
        device: Torch device string.

    Returns:
        List of benchmark summaries with throughput and projected 10K/50K runtimes.
    """
    base_dir = Path(output_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    solver = _resolve_solver(solver_name)
    torch_device = torch.device(device)
    cu_rate = _estimate_cu_per_hour(torch_device)
    results: list[dict[str, Any]] = []

    for num_steps in steps_list:
        step_dir = base_dir / f"{solver_name}_{num_steps}_cfg{guidance_scale:g}"
        grid_path = base_dir / f"grid_{solver_name}_{num_steps}_cfg{guidance_scale:g}.png"
        cfg = GenerationConfig(
            output_dir=step_dir,
            checkpoint=checkpoint_info.path if checkpoint_info else None,
            num_samples=num_samples,
            batch_size=batch_size,
            num_steps=int(num_steps),
            guidance_scale=float(guidance_scale),
            solver=solver,
            grid_path=grid_path,
            grid_nrow=max(1, int(num_samples**0.5)),
            latent_shape=tuple(latent_shape),
            seed=seed,
            num_classes=num_classes,
            image_size=image_size,
            weights=checkpoint_info.weights if checkpoint_info else "raw",
            resume=False,
            clean_output_dir=True,
            precision=precision,
            batched_cfg=batched_cfg,
            log_progress=False,
        )
        t0 = time.perf_counter()
        generate_imagenet_samples(
            model,
            vae,
            cfg,
            checkpoint_info=checkpoint_info,
            model_config=model_config,
            vae_config=vae_config,
            device=torch_device,
        )
        elapsed = max(time.perf_counter() - t0, 1e-6)
        img_per_sec = num_samples / elapsed
        proj_10k_hr = (10000.0 / img_per_sec) / 3600.0
        proj_50k_hr = (50000.0 / img_per_sec) / 3600.0
        entry: dict[str, Any] = {
            "solver": solver_name,
            "num_steps": int(num_steps),
            "guidance_scale": float(guidance_scale),
            "precision": precision,
            "batched_cfg": bool(batched_cfg),
            "num_samples": int(num_samples),
            "elapsed_sec": round(elapsed, 2),
            "img_per_sec": round(img_per_sec, 3),
            "proj_10k_hours": round(proj_10k_hr, 2),
            "proj_50k_hours": round(proj_50k_hr, 2),
            "grid_path": str(grid_path),
        }
        if cu_rate is not None:
            entry["proj_10k_cu"] = round(proj_10k_hr * cu_rate, 1)
            entry["proj_50k_cu"] = round(proj_50k_hr * cu_rate, 1)
        results.append(entry)
        cu_msg = (
            f" | est 10K: {entry['proj_10k_cu']} CU, 50K: {entry['proj_50k_cu']} CU"
            if cu_rate is not None
            else ""
        )
        print(
            f"[step_sweep] {solver_name} steps={num_steps} cfg={guidance_scale:g}: "
            f"{elapsed:.1f}s ({img_per_sec:.2f} img/s) | "
            f"10K={proj_10k_hr:.2f}h, 50K={proj_50k_hr:.2f}h{cu_msg} -> {grid_path}",
            flush=True,
        )

    summary_path = base_dir / "step_sweep_summary.yaml"
    with open(summary_path, "w") as handle:
        yaml.safe_dump(results, handle, sort_keys=False)
    return results


def run_fid_eval(
    model: torch.nn.Module,
    vae: Any,
    *,
    output_dir: str | Path,
    remote_store: Optional[str | ShardStore] = None,
    checkpoint_info: Optional[CheckpointInfo] = None,
    model_config: Optional[dict[str, Any]] = None,
    vae_config: Optional[dict[str, Any]] = None,
    num_samples: int = 10000,
    batch_size: int = 64,
    num_steps: int = 50,
    guidance_scale: float = 4.0,
    solver_name: str = "euler",
    precision: str = "bf16",
    batched_cfg: bool = True,
    seed: int = 0,
    device: str = "cuda",
    latent_shape: Sequence[int] = (4, 32, 32),
    num_classes: int = 1000,
    image_size: int = 256,
    sync_every_samples: int = 512,
    max_runtime_minutes: Optional[float] = None,
    custom_stats_name: Optional[str] = DEFAULT_STATS_NAME,
    mode: str = "legacy_tensorflow",
    fid_batch_size: int = 64,
    fid_num_workers: int = 4,
    compute_fid: bool = True,
    resume: bool = True,
) -> dict[str, Any]:
    """Run resumable, preemption-safe ImageNet-256 sample generation and FID scoring.

    Restores any previously synced shards from `remote_store`, generates missing
    samples to fast local disk while periodically flushing tar shards back to
    `remote_store`, and computes Clean-FID once all `num_samples` are present.
    If `max_runtime_minutes` is reached or SIGTERM/SIGINT arrives, flushes the
    current partial shard and exits cleanly with `complete=False`.
    """
    output_dir = Path(output_dir)
    store: Optional[ShardStore] = None
    if remote_store is not None:
        store = (
            remote_store
            if isinstance(remote_store, ShardStore)
            else ShardStore(str(remote_store))
        )
        if resume:
            restore_shards(store, output_dir)

    solver = _resolve_solver(solver_name)
    torch_device = torch.device(device)
    grid_path = output_dir.parent / f"{output_dir.name}_grid.png"

    cfg = GenerationConfig(
        output_dir=output_dir,
        checkpoint=checkpoint_info.path if checkpoint_info else None,
        num_samples=int(num_samples),
        batch_size=int(batch_size),
        num_steps=int(num_steps),
        guidance_scale=float(guidance_scale),
        solver=solver,
        grid_path=grid_path if num_samples <= 64 else None,
        grid_nrow=8,
        latent_shape=tuple(latent_shape),
        seed=int(seed),
        num_classes=int(num_classes),
        image_size=int(image_size),
        weights=checkpoint_info.weights if checkpoint_info else "raw",
        resume=bool(resume),
        clean_output_dir=False,
        precision=precision,
        batched_cfg=bool(batched_cfg),
        log_progress=True,
    )

    pending_indices: list[int] = []
    start_time = time.perf_counter()
    stop_signal: list[Optional[int]] = [None]

    def _handle_signal(signum: int, _frame: Any) -> None:
        stop_signal[0] = signum
        print(
            f"[colab_fid] Received signal {signum}; will flush shard and exit after batch.",
            flush=True,
        )

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _handle_signal)

    def _on_batch_complete(
        written: list[int], _done: int, _total: int
    ) -> Optional[bool]:
        pending_indices.extend(written)
        elapsed_min = (time.perf_counter() - start_time) / 60.0
        hit_time_cap = (
            max_runtime_minutes is not None and elapsed_min >= max_runtime_minutes
        )
        hit_signal = stop_signal[0] is not None
        should_flush = (
            len(pending_indices) >= sync_every_samples or hit_time_cap or hit_signal
        )
        if store is not None and should_flush and pending_indices:
            flush_shard(store, output_dir, pending_indices)
            pending_indices.clear()
        if hit_time_cap:
            print(
                f"[colab_fid] Reached max_runtime_minutes={max_runtime_minutes:.1f}; "
                "stopping cleanly for resume.",
                flush=True,
            )
            return False
        if hit_signal:
            return False
        return True

    try:
        gen_meta = generate_imagenet_samples(
            model,
            vae,
            cfg,
            checkpoint_info=checkpoint_info,
            model_config=model_config,
            vae_config=vae_config,
            device=torch_device,
            on_batch_complete=_on_batch_complete,
        )
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        if store is not None and pending_indices:
            flush_shard(store, output_dir, pending_indices)
            pending_indices.clear()

    if store is not None and (output_dir / "metadata.yaml").exists():
        store.upload_file(output_dir / "metadata.yaml", "metadata.yaml")

    elapsed_hr = (time.perf_counter() - start_time) / 3600.0
    cu_rate = _estimate_cu_per_hour(torch_device)
    result: dict[str, Any] = {
        "complete": bool(gen_meta.get("complete", False)),
        "elapsed_hours": round(elapsed_hr, 4),
        "estimated_cu": round(elapsed_hr * cu_rate, 2) if cu_rate is not None else None,
        "generation": gen_meta,
        "fid": None,
    }

    if not gen_meta.get("complete", False):
        print(
            f"[colab_fid] Partial run saved ({gen_meta.get('num_valid_pngs', 0)}/{num_samples}). "
            "Re-run with the same remote_store to resume.",
            flush=True,
        )
        return result

    if compute_fid:
        metrics_path = output_dir / "metrics.yaml"
        fid_result = compute_imagenet_fid(
            output_dir,
            custom_stats_name=custom_stats_name,
            mode=mode,
            device=torch_device,
            batch_size=fid_batch_size,
            num_workers=fid_num_workers,
            expected_num_samples=num_samples,
            output_path=metrics_path,
        )
        result["fid"] = fid_result
        print(
            f"[colab_fid] FID ({num_samples} samples, {solver_name} {num_steps} steps, "
            f"cfg={guidance_scale:g}): {fid_result['score']:.4f}",
            flush=True,
        )
        if store is not None and metrics_path.exists():
            store.upload_file(metrics_path, "metrics.yaml")

    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Colab-friendly ImageNet-256 FID evaluation for NanoFlow."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_stats = sub.add_parser("make-stats", help="Build or restore Clean-FID val stats.")
    p_stats.add_argument("--real-val-dir", type=str, default=None)
    p_stats.add_argument("--stats-cache-uri", type=str, default=DEFAULT_STATS_GCS_URI)
    p_stats.add_argument("--custom-stats-name", type=str, default=DEFAULT_STATS_NAME)
    p_stats.add_argument("--mode", type=str, default="legacy_tensorflow")
    p_stats.add_argument("--device", type=str, default="cuda")
    p_stats.add_argument("--batch-size", type=int, default=64)
    p_stats.add_argument("--num-workers", type=int, default=4)

    for name, help_text in (
        ("step-sweep", "Generate small grids across step counts and benchmark speed."),
        ("eval", "Run resumable sample generation and Clean-FID evaluation."),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--checkpoint", type=str, required=True)
        p.add_argument("--output-dir", type=str, required=True)
        p.add_argument("--experiment", type=str, default=BEST_EXPERIMENT)
        p.add_argument("--weights", type=str, default="raw")
        p.add_argument("--device", type=str, default="cuda")
        p.add_argument("--precision", type=str, default="bf16")
        p.add_argument("--vae-dtype", type=str, default="bf16")
        p.add_argument("--guidance-scale", type=float, default=4.0)
        p.add_argument("--solver", type=str, default="euler")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--compile", action="store_true")
        p.add_argument("--no-batched-cfg", action="store_true")
        if name == "step-sweep":
            p.add_argument("--steps", type=int, nargs="+", default=[50, 100, 200])
            p.add_argument("--num-samples", type=int, default=16)
            p.add_argument("--batch-size", type=int, default=16)
        else:
            p.add_argument("--num-samples", type=int, default=10000)
            p.add_argument("--batch-size", type=int, default=64)
            p.add_argument("--num-steps", type=int, default=50)
            p.add_argument("--remote-store", type=str, default=None)
            p.add_argument("--sync-every", type=int, default=512)
            p.add_argument("--max-runtime-minutes", type=float, default=None)
            p.add_argument("--stats-cache-uri", type=str, default=DEFAULT_STATS_GCS_URI)
            p.add_argument("--real-val-dir", type=str, default=None)
            p.add_argument("--custom-stats-name", type=str, default=DEFAULT_STATS_NAME)
            p.add_argument("--no-compute-fid", action="store_true")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _build_parser().parse_args(argv)
    if args.command == "make-stats":
        ensure_fid_stats(
            custom_stats_name=args.custom_stats_name,
            mode=args.mode,
            stats_cache_uri=args.stats_cache_uri,
            real_val_dir=args.real_val_dir,
            device=args.device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        return

    model, vae, ckpt_info, model_cfg, vae_cfg = load_model_and_vae(
        args.checkpoint,
        experiment=args.experiment,
        weights=args.weights,
        device=args.device,
        vae_dtype=args.vae_dtype,
        compile_model=args.compile,
    )
    if args.command == "step-sweep":
        run_step_sweep(
            model,
            vae,
            output_dir=args.output_dir,
            checkpoint_info=ckpt_info,
            model_config=model_cfg,
            vae_config=vae_cfg,
            steps_list=args.steps,
            guidance_scale=args.guidance_scale,
            solver_name=args.solver,
            num_samples=args.num_samples,
            batch_size=args.batch_size,
            precision=args.precision,
            batched_cfg=not args.no_batched_cfg,
            seed=args.seed,
            device=args.device,
        )
        return

    if not args.no_compute_fid:
        ensure_fid_stats(
            custom_stats_name=args.custom_stats_name,
            stats_cache_uri=args.stats_cache_uri,
            real_val_dir=args.real_val_dir,
            device=args.device,
        )
    run_fid_eval(
        model,
        vae,
        output_dir=args.output_dir,
        remote_store=args.remote_store,
        checkpoint_info=ckpt_info,
        model_config=model_cfg,
        vae_config=vae_cfg,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        num_steps=args.num_steps,
        guidance_scale=args.guidance_scale,
        solver_name=args.solver,
        precision=args.precision,
        batched_cfg=not args.no_batched_cfg,
        seed=args.seed,
        device=args.device,
        sync_every_samples=args.sync_every,
        max_runtime_minutes=args.max_runtime_minutes,
        custom_stats_name=args.custom_stats_name,
        compute_fid=not args.no_compute_fid,
    )


if __name__ == "__main__":
    main()
