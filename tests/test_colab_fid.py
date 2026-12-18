import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

import colab_fid
from eval_imagenet import CheckpointInfo
from inference import FlowSampler
from models_dit import (
    ClassCondDeferredMaskingDiT,
    DiTBackbone,
    DiTBlock,
    PackedExpertChoiceMoEFFN,
    PatchMixer,
    RoPE2D,
    SelfAttention,
)


class DummyCFGModel(torch.nn.Module):
    null_token = 4

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.25))

    def forward(self, x, t, labels=None):
        scale = (labels.float().view(-1, 1, 1, 1) + 1.0) * 0.01
        return x * self.weight + scale + t.view(-1, 1, 1, 1) * 0.1


class DummyVAE:
    model_id = "dummy-vae"

    def decode(self, z):
        values = z.float().mean(dim=(1, 2, 3)).tanh().view(z.size(0), 1, 1, 1)
        return values.expand(z.size(0), 3, 256, 256)


def _tiny_packed_moe_dit() -> ClassCondDeferredMaskingDiT:
    def _block(hidden_size: int) -> DiTBlock:
        return DiTBlock(
            hidden_size=hidden_size,
            attention=SelfAttention(hidden_size=hidden_size, num_heads=4),
            ffn=PackedExpertChoiceMoEFFN(
                hidden_size=hidden_size,
                mlp_width=32,
                num_experts=4,
                expert_capacity=2.0,
            ),
        )

    return ClassCondDeferredMaskingDiT(
        in_ch=4,
        latent_size=8,
        patch_size=2,
        num_classes=8,
        masker=None,
        patch_mixer=PatchMixer(hidden_size=32, blocks=[_block(32)]),
        backbone=DiTBackbone(hidden_size=32, blocks=[_block(32)]),
        time_dim=32,
        class_dim=32,
        pos_embedding=RoPE2D(),
    )


class ColabFIDTest(unittest.TestCase):
    def test_batched_cfg_matches_unbatched_on_packed_moe_dit(self):
        torch.manual_seed(0)
        model = _tiny_packed_moe_dit().eval()
        noise = torch.randn(4, 4, 8, 8)
        labels = torch.tensor([0, 1, 2, 3], dtype=torch.long)

        unbatched = FlowSampler(
            model, num_steps=3, latent_shape=[4, 8, 8], device="cpu", batched_cfg=False
        ).generate_impl(noise, labels=labels, guidance_scale=4.0)
        batched = FlowSampler(
            model, num_steps=3, latent_shape=[4, 8, 8], device="cpu", batched_cfg=True
        ).generate_impl(noise, labels=labels, guidance_scale=4.0)

        self.assertTrue(torch.allclose(unbatched, batched, atol=1e-5, rtol=1e-5))

    def test_bf16_sampling_on_cpu_and_mps_if_available(self):
        devices = ["cpu"]
        if torch.backends.mps.is_available():
            devices.append("mps")

        for dev in devices:
            torch.manual_seed(1)
            model = _tiny_packed_moe_dit().eval()
            noise = torch.randn(2, 4, 8, 8)
            labels = torch.tensor([0, 3], dtype=torch.long)
            out = FlowSampler(
                model,
                num_steps=2,
                latent_shape=[4, 8, 8],
                device=dev,
                precision="bf16",
                batched_cfg=True,
            ).generate_impl(noise, labels=labels, guidance_scale=4.0)
            self.assertEqual(tuple(out.shape), (2, 4, 8, 8))
            self.assertEqual(out.dtype, torch.float32)
            self.assertTrue(torch.isfinite(out).all())

    def test_preemption_shard_checkpoint_and_resume_with_fid(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            local_dir = tmp_path / "local_eval"
            remote_dir = tmp_path / "remote_store"
            model = DummyCFGModel().eval()
            vae = DummyVAE()
            ckpt_info = CheckpointInfo("dummy.pt", "raw", 40, sha256="abc123")

            # Phase 1: simulate budget cap / preemption after first batch.
            partial = colab_fid.run_fid_eval(
                model,
                vae,
                output_dir=local_dir,
                remote_store=remote_dir,
                checkpoint_info=ckpt_info,
                num_samples=6,
                batch_size=2,
                num_steps=2,
                guidance_scale=2.0,
                precision="fp32",
                batched_cfg=True,
                device="cpu",
                latent_shape=(4, 4, 4),
                num_classes=4,
                sync_every_samples=2,
                max_runtime_minutes=0.0,
                compute_fid=True,
            )
            self.assertFalse(partial["complete"])
            self.assertTrue(partial["generation"].get("stopped_early"))
            self.assertEqual(partial["generation"]["num_valid_pngs"], 2)
            self.assertIsNone(partial["fid"])

            store = colab_fid.ShardStore(str(remote_dir))
            self.assertEqual(len(store.list_shards()), 1)

            # Wipe local ephemeral directory to simulate Colab disconnect.
            shutil.rmtree(local_dir)
            self.assertFalse(local_dir.exists())

            # Phase 2: resume from remote_store and compute FID.
            fake_fid = types.ModuleType("cleanfid.fid")
            fake_fid.compute_fid = lambda *args, **kwargs: 42.5  # type: ignore[attr-defined]
            fake_cleanfid = types.ModuleType("cleanfid")
            fake_cleanfid.__file__ = str(tmp_path / "cleanfid" / "__init__.py")
            fake_cleanfid.fid = fake_fid  # type: ignore[attr-defined]

            with patch.dict(
                sys.modules, {"cleanfid": fake_cleanfid, "cleanfid.fid": fake_fid}
            ):
                final = colab_fid.run_fid_eval(
                    model,
                    vae,
                    output_dir=local_dir,
                    remote_store=remote_dir,
                    checkpoint_info=ckpt_info,
                    num_samples=6,
                    batch_size=2,
                    num_steps=2,
                    guidance_scale=2.0,
                    precision="fp32",
                    batched_cfg=True,
                    device="cpu",
                    latent_shape=(4, 4, 4),
                    num_classes=4,
                    sync_every_samples=2,
                    max_runtime_minutes=None,
                    compute_fid=True,
                )

            self.assertTrue(final["complete"])
            self.assertEqual(final["generation"]["num_valid_pngs"], 6)
            self.assertAlmostEqual(final["fid"]["score"], 42.5)
            self.assertTrue((remote_dir / "metrics.yaml").exists())
            self.assertTrue((remote_dir / "metadata.yaml").exists())

    def test_step_sweep_writes_grids_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "sweep"
            results = colab_fid.run_step_sweep(
                DummyCFGModel().eval(),
                DummyVAE(),
                output_dir=out_dir,
                checkpoint_info=CheckpointInfo("dummy.pt", "raw", 40),
                steps_list=(2, 4),
                guidance_scale=4.0,
                num_samples=4,
                batch_size=2,
                precision="fp32",
                batched_cfg=True,
                device="cpu",
                latent_shape=(4, 4, 4),
                num_classes=4,
            )
            self.assertEqual(len(results), 2)
            for row in results:
                self.assertTrue(Path(row["grid_path"]).exists())
            summary_path = out_dir / "step_sweep_summary.yaml"
            self.assertTrue(summary_path.exists())
            loaded = yaml.safe_load(summary_path.read_text())
            self.assertEqual([r["num_steps"] for r in loaded], [2, 4])

    def test_ensure_fid_stats_restores_from_local_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cached = tmp_path / "cached_stats.npz"
            cached.write_bytes(b"fake-npz-bytes")
            target = tmp_path / "pkg_stats" / "test_stats.npz"

            with patch.object(colab_fid, "cleanfid_stats_path", return_value=target):
                resolved = colab_fid.ensure_fid_stats(
                    custom_stats_name="test_stats",
                    stats_cache_uri=str(cached),
                )
            self.assertEqual(resolved, target)
            self.assertEqual(target.read_bytes(), b"fake-npz-bytes")


if __name__ == "__main__":
    unittest.main()
