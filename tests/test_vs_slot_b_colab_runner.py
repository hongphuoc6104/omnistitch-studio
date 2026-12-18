"""Unit tests for Slot B deterministic Colab job packager & one-shot failover runner.

Covers all `#195` engineering & HANDBOOK invariants in <3s on CPU with 0 `/tmp` writes:
- Deterministic PAX `.tar.gz` (`CASE-019`) + internal symlink materialization & external
  symlink rejection (`CASE-005`).
- Failover target selection chain `ultra_b -> ultra_a -> cli_l4_direct` (`#178`, `#182`).
- OAuth token, Bearer header & URL query-string scrubbing (`CASE-006`).
- Multi-chunk upload verification (`CASE-011`), Drive queue atomic submission & CLI L4
  `file-child` background dispatch (`CASE-016`), and one-shot artifact pull (`#29`, `#173`).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import unittest
from typing import Dict, List

from tools.vs_methods.slot_b import colab_runner as cr


class TestSlotBColabRunner(unittest.TestCase):
    """Fast CPU-only test suite keeping all scratch data strictly under Slot B `.scratch/`."""

    def setUp(self) -> None:
        self.scratch_root = (
            cr.DEFAULT_SLOT_B_SCRATCH_DIR / f"ut_colab_runner_{os.getpid()}"
        )
        if self.scratch_root.exists():
            shutil.rmtree(self.scratch_root)
        self.scratch_root.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if self.scratch_root.exists():
            shutil.rmtree(self.scratch_root, ignore_errors=True)

    def _make_fixture_slot_b_dir(self) -> Path:
        fix_dir = self.scratch_root / "fixture_slot_b"
        fix_dir.mkdir(parents=True, exist_ok=True)
        (fix_dir / "__init__.py").write_text('"""Fixture slot_b."""\n', encoding="utf-8")
        (fix_dir / "train.py").write_text(
            "def main():\n    return 0\n\nif __name__ == '__main__':\n    raise SystemExit(main())\n",
            encoding="utf-8",
        )
        internal_target = self.scratch_root / "shared_slot_b_cfg.json"
        internal_target.write_text('{"amp": "bf16", "slot": "slot_b"}\n', encoding="utf-8")
        os.symlink(internal_target, fix_dir / "linked_cfg.json")
        return fix_dir

    def test_deterministic_pax_bundle_and_internal_symlink_materialization(self) -> None:
        fix_slot_b = self._make_fixture_slot_b_dir()
        tar_a = self.scratch_root / "bundle_a.tar.gz"
        tar_b = self.scratch_root / "bundle_b.tar.gz"

        meta_a = cr.build_slot_b_job_bundle(
            output_tar_gz=tar_a,
            job_id="sb_smoke_01",
            slot_b_dir=fix_slot_b,
            train_args=("--epochs", "1", "--mag", "10X"),
            scratch_dir=self.scratch_root / "pack_scratch",
        )
        meta_b = cr.build_slot_b_job_bundle(
            output_tar_gz=tar_b,
            job_id="sb_smoke_01",
            slot_b_dir=fix_slot_b,
            train_args=("--epochs", "1", "--mag", "10X"),
            scratch_dir=self.scratch_root / "pack_scratch",
        )

        self.assertEqual(
            meta_a["sha256"],
            meta_b["sha256"],
            "PAX .tar.gz SHA256 must be 100% deterministic across invocations (CASE-019)",
        )
        self.assertEqual(tar_a.read_bytes(), tar_b.read_bytes())
        self.assertIn(
            "tools/vs_methods/slot_b/linked_cfg.json",
            meta_a["materialized_symlinks"],
        )

        with tarfile.open(tar_a, "r:gz") as tf:
            members = tf.getmembers()
            self.assertTrue(all(not m.issym() and not m.islnk() for m in members))
            self.assertTrue(all(m.mtime == 0 and m.uid == 0 and m.gid == 0 for m in members))
            names = {m.name for m in members}
            required_members = {
                "tools/__init__.py",
                "tools/vs_methods/__init__.py",
                "tools/vs_bench/data.py",
                "tools/vs_bench/metrics.py",
                "tools/vs_bench/tiled_infer.py",
                "tools/vs_methods/slot_b/__init__.py",
                "tools/vs_methods/slot_b/train.py",
                "tools/vs_methods/slot_b/linked_cfg.json",
                "tools/slot_b/__init__.py",
                "tools/slot_b/train.py",
                "synth_pair_pipeline/physics_simulator.py",
                "synth_pair_pipeline/hybrid_degrad_net.py",
                "synth_pair_pipeline/sim2real_trainer_spec.py",
                "manifests/ctup_cohort_manifest.json",
                "colab_ops/atomic_checkpoint.py",
                "run_slot_b_job.sh",
                "bundle_manifest.json",
            }
            self.assertTrue(required_members.issubset(names))

            runner_member = tf.getmember("run_slot_b_job.sh")
            self.assertEqual(runner_member.mode, 0o755)
            runner_txt = tf.extractfile(runner_member).read().decode("utf-8")
            self.assertIn("set -euo pipefail", runner_txt)
            self.assertIn("trap write_exit_status EXIT", runner_txt)
            self.assertIn("exit_status.json", runner_txt)
            self.assertIn("include-system-site-packages", runner_txt)
            self.assertIn("shared_runs/${CTUP_JOB_ID}", runner_txt)
            self.assertIn("CTUP_RESUME_CKPT", runner_txt)
            self.assertIn("tools.vs_methods.slot_b.train", runner_txt)

    def test_external_symlink_and_cross_slot_guards(self) -> None:
        bad_slot_b = self.scratch_root / "bad_slot_b"
        bad_slot_b.mkdir(parents=True, exist_ok=True)
        (bad_slot_b / "__init__.py").write_text("", encoding="utf-8")
        os.symlink("/etc/hosts", bad_slot_b / "escape_hosts.txt")

        with self.assertRaises(ValueError):
            cr.build_slot_b_job_bundle(
                output_tar_gz=self.scratch_root / "bad.tar.gz",
                job_id="sb_bad_sym",
                slot_b_dir=bad_slot_b,
                scratch_dir=self.scratch_root,
            )

        # Output outside workspace root (/tmp) must be rejected (Disk Rule #29 & AGENTS.md §4.1)
        with self.assertRaises(ValueError):
            cr.build_slot_b_job_bundle(
                output_tar_gz="/tmp/forbidden_slot_b.tar.gz",
                job_id="sb_tmp_check",
                scratch_dir=self.scratch_root,
            )

        # Cross-slot job IDs and traversal strings must be rejected
        for forbidden_id in ("slot_a_train", "slot-c-smoke", "ta_job1", "tc_job2", "../escape"):
            with self.assertRaises(ValueError):
                cr.validate_slot_b_job_id(forbidden_id)

    def test_live_slot_b_directory_bundle_packaging(self) -> None:
        live_tar = self.scratch_root / "live_slot_b.tar.gz"
        meta = cr.build_slot_b_job_bundle(
            output_tar_gz=live_tar,
            job_id="sb_live_check",
            scratch_dir=self.scratch_root / "live_scratch",
        )
        self.assertTrue(live_tar.is_file())
        self.assertEqual(len(meta["sha256"]), 64)
        with tarfile.open(live_tar, "r:gz") as tf:
            self.assertIn("tools/vs_methods/slot_b/colab_runner.py", tf.getnames())

    def test_failover_selection_ub_to_ua_to_cli_l4(self) -> None:
        # 1. Primary ultra_b healthy -> chosen directly
        probe_primary_ok = {
            "workers": {
                "ultra_b": {
                    "exists": True,
                    "online": True,
                    "state": "idle",
                    "heartbeat_age_s": 42.0,
                    "disk_free_gb": 118.5,
                },
                "ultra_a": {
                    "exists": True,
                    "online": True,
                    "state": "idle",
                    "heartbeat_age_s": 15.0,
                    "disk_free_gb": 140.0,
                },
            },
            "cli_l4": {"online": True, "disk_free_gb": 92.0},
        }
        sel1 = cr.select_slot_b_target(probe_primary_ok)
        self.assertEqual(sel1["mode"], "drive_queue")
        self.assertEqual(sel1["target_worker"], "ultra_b")
        self.assertFalse(sel1["is_failover"])

        # 2. ultra_b stale (>300s) or disk_low -> failover to ultra_a A100-80GB queue
        probe_ub_stale = {
            "workers": {
                "ultra_b": {
                    "exists": True,
                    "online": True,
                    "state": "idle",
                    "heartbeat_age_s": 345.0,
                    "disk_free_gb": 110.0,
                },
                "ultra_a": {
                    "exists": True,
                    "online": True,
                    "state": "running_job",
                    "heartbeat_age_s": 18.0,
                    "disk_free_gb": 120.0,
                    "queue_len": 0,
                },
            },
            "cli_l4": {"online": True, "disk_free_gb": 92.0},
        }
        sel2 = cr.select_slot_b_target(probe_ub_stale)
        self.assertEqual(sel2["mode"], "drive_queue")
        self.assertEqual(sel2["target_worker"], "ultra_a")
        self.assertTrue(sel2["is_failover"])

        # Optional fast-smoke bypass when ultra_a is busy running Slot A
        sel2_fast = cr.select_slot_b_target(
            probe_ub_stale, prefer_cli_l4_if_ua_busy=True
        )
        self.assertEqual(sel2_fast["mode"], "cli_l4_direct")
        self.assertEqual(sel2_fast["target_worker"], "cli_l4_direct")

        # 3. Both ultra_b (missing) & ultra_a (disk_low) unavailable -> cli_l4_direct
        probe_only_cli = {
            "workers": {
                "ultra_b": {"exists": False, "online": False, "state": "missing"},
                "ultra_a": {
                    "exists": True,
                    "online": True,
                    "state": "disk_low",
                    "heartbeat_age_s": 12.0,
                    "disk_free_gb": 8.0,
                },
            },
            "cli_l4": {
                "profile": "ultra_a",
                "session": cr.DEFAULT_CONTROL_SESSION,
                "online": True,
                "disk_free_gb": 88.0,
            },
        }
        sel3 = cr.select_slot_b_target(probe_only_cli)
        self.assertEqual(sel3["mode"], "cli_l4_direct")
        self.assertEqual(sel3["target_worker"], "cli_l4_direct")
        self.assertEqual(sel3["control_session"], cr.DEFAULT_CONTROL_SESSION)
        self.assertTrue(sel3["is_failover"])

        # 4. Disabling CLI L4 fallback when all web workers are down raises RuntimeError
        with self.assertRaises(RuntimeError):
            cr.select_slot_b_target(probe_only_cli, allow_cli_l4_fallback=False)

    def test_oauth_and_query_string_scrubbing(self) -> None:
        raw = (
            "Upload failed https://colab.research.google.com/tun/m/assign?authuser=0&token=sec_9988 "
            "Bearer ya29.a0AfH6SMBxSecretTokenValue12345 "
            "refresh=1//0gSuperSecretRefreshTokenAbcdef1234567 "
            '{"access_token": "json_secret_abc", "refresh_token": "json_ref_xyz"} '
            "Authorization: Bearer raw_jwt_secret_token"
        )
        cleaned = cr.scrub_secrets(raw)
        for leaked in (
            "sec_9988",
            "ya29.a0AfH6SMBxSecretTokenValue12345",
            "1//0gSuperSecretRefreshTokenAbcdef1234567",
            "json_secret_abc",
            "json_ref_xyz",
            "raw_jwt_secret_token",
        ):
            self.assertNotIn(leaked, cleaned)
        self.assertIn("?[redacted]", cleaned)
        self.assertIn("[redacted_oauth_token]", cleaned)

    def test_chunked_upload_and_submit_both_queue_and_cli_l4_modes(self) -> None:
        fix_slot_b = self._make_fixture_slot_b_dir()
        tar_p = self.scratch_root / "job_code.tar.gz"
        pack_meta = cr.build_slot_b_job_bundle(
            output_tar_gz=tar_p,
            job_id="sb_unit_job",
            slot_b_dir=fix_slot_b,
            scratch_dir=self.scratch_root / "pack",
        )

        uploaded_parts: Dict[str, bytes] = {}
        exec_scripts: List[str] = []
        ws_real = str(cr.WORKSPACE_ROOT.resolve())

        def _mock_runner(cmd: List[str], **_kwargs) -> subprocess.CompletedProcess:
            self.assertNotIn("stop", cmd)
            if "upload" in cmd:
                up_idx = cmd.index("upload")
                local_src = Path(cmd[up_idx + 1])
                remote_dst = cmd[up_idx + 2]
                self.assertTrue(str(local_src.resolve()).startswith(ws_real))
                uploaded_parts[os.path.basename(remote_dst)] = local_src.read_bytes()
                return subprocess.CompletedProcess(cmd, 0, stdout="UPLOAD_OK\n", stderr="")

            if "exec" in cmd:
                f_idx = cmd.index("--file") + 1
                script_p = Path(cmd[f_idx])
                self.assertTrue(
                    str(script_p.resolve()).startswith(
                        str(cr.DEFAULT_SLOT_B_SCRATCH_DIR.resolve())
                    ),
                    "Temp exec script must reside under Slot B .scratch/ (0 /tmp bytes)",
                )
                code_txt = script_p.read_text(encoding="utf-8")
                exec_scripts.append(code_txt)

                if "SLOT_B_MKDIR_OK" in code_txt:
                    return subprocess.CompletedProcess(
                        cmd, 0, stdout="SLOT_B_MKDIR_OK\n", stderr=""
                    )
                if "SLOT_B_UPLOAD_VERIFIED" in code_txt:
                    reassembled = b"".join(
                        uploaded_parts[k] for k in sorted(uploaded_parts.keys())
                    )
                    self.assertEqual(
                        hashlib.sha256(reassembled).hexdigest(), pack_meta["sha256"]
                    )
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        stdout=f"SLOT_B_UPLOAD_VERIFIED {pack_meta['sha256']}\n",
                        stderr="",
                    )
                if cr._PROBE_JSON_BEGIN in code_txt:
                    fake_probe = {
                        "drive_mounted": True,
                        "workers": {
                            "ultra_b": {"exists": False, "online": False, "state": "missing"},
                            "ultra_a": {
                                "exists": True,
                                "online": True,
                                "healthy": True,
                                "state": "idle",
                                "heartbeat_age_s": 10.0,
                                "disk_free_gb": 130.0,
                                "queue_len": 0,
                            },
                        },
                        "cli_l4": {"online": True, "disk_free_gb": 90.0, "data_4x_ready": True, "data_10x_ready": True},
                    }
                    out = (
                        f"[colab] banner\n{cr._PROBE_JSON_BEGIN}\n"
                        f"{json.dumps(fake_probe)}\n{cr._PROBE_JSON_END}\n"
                    )
                    return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
                if cr._SUBMIT_JSON_BEGIN in code_txt:
                    if "cli_l4_running.json" in code_txt:
                        payload = {
                            "code_dir": "/content/ctup_jobs/sb_unit_job/code",
                            "resume_ckpt": "/content/drive/MyDrive/CTU_P_Runs_202612/shared_runs/sb_unit_job/checkpoints/last_checkpoint.pth",
                        }
                    else:
                        payload = {
                            "queue_file": "/content/drive/MyDrive/CTU_P_Runs_202612/workers/ultra_a/queue/005_sb_unit_job.json",
                            "resume_ckpt": None,
                        }
                    out = f"{cr._SUBMIT_JSON_BEGIN}\n{json.dumps(payload)}\n{cr._SUBMIT_JSON_END}\n"
                    return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
                if "FILE_CHILD_BG_PID" in code_txt:
                    self.assertIn("start_new_session=True", code_txt)
                    return subprocess.CompletedProcess(
                        cmd, 0, stdout="FILE_CHILD_BG_PID 42424\n", stderr=""
                    )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        # Mode A: Auto-probe fails over from missing ultra_b -> ultra_a queue
        res_queue = cr.submit_slot_b_job(
            job_id="sb_unit_job",
            bundle_tar_gz=tar_p,
            priority=5,
            chunk_bytes=8192,  # force multi-chunk splitting
            scratch_dir=self.scratch_root / "sub_scratch",
            runner=_mock_runner,
        )
        self.assertEqual(res_queue["mode"], "drive_queue")
        self.assertEqual(res_queue["target_worker"], "ultra_a")
        self.assertTrue(res_queue["is_failover"])
        self.assertGreater(res_queue["upload"]["chunks"], 2)
        self.assertEqual(res_queue["upload"]["sha256"], pack_meta["sha256"])
        self.assertTrue(res_queue["queue_file"].endswith("/workers/ultra_a/queue/005_sb_unit_job.json"))

        # Mode B: Direct CLI L4 file-child execution with auto-resumed checkpoint
        uploaded_parts.clear()
        res_cli = cr.submit_slot_b_job(
            job_id="sb_unit_job",
            bundle_tar_gz=tar_p,
            target_selection={
                "mode": "cli_l4_direct",
                "target_worker": "cli_l4_direct",
                "is_failover": True,
                "reason": "unit_test_cli_l4",
            },
            chunk_bytes=16384,
            scratch_dir=self.scratch_root / "sub_scratch",
            runner=_mock_runner,
        )
        self.assertEqual(res_cli["mode"], "cli_l4_direct")
        self.assertEqual(res_cli["bg_pid"], 42424)
        self.assertTrue(res_cli["resume_ckpt"].endswith("last_checkpoint.pth"))

    def test_inspect_and_pull_job_scrubs_secrets_and_pulls_light_artifacts_only(self) -> None:
        metrics_bytes = json.dumps({"step": 200, "J_rank": 0.812, "gates_all_pass": True}).encode(
            "utf-8"
        )
        panel_bytes = b"\x89PNG\r\n\x1a\nfake_1to1_native_panel"
        heavy_ckpt_bytes = b"should_never_be_downloaded"

        remote_blobs = {
            "/content/drive/MyDrive/CTU_P_Runs_202612/shared_runs/sb_eval_01/metrics.json": metrics_bytes,
            "/content/drive/MyDrive/CTU_P_Runs_202612/shared_runs/sb_eval_01/panels/val_step200.png": panel_bytes,
            "/content/drive/MyDrive/CTU_P_Runs_202612/shared_runs/sb_eval_01/checkpoints/last_checkpoint.pth": heavy_ckpt_bytes,
        }

        def _inspect_runner(cmd: List[str], **_kwargs) -> subprocess.CompletedProcess:
            if "exec" in cmd:
                fake_inspect = {
                    "job_id": "sb_eval_01",
                    "slot": "slot_b",
                    "job_state": "running",
                    "shared_run_dir": "/content/drive/MyDrive/CTU_P_Runs_202612/shared_runs/sb_eval_01",
                    "queued": [],
                    "running": [{"worker": "ultra_b", "attempt": 1}],
                    "done": [],
                    "metrics": json.loads(metrics_bytes.decode("utf-8")),
                    "checkpoints": [
                        {"name": "last_checkpoint.pth", "bytes": 150_000_000, "verified": True}
                    ],
                    "log_tail": (
                        "step=200 loss=0.142 https://www.googleapis.com/upload/drive/v3?uploadType=resumable&key=SECRET_KEY_77 "
                        "token=ya29.a0SecretLiveLogToken999"
                    ),
                    "remote_artifacts": [
                        {
                            "rel_path": "metrics.json",
                            "remote_path": "/content/drive/MyDrive/CTU_P_Runs_202612/shared_runs/sb_eval_01/metrics.json",
                            "bytes": len(metrics_bytes),
                            "sha256": cr.sha256_bytes(metrics_bytes),
                        },
                        {
                            "rel_path": "panels/val_step200.png",
                            "remote_path": "/content/drive/MyDrive/CTU_P_Runs_202612/shared_runs/sb_eval_01/panels/val_step200.png",
                            "bytes": len(panel_bytes),
                            "sha256": cr.sha256_bytes(panel_bytes),
                        },
                        {
                            "rel_path": "checkpoints/last_checkpoint.pth",
                            "remote_path": "/content/drive/MyDrive/CTU_P_Runs_202612/shared_runs/sb_eval_01/checkpoints/last_checkpoint.pth",
                            "bytes": len(heavy_ckpt_bytes),
                            "sha256": cr.sha256_bytes(heavy_ckpt_bytes),
                        },
                    ],
                }
                out = f"{cr._INSPECT_JSON_BEGIN}\n{json.dumps(fake_inspect)}\n{cr._INSPECT_JSON_END}\n"
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

            if "download" in cmd:
                dl_idx = cmd.index("download")
                r_path = cmd[dl_idx + 1]
                l_path = Path(cmd[dl_idx + 2])
                self.assertNotIn(".pth", r_path, "Must never download heavy .pth checkpoints (#29)")
                l_path.write_bytes(remote_blobs[r_path])
                return subprocess.CompletedProcess(cmd, 0, stdout="DL_OK\n", stderr="")

            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        local_runs = self.scratch_root / "runs"
        rep = cr.inspect_and_pull_job(
            job_id="sb_eval_01",
            local_runs_root=local_runs,
            scratch_dir=self.scratch_root / "ins_scratch",
            runner=_inspect_runner,
        )

        self.assertEqual(rep["job_state"], "running")
        self.assertNotIn("SECRET_KEY_77", rep["log_tail"])
        self.assertNotIn("ya29.a0SecretLiveLogToken999", rep["log_tail"])

        pulled_rels = {item["rel_path"] for item in rep["pulled_artifacts"]}
        self.assertEqual(pulled_rels, {"metrics.json", "panels/val_step200.png"})
        self.assertTrue((local_runs / "sb_eval_01" / "metrics.json").is_file())
        self.assertTrue((local_runs / "sb_eval_01" / "panels" / "val_step200.png").is_file())
        self.assertFalse(
            (local_runs / "sb_eval_01" / "checkpoints" / "last_checkpoint.pth").exists()
        )

    def test_fork_deadlock_and_hard_timeout_guards(self) -> None:
        from tools.vs_methods.slot_b.train import SlotBTrainRunConfig, build_arg_parser

        self.assertEqual(SlotBTrainRunConfig().num_workers, 0)
        parsed = build_arg_parser().parse_args([])
        self.assertEqual(parsed.num_workers, 0)

        script = cr.render_slot_b_job_script(job_id="sb_watchdog_check")
        self.assertIn("CTUP_HARD_TIMEOUT_SEC", script)
        self.assertIn("timeout --signal=TERM --kill-after=30", script)
        self.assertIn("OMP_NUM_THREADS", script)


if __name__ == "__main__":
    unittest.main()
