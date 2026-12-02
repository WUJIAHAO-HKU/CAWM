"""Bounded observational host profiling for the unchanged native scene runner.

This is a scene-throughput diagnostic, never a policy-latency benchmark. Run it
with the same Isaac Python/environment as ``run_arm_review.sh``. The original
``arm_review.main`` owns GPU-idle admission, the shared lease, source capture,
safe control-boundary stopping and simulator cleanup; do not hold a second
outer lease around this command.

Examples (inside the configured Isaac runtime)::

    python profile_native_scene.py run --output /new/path/profile-01 \
      --max-seconds 360 -- --physics-hz 2000 --velocity-iterations 32 \
      --adhesion-mode synthetic-finite-range
    python profile_native_scene.py summarize /existing/rgb-pilot-b0

The default workload is one six-frame random-exploration episode with the
original action sampler, stored under the profile output, not the training
dataset. ``--workload inspect`` uses the original zero-action inspection
instead. Physics settings, forces, actions and render scheduling are unchanged.
The wall budget includes queueing/startup and is checked by the original runner
at safe boundaries; an individual simulator call or cleanup may overrun it. An
optional original-runner hook saves the profile before SDK cleanup, which can
terminate the interpreter without executing an outer ``finally``. A second
hook restarts cProfile after SDK bootstrap: Carb can replace the Python profiler
during startup, leaving its import frame open for the rest of the run. Such a
profile is invalid for throughput attribution. The coverage check reports this
explicitly rather than treating unrecorded scene functions as zero cost.

Reports include nested function/caller times. Inclusive times overlap and must
not be summed. GPU work is asynchronous: host time can be charged to a later
``cpu/item/numpy`` call, which is a synchronization candidate, not proof of a
device transfer. The profiler itself adds overhead. Compare source-matched
unprofiled runs before accepting a throughput improvement.
"""

from __future__ import annotations

import argparse
import cProfile
import hashlib
import json
import os
from pathlib import Path
import pstats
import runpy
import statistics
import sys
import time
import traceback
from typing import Any


_SCENE = "arm_environment.py"
_CATEGORY_NOTES = {
    "ik_solve": "Includes solver children; callers separate reset from physics ticks.",
    "physics_tick": "Encloses IK, adhesion, simulator step, writes and object updates.",
    "adhesion_wrenches": "Unchanged synthetic adhesion law and contact/surface reads.",
    "simulator_step": "Host simulation-context step, including any implicit synchronization.",
    "robot_update": "Isaac articulation update; lazy data reads may be charged elsewhere.",
    "object_update": "Isaac rigid-object update; lazy data reads may be charged elsewhere.",
    "camera_update": "Camera update/fetch after render, including forced recomputation.",
    "simulator_render": "Host renderer call; nested in scene render.",
    "scene_render": "Native render, camera refresh, actual calibration and RGB extraction.",
    "adapter_observe": "Includes scene render and public-observation conversion.",
    "rgb_annotation": "RGB-visible annotation and camera-marker audit, not privileged labels.",
    "scene_diagnostics": "Isolated diagnostics, never model observations or action inputs.",
    "serialization": "Torch serialization entry/packaging; inclusive time is not pure disk time.",
    "file_io": "Python file read/write/flush/replace and hash input reads; native I/O may be hidden.",
    "sync_sensitive_tensor_calls": "cpu/item/numpy/tolist/to; may be CPU no-ops, transfers or sync waits.",
}


def _function_dict(key: tuple[str, int, str]) -> dict[str, Any]:
    return {"file": key[0], "line": key[1], "function": key[2]}


def _categories(key: tuple[str, int, str]) -> list[str]:
    path, _, name = key
    path = path.replace("\\", "/").lower()
    base = path.rsplit("/", 1)[-1]
    result = []
    if base == "kinematics.py" and name == "solve":
        result.append("ik_solve")
    if base == _SCENE:
        result.extend({"_physics_tick": ["physics_tick"],
                       "_apply_adhesion_wrenches": ["adhesion_wrenches"],
                       "render": ["scene_render"],
                       "diagnostics": ["scene_diagnostics"],
                       "finger_contact_diagnostic": ["scene_diagnostics"],
                       "_ball_table_contacts": ["scene_diagnostics"]}.get(name, []))
    if base == "simulation_context.py" and name == "step":
        result.append("simulator_step")
    if base == "simulation_context.py" and name == "render":
        result.append("simulator_render")
    if base == "articulation.py" and name == "update":
        result.append("robot_update")
    if base == "rigid_object.py" and name == "update":
        result.append("object_update")
    if base == "camera.py" and name in {"update", "_update_buffers_impl"}:
        result.append("camera_update")
    if base == "adapter.py" and name == "observe" and "/native_model/" in path:
        result.append("adapter_observe")
    if base == "visual_measurements.py" and name in {"rgb_measurements", "camera_marker_audit"}:
        result.append("rgb_annotation")
    if path.endswith("/torch/serialization.py") and name in {"save", "_save"}:
        result.append("serialization")
    if (base in {"pathlib.py", "__init__.py"} and name in {
            "read_bytes", "write_bytes", "write_text", "read_text", "replace"}
            or path == "~" and any(token in name for token in (
                "_io.BufferedWriter", "_io.TextIOWrapper", "_io.BufferedReader",
                "_io.FileIO", "posix.rename", "posix.replace"))):
        result.append("file_io")
    if path == "~" and "torch" in name.lower() and any(
            f"'{op}'" in name for op in ("cpu", "item", "numpy", "tolist", "to")):
        result.append("sync_sensitive_tensor_calls")
    return result


def _caller_dict(key, value) -> dict[str, Any]:
    # cProfile/pstats uses (primitive_calls, total_calls, self_s, cumulative_s).
    if isinstance(value, tuple) and len(value) == 4:
        cc, nc, tt, ct = value
        return dict(**_function_dict(key), primitive_calls=cc, calls=nc,
                    self_s=tt, inclusive_s=ct)
    # Kept for reading profiles produced by a different stdlib profiler.
    return dict(**_function_dict(key), calls=value, self_s=None, inclusive_s=None)


def profile_summary(profile: cProfile.Profile | str | Path, top: int = 80) -> dict[str, Any]:
    stats = pstats.Stats(str(profile) if isinstance(profile, Path) else profile)
    buckets = {key: dict(note=value, calls=0, primitive_calls=0,
                         self_s=0., inclusive_s=0., functions=[])
               for key, value in _CATEGORY_NOTES.items()}
    all_functions = []
    for key, (cc, nc, tt, ct, callers) in stats.stats.items():
        entry = dict(**_function_dict(key), primitive_calls=cc, calls=nc,
                     self_s=tt, inclusive_s=ct,
                     callers=sorted((_caller_dict(k, v) for k, v in callers.items()),
                                    key=lambda row: row.get("inclusive_s") or 0., reverse=True))
        all_functions.append(entry)
        for category in _categories(key):
            bucket = buckets[category]
            bucket["calls"] += nc
            bucket["primitive_calls"] += cc
            bucket["self_s"] += tt
            bucket["inclusive_s"] += ct
            bucket["functions"].append(entry)
    for bucket in buckets.values():
        bucket["functions"].sort(key=lambda row: row["inclusive_s"], reverse=True)
        bucket["self_fraction_of_profiled_time"] = (
            bucket["self_s"] / stats.total_tt if stats.total_tt else None)
    ticks = buckets["physics_tick"]
    return dict(
        schema="qawm-scene-host-profile-v1", total_host_profiled_s=stats.total_tt,
        primitive_calls=stats.prim_calls, total_calls=stats.total_calls,
        overlap_warning="Inclusive categories/functions are nested; do not sum them.",
        timing_scope="Observational host wall time, including profiler overhead; not GPU kernel or policy latency.",
        mean_host_physics_tick_inclusive_s=(ticks["inclusive_s"] / ticks["calls"]
                                          if ticks["calls"] else None),
        categories=buckets,
        top_by_inclusive=sorted(all_functions, key=lambda row: row["inclusive_s"], reverse=True)[:top],
        top_by_self=sorted(all_functions, key=lambda row: row["self_s"], reverse=True)[:top],
    )


def summarize_run(run: Path) -> dict[str, Any]:
    """Read metadata only; never load shards, import Torch or edit the run."""
    run = run.resolve()
    def read(name):
        path = run / name
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    status = read("status.json")
    manifest = read("dataset/manifest.json")
    collection = read("collection-status.json")
    result = dict(run=str(run), phase=status.get("phase"), cleanup=status.get("cleanup"),
                  error=status.get("error"),
                  control_steps=status.get("steps", read("report.json").get("control_steps")),
                  scope="Read-only original run metadata; no per-policy latency or GPU attribution.")
    if not manifest:
        result["available_metadata"] = sorted(p.name for p in run.glob("*.json"))
        return result
    episodes = manifest.get("episodes", [])
    frames = sum(int(e.get("frame_count", 0)) for e in episodes)
    controls = sum(max(0, int(e.get("frame_count", 0)) - 1) for e in episodes)
    start = manifest.get("created_epoch")
    stop = collection.get("updated_epoch")
    elapsed = stop - start if start is not None and stop is not None and stop >= start else None
    timestamps = []
    for episode in episodes:
        shard = (run / "dataset" / episode["shard"]).resolve()
        if not shard.is_relative_to(run / "dataset"):
            raise ValueError("Manifest shard escapes the dataset directory")
        timestamps.append(shard.stat().st_mtime if shard.is_file() else None)
    intervals = [b-a for a, b in zip(timestamps, timestamps[1:])
                 if a is not None and b is not None and b >= a]
    config = manifest.get("scene_config", {})
    result.update(
        manifest_sha256=hashlib.sha256((run / "dataset/manifest.json").read_bytes()).hexdigest(),
        completed_episodes=len(episodes), observation_frames=frames, executed_controls=controls,
        collection_wall_s=elapsed,
        collection_wall_scope="Calibration, resets, controls, RGB, annotation and serialization; excludes renderer startup before manifest.",
        wall_s_per_episode=elapsed/len(episodes) if elapsed is not None and episodes else None,
        wall_s_per_control_including_reset_and_io=elapsed/controls if elapsed is not None and controls else None,
        naive_projection_128x300_controls_hours=elapsed/controls*128*300/3600 if elapsed is not None and controls else None,
        projection_warning="Linear extrapolation, not a measured evaluation cost; short-episode reset overhead may overestimate long episodes.",
        shard_completion_intervals_s=intervals,
        median_shard_completion_interval_s=statistics.median(intervals) if intervals else None,
        shard_time_warning="File modification times are useful only for original uncopied recordings.",
        physics_hz=manifest.get("physics_hz"), control_hz=manifest.get("control_hz"),
        selected_scene_config={key: config.get(key) for key in (
            "physics_rate_contact_audit", "adhesion_mode", "solver_velocity_iterations",
            "arm_servo_mode", "finger_inertial_model", "object_shape")},
    )
    return result


def _run(args, forwarded) -> int:
    runner = Path(__file__).resolve().with_name("arm_review.py")
    forbidden = {"--output", "--project", "--mode", "--episodes", "--episode-steps",
                 "--stop-at-epoch", "--concurrent-review", "--other-run"}
    for value in forwarded:
        if value.split("=", 1)[0] in forbidden:
            raise ValueError("Use wrapper arguments for workload/output; concurrency is disabled: " + value)
    if args.max_seconds <= 0 or args.episode_steps < 2:
        raise ValueError("A positive safe-stop budget and at least two episode observations are required")
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError("Profile output must be a new directory: " + str(out))
    # The original recorder publishes videos in one shared directory and uses
    # the scene-output basename as run_id. A constant child name ("scene")
    # would collide across independent profile outputs and must not be used.
    scene_out = out / (out.name + "-scene")
    argv = [str(runner), "--project", str(args.project.resolve()), "--output", str(scene_out),
            "--mode", args.workload, "--stop-at-epoch", str(time.time() + args.max_seconds)]
    if args.workload == "collect-exploration":
        argv += ["--episodes", "1", "--episode-steps", str(args.episode_steps), "--data-split", "pilot"]
    argv += forwarded
    record = dict(schema="qawm-scene-host-profile-launch-v1", argv=argv,
                  pid=os.getpid(), started_epoch=time.time(), max_wall_budget_s=args.max_seconds,
                  workload=args.workload, source_sha256=hashlib.sha256(runner.read_bytes()).hexdigest(),
                  scene_output=str(scene_out),
                  profiler_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  physics_and_actions="Unmodified original runner; no timestep/iteration/force/action override by profiler.",
                  admission="Original runner owns the shared lease and GPU-idle preflight; outer lease prohibited.",
                  scope="Scene-throughput diagnostic only; profiler adds overhead; not policy latency.",
                  data_use="Profile output only; not successful demonstrations or official evaluation episodes.")
    if args.dry_run:
        print(json.dumps(record, indent=2))
        return 0
    out.mkdir(parents=True, exist_ok=False)
    (out / "profile-launch.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    profiler = cProfile.Profile()
    old_argv = sys.argv
    old_path = sys.path.copy()
    missing = object()
    hook_name = "_qawm_scene_profile_before_cleanup"
    start_hook_name = "_qawm_scene_profile_after_startup"
    old_hooks = {name: getattr(sys, name, missing) for name in (hook_name, start_hook_name)}
    exit_code = 0
    error = None
    saved_report = None
    startup_hook_seen = False
    profile_started_epoch = record["started_epoch"]

    def after_startup():
        nonlocal profiler, startup_hook_seen, profile_started_epoch
        if startup_hook_seen:
            return
        # Carb's native profiler can replace CPython's hook on import. Drop
        # those incomplete bootstrap frames; never attribute their dangling
        # elapsed time to importing a native extension.
        profiler.disable()
        profiler = cProfile.Profile()
        startup_hook_seen = True
        profile_started_epoch = time.time()
        profiler.enable()

    def save_profile(boundary="before_cleanup"):
        nonlocal saved_report
        if saved_report is not None:
            return
        profiler.disable()
        stopped = time.time()
        profiler.dump_stats(str(out / "profile.pstats"))
        report = profile_summary(profiler, args.top)
        original_run = summarize_run(scene_out)
        expected_ticks = bool(original_run.get("control_steps"))
        observed_ticks = report["categories"]["physics_tick"]["calls"]
        coverage_valid = bool(observed_ticks) if expected_ticks else None
        report.update(started_epoch=record["started_epoch"], profile_stopped_epoch=stopped,
                      profile_started_epoch=profile_started_epoch,
                      sdk_startup_restart_hook_seen=startup_hook_seen,
                      startup_and_queue_wall_s=(profile_started_epoch-record["started_epoch"]
                                                if startup_hook_seen else None),
                      scene_call_coverage_valid=coverage_valid,
                      valid_for_completed_scene_throughput=(
                          original_run.get("phase") == "complete" and coverage_valid is True),
                      scene_error=original_run.get("error"),
                      coverage_warning=("Scene control steps exist, but no physics tick was captured. "
                                        "SDK may have replaced the Python profiling hook; "
                                        "do not interpret this profile as throughput attribution."
                                        if coverage_valid is False else None),
                      capture_boundary=boundary,
                      wrapper_exit_code=None if boundary == "before_cleanup" else exit_code,
                      cleanup_returned=False, error=error,
                      original_run=original_run)
        report["timing_scope"] += (" Capture stops before simulator cleanup when the runner hook is available; "
                                   "otherwise includes cleanup until outer finally.")
        report["timing_scope"] += (" SDK bootstrap/queue excluded; captured by separate wall counter."
                                   if startup_hook_seen else " Queue/startup remain included.")
        tmp = out / "profile-summary.json.tmp"
        tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        tmp.replace(out / "profile-summary.json")
        saved_report = report

    def before_cleanup():
        # Profiling is observational. A reporting failure must not prevent the
        # original environment from closing or releasing its shared lease.
        try:
            save_profile()
        except Exception:
            traceback.print_exc()

    try:
        # arm_review imports local lifecycle before installing its own captured
        # contact_physics_v1 package. Match normal direct-script import semantics.
        sys.path.insert(0, str(runner.parent))
        sys.argv = argv
        setattr(sys, hook_name, before_cleanup)
        setattr(sys, start_hook_name, after_startup)
        profiler.enable()
        runpy.run_path(str(runner), run_name="__main__")
    except SystemExit as exc:
        exit_code = exc.code if isinstance(exc.code, int) else int(exc.code is not None)
        if exit_code:
            error = repr(exc)
    except BaseException:
        exit_code = 1
        error = traceback.format_exc()
    finally:
        profiler.disable()
        sys.argv = old_argv
        sys.path[:] = old_path
        for name, old_hook in old_hooks.items():
            if old_hook is missing:
                if hasattr(sys, name):
                    delattr(sys, name)
            else:
                setattr(sys, name, old_hook)
        save_profile("outer_finally")
        report = saved_report
        report.update(ended_epoch=time.time(), wrapper_exit_code=exit_code,
                      cleanup_returned=True, error=error,
                      original_run=summarize_run(scene_out))
        tmp = out / "profile-summary.json.tmp"
        tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        tmp.replace(out / "profile-summary.json")
        print(json.dumps(dict(profile=str(out), wrapper_exit_code=exit_code,
                              original_phase=report["original_run"].get("phase"),
                              host_profiled_s=report["total_host_profiled_s"], error=error), indent=2))
    return exit_code


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Profile unchanged original runner under its own GPU admission")
    run.add_argument("--project", type=Path, default=Path("/opt/data/private/qawm_assembly"))
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--workload", choices=["inspect", "contact-probe", "collect-exploration"], default="collect-exploration")
    run.add_argument("--episode-steps", type=int, default=6)
    run.add_argument("--max-seconds", type=float, default=360)
    run.add_argument("--top", type=int, default=80)
    run.add_argument("--dry-run", action="store_true", help="Print launch contract without importing Isaac or making files")
    summary = commands.add_parser("summarize", help="Read-only metadata rates; no Torch/Isaac/GPU")
    summary.add_argument("run", type=Path)
    summary.add_argument("--output", type=Path, help="Optional new JSON file outside the original run")
    stats = commands.add_parser("stats", help="Summarize an existing pstats file without Isaac/GPU")
    stats.add_argument("profile", type=Path)
    stats.add_argument("--top", type=int, default=80)
    args, rest = parser.parse_known_args(argv)
    if args.command == "run":
        return _run(args, rest[1:] if rest[:1] == ["--"] else rest)
    if rest:
        parser.error("Unexpected arguments: " + " ".join(rest))
    result = summarize_run(args.run) if args.command == "summarize" else profile_summary(args.profile, args.top)
    encoded = json.dumps(result, indent=2)
    if args.command == "summarize" and args.output:
        output = args.output.resolve()
        if output.is_relative_to(args.run.resolve()):
            raise ValueError("A read-only run summary must be written outside the original run")
        with output.open("x", encoding="utf-8") as stream:
            stream.write(encoded + "\n")
    else:
        print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
