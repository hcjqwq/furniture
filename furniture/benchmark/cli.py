import argparse
import json
import os

from furniture.benchmark.compare import add_compare_parser, run_compare_command
from furniture.benchmark.core.config import BenchmarkConfig, load_config
from furniture.benchmark.runner import FurnitureBenchmarkRunner


def _default_assets_path():
    return os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "env",
        "models",
        "assets",
        "objects",
    )


def build_parser():
    parser = argparse.ArgumentParser(prog="furnbench")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run")
    run_p.add_argument("--config", type=str, required=True)

    bench_p = sub.add_parser("benchmark")
    bench_p.add_argument("--config", type=str, required=True)
    bench_p.add_argument("--num-runs", type=int, default=None)

    val_p = sub.add_parser("validate-config")
    val_p.add_argument("config", type=str)

    quick_p = sub.add_parser("quick-run")
    quick_p.add_argument("--target", type=str, required=True)
    quick_p.add_argument("--base-dir", type=str, default="render_image")
    quick_p.add_argument("--log-dir", type=str, default="logs")
    quick_p.add_argument("--reasoning-effort", type=str, default="high", choices=["low", "medium", "high"])
    quick_p.add_argument("--mode", type=str, default="disassembly", choices=["disassembly", "graph_once"])
    quick_p.add_argument("--multi", action="store_true")
    quick_p.add_argument("--max-steps", type=int, default=20)
    add_compare_parser(sub)
    return parser


def _load_cfg(path: str) -> BenchmarkConfig:
    cfg = load_config(path)
    cfg.validate()
    return cfg


def cmd_run(args):
    cfg = _load_cfg(args.config)
    runner = FurnitureBenchmarkRunner(cfg)
    summary = runner.run()
    print(json.dumps(summary, ensure_ascii=False))


def cmd_benchmark(args):
    cfg = _load_cfg(args.config)
    if args.num_runs is not None:
        cfg.runner.num_runs = int(args.num_runs)
    cfg.validate()
    runner = FurnitureBenchmarkRunner(cfg)
    summary = runner.run()
    print(json.dumps(summary, ensure_ascii=False))


def cmd_validate(args):
    cfg = _load_cfg(args.config)
    print(cfg.to_json())


def cmd_quick_run(args):
    cfg = BenchmarkConfig()
    cfg.task.target = args.target
    cfg.task.targets = []
    cfg.task.all_targets = False
    cfg.task.assets_path = _default_assets_path()
    cfg.task.base_dir = args.base_dir
    cfg.task.mode = str(args.mode)
    cfg.task.multi_round = bool(args.multi)
    cfg.task.max_steps = int(args.max_steps)
    cfg.runner.log_dir = args.log_dir
    cfg.agent.reasoning_effort = args.reasoning_effort
    cfg.validate()
    runner = FurnitureBenchmarkRunner(cfg)
    summary = runner.run()
    print(json.dumps(summary, ensure_ascii=False))


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "run":
        cmd_run(args)
        return
    if args.command == "benchmark":
        cmd_benchmark(args)
        return
    if args.command == "validate-config":
        cmd_validate(args)
        return
    if args.command == "quick-run":
        cmd_quick_run(args)
        return
    if args.command == "compare":
        run_compare_command(args)
        return
    raise SystemExit(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
