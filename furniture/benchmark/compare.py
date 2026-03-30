import json
import os
import shutil
from datetime import datetime

from furniture.benchmark.core.config import load_config
from furniture.benchmark.runner import FurnitureBenchmarkRunner


def _parse_targets(args):
    targets = []
    if args.targets:
        targets.extend([x.strip() for x in args.targets.split(",") if x.strip()])
    if args.targets_file:
        with open(args.targets_file, "r", encoding="utf-8") as f:
            for line in f:
                t = line.strip()
                if t:
                    targets.append(t)
    uniq = []
    seen = set()
    for t in targets:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    if not uniq:
        raise SystemExit("请通过 --targets 或 --targets-file 提供至少一个 furniture_name")
    return uniq


def _run_with_config(config_path, target, log_dir, run_tag, base_dir_override="", disable_auto_generate=True):
    cfg = load_config(config_path)
    cfg.task.target = str(target)
    cfg.task.targets = []
    cfg.task.all_targets = False
    if base_dir_override:
        cfg.task.base_dir = os.path.abspath(base_dir_override)
    if disable_auto_generate:
        cfg.task.auto_generate = False
    cfg.runner.log_dir = os.path.abspath(log_dir)
    cfg.runner.experiment_name = str(target)
    cfg.runner.run_tag = str(run_tag)
    cfg.validate()
    runner = FurnitureBenchmarkRunner(cfg)
    return runner.run()


def _copy_tree(src_dir, dst_dir):
    if not os.path.isdir(src_dir):
        raise SystemExit(f"题目生成目录不存在: {src_dir}")
    os.makedirs(dst_dir, exist_ok=True)
    for root, dirs, files in os.walk(src_dir):
        dirs[:] = [d for d in dirs if d != "vlm"]
        rel = os.path.relpath(root, src_dir)
        out_root = dst_dir if rel == "." else os.path.join(dst_dir, rel)
        os.makedirs(out_root, exist_ok=True)
        for d in dirs:
            os.makedirs(os.path.join(out_root, d), exist_ok=True)
        for fn in files:
            sp = os.path.join(root, fn)
            dp = os.path.join(out_root, fn)
            shutil.copy2(sp, dp)


def _prepare_problem_data(target, problem_dir, source_base_dir):
    src_problem_dir = os.path.join(os.path.abspath(source_base_dir), str(target))
    if not os.path.isdir(src_problem_dir):
        raise SystemExit(f"题目源目录不存在: {src_problem_dir}")
    dst_problem_dir = os.path.join(problem_dir, str(target))
    if os.path.exists(dst_problem_dir):
        shutil.rmtree(dst_problem_dir)
    _copy_tree(src_problem_dir, dst_problem_dir)
    return dst_problem_dir


def _compact_summary(summary):
    keys = [
        "total_judged_steps",
        "total_correct_steps",
        "total_graph_same_edges",
        "total_graph_extra_edges",
        "total_graph_missing_edges",
    ]
    out = {}
    for k in keys:
        out[k] = summary.get(k)
    return out


def add_compare_parser(subparsers):
    p = subparsers.add_parser("compare")
    p.add_argument("--targets", type=str, default="")
    p.add_argument("--targets-file", type=str, default="")
    p.add_argument("--one-shot-config", type=str, default="eval_configs/vlm_one_shot.yaml")
    p.add_argument("--multi-step-config", type=str, default="eval_configs/vlm_multi_step.yaml")
    p.add_argument("--shared-base-dir", type=str, default="render_image")
    p.add_argument("--out-dir", type=str, default="run_compare")
    p.add_argument("--batch-name", type=str, default="")
    p.add_argument("--skip-generate", action="store_true")
    return p


def run_compare_command(args):
    targets = _parse_targets(args)
    batch = args.batch_name if args.batch_name else datetime.now().strftime("%Y%m%d_%H%M%S")

    out_root = os.path.abspath(os.path.join(args.out_dir, batch))
    os.makedirs(out_root, exist_ok=True)
    shared_base_dir = os.path.abspath(args.shared_base_dir)

    report = {
        "batch": batch,
        "out_root": out_root,
        "shared_base_dir": shared_base_dir,
        "targets": targets,
        "runs": [],
    }

    for target in targets:
        target_root = os.path.join(out_root, str(target))
        per_problem_root = os.path.join(target_root, "problem")
        per_one_shot_root = os.path.join(target_root, "one_shot")
        per_multi_step_root = os.path.join(target_root, "multi_step")
        os.makedirs(target_root, exist_ok=True)
        os.makedirs(per_problem_root, exist_ok=True)
        os.makedirs(per_one_shot_root, exist_ok=True)
        os.makedirs(per_multi_step_root, exist_ok=True)

        item = {
            "target": target,
            "problem_dir": per_problem_root,
            "one_shot_dir": per_one_shot_root,
            "multi_step_dir": per_multi_step_root,
        }
        if not args.skip_generate:
            from furniture.gen import render_unity_states_optimized

            render_unity_states_optimized(target, manual=False)
            item["generated"] = True
        else:
            item["generated"] = False

        prepared_problem_dir = _prepare_problem_data(
            target=target,
            problem_dir=per_problem_root,
            source_base_dir=shared_base_dir,
        )
        item["problem_data_dir"] = prepared_problem_dir

        one_tag = f"{batch}_{target}_one_shot"
        multi_tag = f"{batch}_{target}_multi_step"

        one_summary = _run_with_config(
            config_path=args.one_shot_config,
            target=target,
            log_dir=per_one_shot_root,
            run_tag=one_tag,
            base_dir_override=per_problem_root,
            disable_auto_generate=True,
        )
        multi_summary = _run_with_config(
            config_path=args.multi_step_config,
            target=target,
            log_dir=per_multi_step_root,
            run_tag=multi_tag,
            base_dir_override=per_problem_root,
            disable_auto_generate=True,
        )

        one_compact = _compact_summary(one_summary)
        multi_compact = _compact_summary(multi_summary)
        item["one_shot"] = one_compact
        item["multi_step"] = multi_compact

        per_target_summary = {
            "target": target,
            "one_shot": one_compact,
            "multi_step": multi_compact,
        }
        with open(os.path.join(target_root, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(per_target_summary, f, ensure_ascii=False, indent=2)

        report["runs"].append(item)

    report_path = os.path.join(out_root, "batch_summary.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps({"batch": batch, "out_root": out_root, "report": report_path}, ensure_ascii=False))

