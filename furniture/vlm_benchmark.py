import argparse
import json
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

from furniture.graph_once_agent import GraphOnceVlmAgent
from furniture.script_agent import DisassemblyVlmAgent
from furniture.script_agent import _build_conn_graph_from_xml, _furniture_xml_path, _load_part_name_to_id


def _get_all_furniture_names(assets_path: str) -> List[str]:
    if not os.path.isdir(assets_path):
        return []
    out = []
    for fn in os.listdir(assets_path):
        if fn.endswith(".xml"):
            out.append(fn[:-4])
    out.sort()
    return out


def _safe_int(x):
    try:
        return int(x)
    except Exception:
        return None


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _has_rendered_images(base_dir: str, furniture_name: str) -> bool:
    root = os.path.join(base_dir, furniture_name)
    need = [
        os.path.join(root, "parts_front.png"),
        os.path.join(root, "parts_side.png"),
        os.path.join(root, "assembled_front.png"),
        os.path.join(root, "assembled_side.png"),
    ]
    return all(os.path.exists(p) for p in need)


def _edge(a: int, b: int) -> Tuple[int, int]:
    ia = int(a)
    ib = int(b)
    return (ia, ib) if ia <= ib else (ib, ia)


def _sorted_edges(edges: Set[Tuple[int, int]]) -> List[List[int]]:
    out = []
    for a, b in sorted(edges):
        out.append([int(a), int(b)])
    return out


def _build_predicted_edge_set(steps: List[Dict[str, Any]]) -> Set[Tuple[int, int]]:
    out: Set[Tuple[int, int]] = set()
    for s in steps:
        rid = _safe_int(s.get("remove_part_id"))
        if rid is None:
            continue
        conn = s.get("given_connected_part_ids", [])
        if not isinstance(conn, list):
            continue
        for x in conn:
            cid = _safe_int(x)
            if cid is None:
                continue
            if int(cid) == int(rid):
                continue
            out.add(_edge(int(rid), int(cid)))
    return out


def _build_predicted_edge_set_from_graph_json(result: Dict[str, Any]) -> Set[Tuple[int, int]]:
    out: Set[Tuple[int, int]] = set()
    if not isinstance(result, dict):
        return out
    raw = result.get("graph_edges", [])
    if not isinstance(raw, list):
        return out
    for e in raw:
        if not isinstance(e, (list, tuple)) or len(e) != 2:
            continue
        a = _safe_int(e[0])
        b = _safe_int(e[1])
        if a is None or b is None:
            continue
        if int(a) == int(b):
            continue
        out.add(_edge(int(a), int(b)))
    return out


def _load_ground_truth_edges(furniture_name: str, base_dir: str) -> Dict[str, Any]:
    render_dir = os.path.join(base_dir, furniture_name)
    part_name_to_id, mapping_path = _load_part_name_to_id(render_dir)
    xml_path = _furniture_xml_path(furniture_name)
    if not part_name_to_id:
        return {
            "ok": False,
            "reason": "missing_part_id_mapping",
            "xml_path": xml_path,
            "part_id_mapping_path": mapping_path,
        }
    if not os.path.exists(xml_path):
        return {
            "ok": False,
            "reason": "missing_xml",
            "xml_path": xml_path,
            "part_id_mapping_path": mapping_path,
        }
    _graph, edges = _build_conn_graph_from_xml(xml_path, part_name_to_id)
    edges = {(_edge(a, b)) for (a, b) in (edges or set())}
    return {
        "ok": True,
        "xml_path": xml_path,
        "part_id_mapping_path": mapping_path,
        "edges": edges,
    }


def _score_graph_edges(pred_edges: Set[Tuple[int, int]], gt_edges: Set[Tuple[int, int]]) -> Dict[str, Any]:
    same = set(pred_edges) & set(gt_edges)
    extra = set(pred_edges) - set(gt_edges)
    missing = set(gt_edges) - set(pred_edges)
    return {
        "ok": bool((not extra) and (not missing)),
        "score_triplet": [int(len(same)), int(len(extra)), int(len(missing))],
        "expected_edges": _sorted_edges(gt_edges),
        "given_edges": _sorted_edges(pred_edges),
        "missing_edges": _sorted_edges(missing),
        "extra_edges": _sorted_edges(extra),
        "num_same_edges": int(len(same)),
        "num_extra_edges": int(len(extra)),
        "num_missing_edges": int(len(missing)),
        "num_pred_edges": int(len(pred_edges)),
        "num_gt_edges": int(len(gt_edges)),
    }


@dataclass
class StepScore:
    ok: Optional[bool]
    remove_part_id: Optional[int]
    expected: List[int]
    given: List[int]
    missing: List[int]
    extra: List[int]

    @classmethod
    def from_result(cls, result: Dict[str, Any]) -> "StepScore":
        gc = result.get("graph_check")
        remove_id = _safe_int(result.get("remove_part_id"))
        if not isinstance(gc, dict):
            return cls(
                ok=None,
                remove_part_id=remove_id,
                expected=[],
                given=[],
                missing=[],
                extra=[],
            )
        ok = gc.get("ok", None)
        if isinstance(ok, bool):
            ok_v = ok
        else:
            ok_v = None
        expected = gc.get("expected_connected_part_ids", [])
        given = gc.get("given_connected_part_ids", [])
        missing = gc.get("missing_connected_part_ids", [])
        extra = gc.get("extra_connected_part_ids", [])
        expected = [int(x) for x in expected] if isinstance(expected, list) else []
        given = [int(x) for x in given] if isinstance(given, list) else []
        missing = [int(x) for x in missing] if isinstance(missing, list) else []
        extra = [int(x) for x in extra] if isinstance(extra, list) else []
        return cls(
            ok=ok_v,
            remove_part_id=remove_id,
            expected=sorted(set(expected)),
            given=sorted(set(given)),
            missing=sorted(set(missing)),
            extra=sorted(set(extra)),
        )


def _summarize_step_scores(step_scores: List[StepScore]) -> Dict[str, Any]:
    attempts = [s for s in step_scores if s.remove_part_id is not None]
    abstains = [s for s in step_scores if s.remove_part_id is None]
    judged = [s for s in attempts if s.ok is not None]

    ok_n = sum(1 for s in judged if s.ok)
    total_n = len(judged)
    acc = (ok_n / total_n) if total_n > 0 else None
    return {
        "num_steps": int(len(step_scores)),
        "num_attempts": int(len(attempts)),
        "num_abstains": int(len(abstains)),
        "num_judged": int(total_n),
        "num_correct": int(ok_n),
        "accuracy": acc,
    }


def _collect_multi_round_steps(summary_path: str) -> List[Tuple[int, Dict[str, Any], str]]:
    summary = _load_json(summary_path)
    steps_dir = summary.get("steps_dir")
    if not isinstance(steps_dir, str) or not os.path.isdir(steps_dir):
        return []
    step_entries = []
    for name in os.listdir(steps_dir):
        if not name.startswith("step_"):
            continue
        step_dir = os.path.join(steps_dir, name)
        if not os.path.isdir(step_dir):
            continue
        step_idx = _safe_int(name.split("_", 1)[-1])
        if step_idx is None:
            continue
        result_path = os.path.join(step_dir, "result.json")
        if not os.path.exists(result_path):
            continue
        step_entries.append((int(step_idx), _load_json(result_path), result_path))
    step_entries.sort(key=lambda x: x[0])
    return step_entries


def _run_one(
    agent: DisassemblyVlmAgent,
    furniture_name: str,
    base_dir: str,
    generate: bool,
    out_root: str,
    run_tag: str,
    mode: str,
    multi_round: bool,
    max_steps: int,
) -> Dict[str, Any]:
    os.makedirs(out_root, exist_ok=True)
    out_dir = os.path.join(out_root, furniture_name, str(agent.reasoning_effort))
    os.makedirs(out_dir, exist_ok=True)

    do_generate = bool(generate) and (not _has_rendered_images(base_dir, furniture_name))
    if str(mode) == "graph_once":
        graph_agent = GraphOnceVlmAgent(
            model=agent.model,
            base_url=agent.base_url,
            api_key_env=agent.api_key_env,
            reasoning_effort=agent.reasoning_effort,
        )
        result, out_path, parts_2view, assembled_2view = graph_agent.run(
            furniture_name=furniture_name,
            base_dir=base_dir,
            generate=do_generate,
            out_dir=out_dir,
            run_tag=str(run_tag),
            append_run_tag=False,
        )
    else:
        result, out_path, parts_2view, assembled_2view = agent.run(
            furniture_name=furniture_name,
            base_dir=base_dir,
            generate=do_generate,
            out_dir=out_dir,
            run_tag=str(run_tag),
            append_run_tag=False,
            multi_round=multi_round,
            max_steps=max_steps,
        )

    steps = []
    if str(mode) == "graph_once":
        gc = result.get("graph_check") if isinstance(result, dict) else None
        exact_ok = bool(gc.get("ok")) if isinstance(gc, dict) else False
        pred_edges = _build_predicted_edge_set_from_graph_json(result if isinstance(result, dict) else {})
        gt = _load_ground_truth_edges(furniture_name, base_dir=base_dir)
        if gt.get("ok") and isinstance(gt.get("edges"), set):
            graph_score = _score_graph_edges(pred_edges, gt["edges"])
            graph_score.update(
                {
                    "xml_path": gt.get("xml_path"),
                    "part_id_mapping_path": gt.get("part_id_mapping_path"),
                }
            )
        else:
            graph_score = {
                "score_triplet": None,
                "reason": gt.get("reason"),
                "xml_path": gt.get("xml_path"),
                "part_id_mapping_path": gt.get("part_id_mapping_path"),
            }
        merged_metrics = {
            "num_steps": 1,
            "num_attempts": 1,
            "num_abstains": 0,
            "num_judged": 1,
            "num_correct": int(1 if exact_ok else 0),
            "accuracy": float(1.0 if exact_ok else 0.0),
            "graph_score": graph_score,
        }
        if isinstance(graph_score, dict) and isinstance(graph_score.get("score_triplet"), list):
            merged_metrics["graph_score_triplet"] = list(graph_score["score_triplet"])
            merged_metrics["graph_num_same_edges"] = graph_score.get("num_same_edges")
            merged_metrics["graph_num_extra_edges"] = graph_score.get("num_extra_edges")
            merged_metrics["graph_num_missing_edges"] = graph_score.get("num_missing_edges")
        return {
            "furniture_name": furniture_name,
            "mode": str(mode),
            "multi_round": bool(multi_round),
            "max_steps": int(max_steps),
            "generated": bool(do_generate),
            "agent_output_path": out_path,
            "parts_2view": parts_2view,
            "assembled_2view": assembled_2view,
            "steps": steps,
            "metrics": merged_metrics,
        }

    if multi_round:
        for step_idx, step_result, step_path in _collect_multi_round_steps(out_path):
            score = StepScore.from_result(step_result)
            steps.append(
                {
                    "step": int(step_idx),
                    "result_path": step_path,
                    "remove_part_id": score.remove_part_id,
                    "ok": score.ok,
                    "expected_connected_part_ids": score.expected,
                    "given_connected_part_ids": score.given,
                    "missing_connected_part_ids": score.missing,
                    "extra_connected_part_ids": score.extra,
                }
            )
    else:
        score = StepScore.from_result(result if isinstance(result, dict) else {})
        steps.append(
            {
                "step": 1,
                "result_path": out_path,
                "remove_part_id": score.remove_part_id,
                "ok": score.ok,
                "expected_connected_part_ids": score.expected,
                "given_connected_part_ids": score.given,
                "missing_connected_part_ids": score.missing,
                "extra_connected_part_ids": score.extra,
            }
        )

    step_scores = [
        StepScore(
            ok=s.get("ok"),
            remove_part_id=_safe_int(s.get("remove_part_id")),
            expected=list(s.get("expected_connected_part_ids") or []),
            given=list(s.get("given_connected_part_ids") or []),
            missing=list(s.get("missing_connected_part_ids") or []),
            extra=list(s.get("extra_connected_part_ids") or []),
        )
        for s in steps
    ]

    pred_edges = _build_predicted_edge_set(steps)
    gt = _load_ground_truth_edges(furniture_name, base_dir=base_dir)
    graph_score = None
    if gt.get("ok") and isinstance(gt.get("edges"), set):
        graph_score = _score_graph_edges(pred_edges, gt["edges"])
        graph_score.update(
            {
                "xml_path": gt.get("xml_path"),
                "part_id_mapping_path": gt.get("part_id_mapping_path"),
            }
        )
    else:
        graph_score = {
            "score_triplet": None,
            "reason": gt.get("reason"),
            "xml_path": gt.get("xml_path"),
            "part_id_mapping_path": gt.get("part_id_mapping_path"),
        }

    per_step_metrics = _summarize_step_scores(step_scores)
    merged_metrics = dict(per_step_metrics)
    merged_metrics["graph_score"] = graph_score
    if isinstance(graph_score, dict) and isinstance(graph_score.get("score_triplet"), list):
        merged_metrics["graph_score_triplet"] = list(graph_score["score_triplet"])
        merged_metrics["graph_num_same_edges"] = graph_score.get("num_same_edges")
        merged_metrics["graph_num_extra_edges"] = graph_score.get("num_extra_edges")
        merged_metrics["graph_num_missing_edges"] = graph_score.get("num_missing_edges")

    return {
        "furniture_name": furniture_name,
        "mode": str(mode),
        "multi_round": bool(multi_round),
        "max_steps": int(max_steps),
        "generated": bool(do_generate),
        "agent_output_path": out_path,
        "parts_2view": parts_2view,
        "assembled_2view": assembled_2view,
        "steps": steps,
        "metrics": merged_metrics,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=str, help="家具名称")
    parser.add_argument("--targets", type=str, help="多个家具名称，用逗号分隔")
    parser.add_argument("--all", action="store_true", help="跑 assets 目录下所有家具")
    parser.add_argument(
        "--assets_path",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "env", "models", "assets", "objects"),
    )
    parser.add_argument("--base_dir", type=str, default="render_image", help="gen.py 输出根目录")
    parser.add_argument("--no_generate", action="store_true", help="缺图时不自动渲染生成")
    parser.add_argument("--out_dir", type=str, default="vlm_benchmark_runs", help="输出根目录")
    parser.add_argument("--model", type=str, default="doubao-seed-2-0-pro-260215")
    parser.add_argument("--base_url", type=str, default="https://ark.cn-beijing.volces.com/api/v3")
    parser.add_argument("--api_key_env", type=str, default="ARK_API_KEY")
    parser.add_argument("--reasoning_effort", type=str, default="high", choices=["low", "medium", "high"])
    parser.add_argument("--mode", type=str, default="disassembly", choices=["disassembly", "graph_once"])
    parser.add_argument("--multi", action="store_true", help="多轮拆解（逐步渲染）")
    parser.add_argument("--max_steps", type=int, default=20, help="最多轮数（multi 模式）")
    args = parser.parse_args()

    if args.all:
        furniture_list = _get_all_furniture_names(args.assets_path)
    elif args.targets:
        furniture_list = [s.strip() for s in args.targets.split(",") if s.strip()]
    elif args.target:
        furniture_list = [args.target]
    else:
        raise SystemExit("请提供 --target / --targets / --all 其中之一")

    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = os.path.join(args.out_dir, run_tag)
    os.makedirs(out_root, exist_ok=True)

    agent = DisassemblyVlmAgent(
        model=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        reasoning_effort=args.reasoning_effort,
    )

    results = []
    for name in furniture_list:
        try:
            r = _run_one(
                agent=agent,
                furniture_name=name,
                base_dir=args.base_dir,
                generate=(not args.no_generate),
                out_root=out_root,
                run_tag=run_tag + "_" + str(args.reasoning_effort),
                mode=str(args.mode),
                multi_round=bool(args.multi),
                max_steps=int(args.max_steps),
            )
            results.append(r)
        except Exception as e:
            results.append(
                {
                    "furniture_name": str(name),
                    "error": str(e),
                }
            )

    out_jsonl = os.path.join(out_root, "results.jsonl")
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    metrics_ok = []
    for r in results:
        m = r.get("metrics")
        if isinstance(m, dict) and m.get("accuracy") is not None:
            metrics_ok.append(float(m["accuracy"]))
    overall = {
        "run_dir": out_root,
        "num_tasks": int(len(results)),
        "num_successful_tasks": int(sum(1 for r in results if isinstance(r, dict) and "error" not in r)),
        "mean_accuracy_over_tasks": (sum(metrics_ok) / len(metrics_ok)) if metrics_ok else None,
    }

    with open(os.path.join(out_root, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(overall, f, ensure_ascii=False, indent=2)

    print(json.dumps(overall, ensure_ascii=False))


if __name__ == "__main__":
    main()
