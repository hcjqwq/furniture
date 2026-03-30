import json
import os
from dataclasses import dataclass
from datetime import datetime

from furniture.script_agent import INIT_PROMPT
from furniture.script_agent import _build_conn_graph_from_xml
from furniture.script_agent import _encode_image
from furniture.script_agent import _extract_json
from furniture.script_agent import _extract_text_from_response
from furniture.script_agent import _furniture_xml_path
from furniture.script_agent import _load_part_name_to_id
from furniture.script_agent import _merge_two_views


TEXT_GRAPH = """
Infer the full undirected part-connection graph of the assembled furniture.

Task:
- Determine all directly connected part pairs from the assembled views.
- Use parts views only for part-ID mapping.

Return strictly in JSON format:

{
  "graph_edges": [[<int>, <int>], [<int>, <int>], ...]
}

Constraints:
- Each edge [a, b] means part a is directly connected to part b in the assembled view.
- Use only IDs visible in parts views.
- No self-loops (a != b).
- Treat edges as undirected: [a,b] and [b,a] are the same edge.
- Normalize each edge so a < b.
- Deduplicate edges and sort them lexicographically by (a, b).
- If an edge is uncertain, do not include it.
- If no edge is confident, return {"graph_edges": []}.

Only output JSON. Do not include explanations.
""".strip()


def _normalize_edge_list(raw_edges):
    if not isinstance(raw_edges, list):
        return []
    out = set()
    for e in raw_edges:
        if not isinstance(e, (list, tuple)) or len(e) != 2:
            continue
        try:
            a = int(e[0])
            b = int(e[1])
        except:
            continue
        if a == b:
            continue
        out.add((min(a, b), max(a, b)))
    return sorted(out)


def _validate_vlm_graph_edges(vlm_json, graph):
    if not isinstance(vlm_json, dict):
        vlm_json = {}
    given = _normalize_edge_list(vlm_json.get("graph_edges", []))
    expected_set = set()
    for a, nbrs in (graph or {}).items():
        for b in nbrs:
            ia = int(a)
            ib = int(b)
            if ia == ib:
                continue
            expected_set.add((min(ia, ib), max(ia, ib)))
    expected = sorted(expected_set)
    given_set = set(given)
    missing = sorted(expected_set - given_set)
    extra = sorted(given_set - expected_set)
    same = sorted(expected_set & given_set)
    ok = (not missing) and (not extra)
    return {
        "ok": bool(ok),
        "score_triplet": [int(len(same)), int(len(extra)), int(len(missing))],
        "expected_edges": [[int(a), int(b)] for a, b in expected],
        "given_edges": [[int(a), int(b)] for a, b in given],
        "missing_edges": [[int(a), int(b)] for a, b in missing],
        "extra_edges": [[int(a), int(b)] for a, b in extra],
        "num_same_edges": int(len(same)),
        "num_extra_edges": int(len(extra)),
        "num_missing_edges": int(len(missing)),
        "num_gt_edges": int(len(expected)),
        "num_pred_edges": int(len(given)),
    }


@dataclass
class GraphOnceVlmAgent:
    model: str = "doubao-seed-2-0-pro-260215"
    base_url: str = "https://ark.cn-beijing.volces.com/api/v3"
    api_key_env: str = "ARK_API_KEY"
    reasoning_effort: str = "high"

    def run(
        self,
        furniture_name,
        base_dir="render_image",
        generate=True,
        out_dir=None,
        run_tag=None,
        append_run_tag=True,
    ):
        if generate:
            from furniture.gen import render_unity_states_optimized

            render_unity_states_optimized(furniture_name, manual=False)

        render_dir = os.path.join(base_dir, furniture_name)
        parts_front = os.path.join(render_dir, "parts_front.png")
        parts_side = os.path.join(render_dir, "parts_side.png")
        assembled_front = os.path.join(render_dir, "assembled_front.png")
        assembled_side = os.path.join(render_dir, "assembled_side.png")

        base_out_dir = os.path.join(render_dir, "vlm") if out_dir is None else out_dir
        os.makedirs(base_out_dir, exist_ok=True)
        now_tag = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{self.reasoning_effort}"
        run_tag = str(now_tag) if run_tag is None else str(run_tag)
        if append_run_tag:
            out_dir = os.path.join(base_out_dir, run_tag)
        else:
            out_dir = base_out_dir
        os.makedirs(out_dir, exist_ok=True)

        with open(os.path.join(out_dir, "run.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "furniture_name": furniture_name,
                    "reasoning_effort": self.reasoning_effort,
                    "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
                    "run_tag": str(run_tag),
                    "mode": "graph_once",
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        parts_merged = os.path.join(out_dir, "parts_2view.png")
        assembled_merged = os.path.join(out_dir, "assembled_2view.png")
        _merge_two_views(parts_front, parts_side, parts_merged)
        _merge_two_views(assembled_front, assembled_side, assembled_merged)

        api_key = os.getenv(self.api_key_env)
        if not api_key:
            raise SystemExit(f"Missing API key: env {self.api_key_env} is empty")
        try:
            from volcenginesdkarkruntime import Ark
        except ModuleNotFoundError:
            raise SystemExit("Missing dependency: volcenginesdkarkruntime")
        client = Ark(base_url=self.base_url, api_key=api_key)

        part_name_to_id, mapping_path = _load_part_name_to_id(render_dir)
        xml_path = _furniture_xml_path(furniture_name)
        graph = {}
        edges = set()
        if part_name_to_id and os.path.exists(xml_path):
            graph, edges = _build_conn_graph_from_xml(xml_path, part_name_to_id)

        prompt = INIT_PROMPT + "\n\n" + TEXT_GRAPH
        with open(os.path.join(out_dir, "prompt.txt"), "w", encoding="utf-8") as f:
            f.write(prompt)
        response = client.responses.create(
            model=self.model,
            thinking={"type": "enabled"},
            reasoning={"effort": self.reasoning_effort},
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_image",
                            "image_url": f"data:image/png;base64,{_encode_image(parts_merged)}",
                        },
                        {
                            "type": "input_image",
                            "image_url": f"data:image/png;base64,{_encode_image(assembled_merged)}",
                        },
                        {"type": "input_text", "text": prompt},
                    ],
                }
            ],
        )
        with open(os.path.join(out_dir, "raw_output.txt"), "w", encoding="utf-8") as f:
            f.write(str(response))
        text = _extract_text_from_response(response)
        with open(os.path.join(out_dir, "response_text.txt"), "w", encoding="utf-8") as f:
            f.write(str(text))
        result = _extract_json(text)
        norm_edges = _normalize_edge_list(result.get("graph_edges", []))
        result["graph_edges"] = [[int(a), int(b)] for a, b in norm_edges]

        if graph:
            check = _validate_vlm_graph_edges(result, graph)
            check.update(
                {
                    "xml_path": xml_path,
                    "part_id_mapping_path": mapping_path,
                    "graph_num_nodes": int(len(graph)),
                    "graph_num_edges": int(len(edges)),
                }
            )
            result["graph_check"] = check
        out_json = os.path.join(out_dir, "graph_once.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(json.dumps(result, ensure_ascii=False))
        return result, out_json, parts_merged, assembled_merged
