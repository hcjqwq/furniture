import os
import json
import base64
import re
import time
from datetime import datetime
from dataclasses import dataclass
import numpy as np

from PIL import Image
import xml.etree.ElementTree as ET


INIT_PROMPT = """
You are analyzing an IKEA furniture assembly rendered by a simulator.

You are given FOUR images of the SAME furniture:
1) TWO "parts" views: all parts are separated and EACH part has a visible integer ID label printed on the image. (One view is from the front, and the other is from the side.)
2) TWO "assembled" views: the furniture is fully assembled. (One view is from the front, and the other is from the side.)

Connection points:
- Red dots on a part indicate its connection points where it can be joined to other parts.
- A part is considered "connected to" another part if, in the assembled view, one or more red dots on the part are in direct contact/joint with the other part.

Part ID: 
- the integer label shown on the parts view image. Use exactly that integer as the identifier.

Rules:
- Use the parts view ONLY to read part IDs and to map shapes to IDs.
- Use the assembled view ONLY to infer direct part-to-part connections.
- Do NOT invent unseen parts or IDs.
- If uncertain about a relation, omit it rather than guessing.

Output rules:
- Only output JSON. No explanations, no extra text.
""".strip()


TEXT_DOM = """
Identify ONE removable part to detach from the assembled furniture as the first disassembly step.
Then list all parts that are directly connected to it at the time of removal.

Return strictly in JSON format:

{
  "remove_part_id": <integer or null>,
  "connected_part_ids": [<integer>, <integer>, ...]
}

Constraints:
- "remove_part_id" must be an integer ID that appears on the parts view, or null if not confident. Select the part that you are MOST CONFIDENT is removable right now.
- "connected_part_ids" must include ALL the parts that are directly connected to the removable part in the assembled view. You MUST judge connections strictly by the red dots. List as many correct connections as possible to clarify the structure.
- If the selected part ID cannot be confidently mapped from parts views, set "remove_part_id" to null.
- Sort "connected_part_ids" ascending.
- If "remove_part_id" is null, return empty arrays for the other fields.

Only output JSON. Do not include explanations.
""".strip()


def _merge_two_views(front_path, side_path, out_path, gap=10):
    img1 = Image.open(front_path).convert("RGB")
    img2 = Image.open(side_path).convert("RGB")
    w1, h1 = img1.size
    w2, h2 = img2.size
    new_width = w1 + gap + w2
    new_height = max(h1, h2)
    new_img = Image.new("RGB", (new_width, new_height), (0, 0, 0))
    new_img.paste(img1, (0, 0))
    new_img.paste(img2, (w1 + gap, 0))
    new_img.save(out_path)
    return out_path


def _encode_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _render_payload_to_text(payload):
    out = []
    for msg in payload:
        role = msg.get("role", "").upper()
        out.append(f"[{role}]")
        content = msg.get("content", "")
        if isinstance(content, str):
            out.append(content)
        elif isinstance(content, list):
            for item in content:
                item_type = item.get("type", "")
                if item_type == "input_text":
                    out.append(item.get("text", ""))
                elif item_type == "input_image":
                    url = item.get("image_url", "")
                    if url.startswith("data:image"):
                        out.append(f"[IMAGE_BASE64 len={len(url)}]")
                    else:
                        out.append(f"[IMAGE_URL {url}]")
        out.append(f"[/{role}]\n")
    return "\n".join(out)


def _extract_json(text):
    if text is None:
        raise ValueError("Empty model output")

    cleaned = str(text).strip()
    cleaned = re.sub(r"```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()

    decoder = json.JSONDecoder()
    idx = 0
    while idx < len(cleaned):
        m = re.search(r"\{", cleaned[idx:])
        if not m:
            break
        start = idx + m.start()
        try:
            obj, _end = decoder.raw_decode(cleaned[start:])
            return obj
        except json.JSONDecodeError:
            idx = start + 1

    raise ValueError("No valid JSON object found in model output")


def _extract_text_from_response(response):
    if hasattr(response, "output_text") and isinstance(getattr(response, "output_text"), str):
        return response.output_text
    if hasattr(response, "output") and isinstance(getattr(response, "output"), list):
        out = []
        for item in response.output:
            if isinstance(item, dict) and item.get("type") == "output_text" and isinstance(item.get("text"), str):
                out.append(item["text"])
        if out:
            return "\n".join(out)
    s = str(response)
    m = re.search(r"ResponseOutputText\(type='output_text', text='([\s\S]*?)'\)", s)
    if m:
        return m.group(1).encode().decode("unicode_escape")
    return s


def _canonical_site_key(site_name):
    if not isinstance(site_name, str):
        return None
    if "conn_site" not in site_name:
        return None
    parts = site_name.split(",", 1)
    head = parts[0]
    tail = parts[1] if len(parts) > 1 else ""
    pairs = [p for p in head.split("-") if p]
    if len(pairs) < 2:
        return None
    a = tuple(pairs)
    b = tuple(reversed(pairs))
    return (min(a, b), tail)


def _furniture_xml_path(furniture_name):
    base = os.path.join(os.path.dirname(__file__), "env", "models", "assets", "objects")
    return os.path.join(base, f"{furniture_name}.xml")


def _load_part_name_to_id(render_dir):
    data_dir = os.path.join(render_dir, "data")
    cand = [
        os.path.join(data_dir, "segmask_parts_front.json"),
        os.path.join(data_dir, "segmask_parts_side.json"),
    ]
    for p in cand:
        if not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8") as f:
            meta = json.load(f)
        m = meta.get("part_name_to_id")
        if isinstance(m, dict) and m:
            return {str(k): int(v) for k, v in m.items()}, p
    return None, None


def _load_part_name_to_rgb(render_dir):
    data_dir = os.path.join(render_dir, "data")
    color_path = os.path.join(data_dir, "color.json")
    if os.path.exists(color_path):
        with open(color_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        m = meta.get("part_name_to_rgb")
        if isinstance(m, dict) and m:
            out = {}
            for k, v in m.items():
                if not isinstance(v, (list, tuple)) or len(v) < 3:
                    continue
                try:
                    r = int(v[0])
                    g = int(v[1])
                    b = int(v[2])
                except:
                    continue
                out[str(k)] = (
                    max(0, min(255, r)),
                    max(0, min(255, g)),
                    max(0, min(255, b)),
                )
            if out:
                return out, color_path
    cand = [
        os.path.join(data_dir, "segmask_parts_front.json"),
        os.path.join(data_dir, "segmask_parts_side.json"),
    ]
    for p in cand:
        if not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8") as f:
            meta = json.load(f)
        m = meta.get("part_name_to_rgb")
        if not isinstance(m, dict) or not m:
            continue
        out = {}
        for k, v in m.items():
            if not isinstance(v, (list, tuple)) or len(v) < 3:
                continue
            try:
                r = int(v[0])
                g = int(v[1])
                b = int(v[2])
            except:
                continue
            out[str(k)] = (
                max(0, min(255, r)),
                max(0, min(255, g)),
                max(0, min(255, b)),
            )
        if out:
            return out, p
    return None, None


def _build_conn_graph_from_xml(xml_path, part_name_to_id):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        return {}, set()

    key_to_parts = {}
    for body in worldbody.findall("body"):
        part_name = body.attrib.get("name")
        if not part_name or "_part" not in part_name:
            continue
        for site in body.findall("site"):
            sname = site.attrib.get("name", "")
            key = _canonical_site_key(sname)
            if key is None:
                continue
            key_to_parts.setdefault(key, set()).add(part_name)

    edges = set()
    for _key, parts in key_to_parts.items():
        parts = sorted(parts)
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                a = parts[i]
                b = parts[j]
                if a in part_name_to_id and b in part_name_to_id:
                    ia = int(part_name_to_id[a])
                    ib = int(part_name_to_id[b])
                    if ia != 0 and ib != 0 and ia != ib:
                        edges.add((min(ia, ib), max(ia, ib)))

    graph = {}
    for a, b in edges:
        graph.setdefault(a, set()).add(b)
        graph.setdefault(b, set()).add(a)
    return graph, edges


def _validate_vlm_connections(vlm_json, graph):
    remove_id = vlm_json.get("remove_part_id", None)
    conn_ids = vlm_json.get("connected_part_ids", [])
    try:
        remove_id = None if remove_id is None else int(remove_id)
    except:
        remove_id = None
    if remove_id is None:
        return {"ok": True, "reason": "remove_part_id is null"}
    try:
        conn_ids = sorted({int(x) for x in (conn_ids or [])})
    except:
        conn_ids = []

    expected = sorted({int(x) for x in graph.get(remove_id, set())})
    missing = sorted(set(expected) - set(conn_ids))
    extra = sorted(set(conn_ids) - set(expected))
    ok = (not missing) and (not extra)
    return {
        "ok": bool(ok),
        "remove_part_id": remove_id,
        "expected_connected_part_ids": expected,
        "given_connected_part_ids": conn_ids,
        "missing_connected_part_ids": missing,
        "extra_connected_part_ids": extra,
    }


def _normalize_step_edges(remove_id, connected_part_ids):
    rid = int(remove_id)
    conn_set = set()
    for x in (connected_part_ids or []):
        try:
            cid = int(x)
        except:
            continue
        if cid == rid:
            continue
        conn_set.add(cid)
    conn = sorted(conn_set)
    edges = []
    for cid in conn:
        a = min(rid, int(cid))
        b = max(rid, int(cid))
        if a != b:
            edges.append([int(a), int(b)])
    return conn, edges


def _normalize_edge_pairs(edges):
    out = set()
    for e in (edges or []):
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
    return out


def _graph_check_from_edge_sets(given_edges_set, expected_edges_set):
    same = set(given_edges_set) & set(expected_edges_set)
    extra = set(given_edges_set) - set(expected_edges_set)
    missing = set(expected_edges_set) - set(given_edges_set)
    return {
        "ok": bool((not extra) and (not missing)),
        "score_triplet": [int(len(same)), int(len(extra)), int(len(missing))],
        "expected_edges": [[int(a), int(b)] for a, b in sorted(expected_edges_set)],
        "given_edges": [[int(a), int(b)] for a, b in sorted(given_edges_set)],
        "missing_edges": [[int(a), int(b)] for a, b in sorted(missing)],
        "extra_edges": [[int(a), int(b)] for a, b in sorted(extra)],
        "num_same_edges": int(len(same)),
        "num_extra_edges": int(len(extra)),
        "num_missing_edges": int(len(missing)),
        "num_gt_edges": int(len(expected_edges_set)),
        "num_pred_edges": int(len(given_edges_set)),
    }


@dataclass
class DisassemblyVlmAgent:
    model: str = "doubao-seed-2-0-pro-260215"
    base_url: str = "https://ark.cn-beijing.volces.com/api/v3"
    api_key_env: str = "ARK_API_KEY"
    reasoning_effort: str = "high"

    def _render_assembled_step(self, env, render_dir, out_dir, removed_part_names, step_idx, background="Lab"):
        env._config.assembled = True
        env.hidden_parts = list(removed_part_names) if removed_part_names else None
        env._camera_ids = [0]
        env.reset(background=background)
        base_state = env.get_env_state()
        imgs = {}
        for cam_id, cam_label in [(0, "front"), (1, "side")]:
            env._camera_ids = [cam_id]
            env.reset(background=background)
            env.set_env_state(base_state)
            env.sim.forward()
            img = env.render(mode="rgb_array")
            img_np = np.squeeze(np.array(img)).astype(np.uint8)
            p = os.path.join(out_dir, f"assembled_{cam_label}_step_{step_idx}.png")
            Image.fromarray(img_np).save(p)
            imgs[cam_label] = p
        merged = os.path.join(out_dir, f"assembled_2view_step_{step_idx}.png")
        _merge_two_views(imgs["front"], imgs["side"], merged)
        return merged

    def _prompt_with_state(self, removed_ids, remaining_ids):
        removed_ids = sorted({int(x) for x in removed_ids})
        state = {"already_removed_part_ids": removed_ids}
        extra = "\n\nCurrent state (MUST follow):\n" + json.dumps(state, ensure_ascii=False) + "\n"
        if remaining_ids is not None:
            remaining_ids = sorted({int(x) for x in remaining_ids})
            extra += "\nRemaining part IDs (MUST pick remove_part_id from this list only):\n" + json.dumps(
                remaining_ids, ensure_ascii=False
            )
            extra += (
                "\n\nStopping rule:\n"
                + '- If "remaining_part_ids" is empty, return {"remove_part_id": null, "connected_part_ids": []}.\n'
                + '- If no remaining part is confidently removable now, return {"remove_part_id": null, "connected_part_ids": []}.\n'
            )
        return INIT_PROMPT + "\n\n" + TEXT_DOM + extra

    def run(
        self,
        furniture_name,
        base_dir="render_image",
        generate=True,
        out_dir=None,
        multi_round=False,
        max_steps=20,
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
        ts = None
        try:
            parts = str(run_tag).split("_")
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                ts = parts[0] + "_" + parts[1]
            elif len(parts) >= 1 and parts[0].isdigit():
                ts = parts[0]
        except Exception:
            ts = None
        if ts is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        with open(os.path.join(out_dir, "run.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "furniture_name": furniture_name,
                    "reasoning_effort": self.reasoning_effort,
                    "timestamp": str(ts),
                    "run_tag": str(run_tag),
                    "multi_round": bool(multi_round),
                    "max_steps": int(max_steps),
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
        part_name_to_rgb, rgb_path = _load_part_name_to_rgb(render_dir)
        id_to_part_name = {}
        if part_name_to_id:
            for k, v in part_name_to_id.items():
                vid = int(v)
                if vid != 0 and vid not in id_to_part_name:
                    id_to_part_name[vid] = str(k)

        xml_path = _furniture_xml_path(furniture_name)
        graph = {}
        edges = set()
        if part_name_to_id and os.path.exists(xml_path):
            graph, edges = _build_conn_graph_from_xml(xml_path, part_name_to_id)

        if not multi_round:
            prompt = INIT_PROMPT + "\n\n" + TEXT_DOM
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
                max_output_tokens=131072
            )
            raw_path = os.path.join(out_dir, "raw_output.txt")
            with open(raw_path, "w") as f:
                f.write(str(response))

            text = _extract_text_from_response(response)
            result = _extract_json(text)
            if graph:
                check = _validate_vlm_connections(result, graph)
                check.update(
                    {
                        "xml_path": xml_path,
                        "part_id_mapping_path": mapping_path,
                        "graph_num_nodes": int(len(graph)),
                        "graph_num_edges": int(len(edges)),
                    }
                )
                result["graph_check"] = check
            out_json = os.path.join(out_dir, "step1.json")
            with open(out_json, "w") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print(json.dumps(result, ensure_ascii=False))
            return result, out_json, parts_merged, assembled_merged

        from furniture.env.furniture_cursor import FurnitureCursorEnv
        from furniture.config import create_parser

        parser = create_parser(env="furniture-cursor-v0")
        config, _ = parser.parse_known_args([])
        config.furniture_name = furniture_name
        config.render_agent = False
        config.unity = True
        config.screen_width = 1024
        config.screen_height = 1024
        config.visual_ob = True
        config.quality = 1

        steps_dir = os.path.join(out_dir, "steps")
        os.makedirs(steps_dir, exist_ok=True)

        removed_ids = []
        removed_part_names = []
        step_perceived_connections = []

        env = None
        try:
            env = FurnitureCursorEnv(config)
            time.sleep(4)
            if part_name_to_rgb:
                env.part_rgba_map = {
                    k: (v[0] / 255.0, v[1] / 255.0, v[2] / 255.0)
                    for k, v in part_name_to_rgb.items()
                }
                env._color = []
            env._config.assembled = True
            env.hidden_parts = None
            env._camera_ids = [0]
            env.reset(background="Lab")

            current_assembled = assembled_merged
            for step_idx in range(int(max_steps)):
                print(f"[VLM] step {step_idx+1}/{int(max_steps)}", flush=True)
                remaining_ids = []
                if id_to_part_name:
                    remaining_ids = sorted(set(id_to_part_name.keys()) - set(removed_ids))
                if id_to_part_name and not remaining_ids:
                    step_dir = os.path.join(steps_dir, f"step_{step_idx+1}")
                    os.makedirs(step_dir, exist_ok=True)
                    result = {"remove_part_id": None, "connected_part_ids": []}
                    out_json = os.path.join(step_dir, "result.json")
                    with open(out_json, "w") as f:
                        json.dump(result, f, ensure_ascii=False, indent=2)
                    print("[VLM] all parts removed, stopping", flush=True)
                    break

                prompt = self._prompt_with_state(removed_ids, remaining_ids if id_to_part_name else None)
                step_dir = os.path.join(steps_dir, f"step_{step_idx+1}")
                os.makedirs(step_dir, exist_ok=True)
                
                # 构建包含多轮完整历史的 payload
                payload = []
                # 遍历历史步，为每一步添加 user 和 assistant 的消息对
                for hist_idx in range(step_idx):
                    hist_dir = os.path.join(steps_dir, f"step_{hist_idx+1}")
                    
                    # 读取历史 prompt
                    hist_prompt_path = os.path.join(hist_dir, "prompt.json")
                    if os.path.exists(hist_prompt_path):
                        with open(hist_prompt_path, "r", encoding="utf-8") as f:
                            hist_prompt_data = json.load(f)
                            # 兼容旧格式和新格式，如果保存的是 payload 列表，则提取最后一条 user message 的文本
                            if isinstance(hist_prompt_data, list):
                                hist_prompt = hist_prompt_data[-1]["content"][-1]["text"]
                            else:
                                hist_prompt = hist_prompt_data.get("prompt", "")
                    else:
                        continue
                    
                    # 读取历史使用的图片
                    if hist_idx == 0:
                        hist_assembled = assembled_merged
                    else:
                        hist_assembled = os.path.join(steps_dir, f"step_{hist_idx}", f"assembled_2view_step_{hist_idx}.png")
                    
                    # 历史 user message
                    payload.append({
                        "role": "user",
                        "content": [
                            {
                                "type": "input_image",
                                "image_url": f"data:image/png;base64,{_encode_image(parts_merged)}",
                            },
                            {
                                "type": "input_image",
                                "image_url": f"data:image/png;base64,{_encode_image(hist_assembled)}",
                            },
                            {"type": "input_text", "text": hist_prompt},
                        ],
                    })
                    
                    # 读取历史 assistant 核心结果
                    hist_result_path = os.path.join(hist_dir, "response_json.json")
                    if os.path.exists(hist_result_path):
                        with open(hist_result_path, "r", encoding="utf-8") as f:
                            hist_result = json.load(f)
                        payload.append({
                            "role": "assistant",
                            "content": json.dumps(hist_result, ensure_ascii=False)
                        })
                
                # 添加当前步 user message
                payload.append({
                    "role": "user",
                    "content": [
                        {
                            "type": "input_image",
                            "image_url": f"data:image/png;base64,{_encode_image(parts_merged)}",
                        },
                        {
                            "type": "input_image",
                            "image_url": f"data:image/png;base64,{_encode_image(current_assembled)}",
                        },
                        {"type": "input_text", "text": prompt},
                    ],
                })

                with open(os.path.join(step_dir, "prompt.json"), "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False, indent=2)
                with open(os.path.join(step_dir, "prompt.txt"), "w", encoding="utf-8") as f:
                    f.write(_render_payload_to_text(payload))
                
                print(f"[VLM] removed={sorted(removed_ids)} remaining={remaining_ids}", flush=True)
                response = client.responses.create(
                    model=self.model,
                    thinking={"type": "enabled"},
                    reasoning={"effort": self.reasoning_effort},
                    input=payload,
                )
                raw_path = os.path.join(step_dir, "raw_output.txt")
                with open(raw_path, "w") as f:
                    f.write(str(response))

                text = _extract_text_from_response(response)
                with open(os.path.join(step_dir, "response_text.txt"), "w", encoding="utf-8") as f:
                    f.write(str(text))

                try:
                    result = _extract_json(text)
                except ValueError as e:
                    retry_prompt = (
                        prompt
                        + "\n\nYour previous answer was NOT valid JSON. "
                        + "Return ONLY a single valid JSON object with keys remove_part_id and connected_part_ids. "
                        + "No markdown, no explanations, no trailing text."
                    )
                    with open(os.path.join(step_dir, "prompt_retry.json"), "w", encoding="utf-8") as f:
                        json.dump({"prompt": retry_prompt}, f, ensure_ascii=False, indent=2)
                    
                    retry_payload = payload.copy()
                    retry_payload[-1] = {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_image",
                                "image_url": f"data:image/png;base64,{_encode_image(parts_merged)}",
                            },
                            {
                                "type": "input_image",
                                "image_url": f"data:image/png;base64,{_encode_image(current_assembled)}",
                            },
                            {"type": "input_text", "text": retry_prompt},
                        ],
                    }
                    
                    with open(os.path.join(step_dir, "prompt_retry.txt"), "w", encoding="utf-8") as f:
                        f.write(_render_payload_to_text(retry_payload))
                        
                    response2 = client.responses.create(
                        model=self.model,
                        thinking={"type": "enabled"},
                        reasoning={"effort": self.reasoning_effort},
                        input=retry_payload,
                    )
                    with open(os.path.join(step_dir, "raw_output_retry.txt"), "w", encoding="utf-8") as f:
                        f.write(str(response2))
                    text2 = _extract_text_from_response(response2)
                    with open(os.path.join(step_dir, "response_text_retry.txt"), "w", encoding="utf-8") as f:
                        f.write(str(text2))
                    try:
                        result = _extract_json(text2)
                    except ValueError:
                        with open(os.path.join(step_dir, "parse_error.json"), "w", encoding="utf-8") as f:
                            json.dump(
                                {
                                    "error": str(e),
                                    "response_text": str(text),
                                    "retry_response_text": str(text2),
                                },
                                f,
                                ensure_ascii=False,
                                indent=2,
                            )
                        raise

                with open(os.path.join(step_dir, "response_json.json"), "w", encoding="utf-8") as f:
                    json.dump(result, f, ensure_ascii=False, indent=2)

                remove_id = result.get("remove_part_id", None)
                remove_id = None if remove_id is None else int(remove_id)
                if remove_id is None:
                    step_perceived_connections.append(
                        {
                            "step": int(step_idx + 1),
                            "remove_part_id": None,
                            "connected_part_ids": [],
                            "perceived_edges": [],
                        }
                    )
                    out_json = os.path.join(step_dir, "result.json")
                    with open(out_json, "w") as f:
                        json.dump(result, f, ensure_ascii=False, indent=2)
                    print("[VLM] model returned null, stopping", flush=True)
                    break

                if remove_id in removed_ids:
                    raise ValueError(f"remove_part_id already removed: {remove_id}")
                if id_to_part_name and remove_id not in id_to_part_name:
                    raise ValueError(f"remove_part_id not in current parts: {remove_id}")
                print(
                    f"[VLM] remove_part_id={remove_id} connected_part_ids={result.get('connected_part_ids', [])}",
                    flush=True,
                )

                if graph:
                    check = _validate_vlm_connections(result, graph)
                    check.update(
                        {
                            "xml_path": xml_path,
                            "part_id_mapping_path": mapping_path,
                            "graph_num_nodes": int(len(graph)),
                            "graph_num_edges": int(len(edges)),
                        }
                    )
                    result["graph_check"] = check

                out_json = os.path.join(step_dir, "result.json")
                with open(out_json, "w") as f:
                    json.dump(result, f, ensure_ascii=False, indent=2)

                conn_ids_norm, edges_norm = _normalize_step_edges(
                    remove_id,
                    result.get("connected_part_ids", []),
                )
                step_perceived_connections.append(
                    {
                        "step": int(step_idx + 1),
                        "remove_part_id": int(remove_id),
                        "connected_part_ids": conn_ids_norm,
                        "perceived_edges": edges_norm,
                    }
                )

                removed_ids.append(int(remove_id))
                if id_to_part_name:
                    removed_part_names.append(id_to_part_name[int(remove_id)])

                current_assembled = self._render_assembled_step(
                    env,
                    render_dir=render_dir,
                    out_dir=step_dir,
                    removed_part_names=removed_part_names,
                    step_idx=step_idx + 1,
                    background="Lab",
                )
                print(
                    f"[VLM] step_done={step_idx+1} removed_now={remove_id} removed_total={len(removed_ids)}",
                    flush=True,
                )

            final = {
                "removed_part_ids": removed_ids,
                "step_perceived_connections": step_perceived_connections,
                "steps_dir": steps_dir,
                "parts_2view": parts_merged,
                "assembled_2view_initial": assembled_merged,
            }
            given_edges_set = set()
            for s in step_perceived_connections:
                given_edges_set |= _normalize_edge_pairs(s.get("perceived_edges", []))
            final["graph_edges"] = [[int(a), int(b)] for a, b in sorted(given_edges_set)]
            if graph:
                expected_edges_set = set()
                for a, b in (edges or set()):
                    ia = int(a)
                    ib = int(b)
                    if ia == ib:
                        continue
                    expected_edges_set.add((min(ia, ib), max(ia, ib)))
                gc = _graph_check_from_edge_sets(given_edges_set, expected_edges_set)
                gc.update(
                    {
                        "xml_path": xml_path,
                        "part_id_mapping_path": mapping_path,
                        "graph_num_nodes": int(len(graph)),
                        "graph_num_edges": int(len(edges)),
                    }
                )
                final["graph_check"] = gc
            summary_path = os.path.join(out_dir, "summary.json")
            with open(summary_path, "w") as f:
                json.dump(final, f, ensure_ascii=False, indent=2)
            print(json.dumps(final, ensure_ascii=False))
            return final, summary_path, parts_merged, assembled_merged
        finally:
            if env is not None:
                try:
                    env.close()
                except:
                    pass


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=str, required=True, help="家具名称")
    parser.add_argument("--base_dir", type=str, default="render_image", help="gen.py 输出根目录")
    parser.add_argument("--no_generate", action="store_true", help="跳过 gen.py，直接用已有图片")
    parser.add_argument("--out_dir", type=str, default=None, help="输出目录（默认 render_image/<target>/vlm）")
    parser.add_argument("--model", type=str, default="doubao-seed-2-0-pro-260215")
    parser.add_argument("--base_url", type=str, default="https://ark.cn-beijing.volces.com/api/v3")
    parser.add_argument("--api_key_env", type=str, default="ARK_API_KEY")
    parser.add_argument("--reasoning_effort", type=str, default="high", choices=["low", "medium", "high"])
    parser.add_argument("--multi", action="store_true", help="多轮拆解")
    parser.add_argument("--max_steps", type=int, default=20, help="最多轮数")
    args = parser.parse_args()

    agent = DisassemblyVlmAgent(
        model=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        reasoning_effort=args.reasoning_effort,
    )
    agent.run(
        args.target,
        base_dir=args.base_dir,
        generate=(not args.no_generate),
        out_dir=args.out_dir,
        multi_round=args.multi,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()
