import glob
import json
import os
import re
import time
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont


_BACKGROUND_DIR = os.path.join(os.path.dirname(__file__), "background")


@lru_cache(maxsize=1)
def _background_paths():
    if not os.path.isdir(_BACKGROUND_DIR):
        return ()
    paths = []
    for ext in ("png", "jpg", "jpeg", "webp"):
        paths.extend(glob.glob(os.path.join(_BACKGROUND_DIR, f"*.{ext}")))
    paths.sort()
    return tuple(paths)


def _select_background_np(img_np, thr=10):
    paths = _background_paths()
    if not paths:
        return None
    h, w = img_np.shape[:2]
    best_np = None
    best_score = None
    best_path = None
    best_flipud = False
    for p in paths:
        bg = Image.open(p).convert("RGB")
        if bg.size != (w, h):
            bg = bg.resize((w, h), Image.BILINEAR)
        bg_np = np.array(bg, dtype=np.uint8)
        for flipud in (False, True):
            cand = bg_np[::-1, :, :] if flipud else bg_np
            diff = np.abs(img_np.astype(np.int16) - cand.astype(np.int16))
            score = int(np.count_nonzero(np.max(diff, axis=2) > int(thr)))
            if best_score is None or score < best_score:
                best_score = score
                best_np = cand
                best_path = p
                best_flipud = flipud
    return best_np, best_path, best_flipud, best_score


def _foreground_mask(img_np, bg_np, thr=10):
    diff = np.abs(img_np.astype(np.int16) - bg_np.astype(np.int16))
    return np.max(diff, axis=2) > int(thr)


def get_label(name):
    match = re.search(r"part_?(\d+)", name)
    if match:
        return match.group(1)
    match = re.search(r"(\d+)$", name)
    if match:
        return match.group(1)
    return name


def _robust_mask_center(mask):
    coords = np.argwhere(mask)
    if len(coords) == 0:
        return None
    med = np.median(coords, axis=0)
    dist = np.abs(coords - med).sum(axis=1)
    cutoff = np.quantile(dist, 0.7) if len(dist) > 10 else dist.max()
    keep = dist <= cutoff
    coords2 = coords[keep] if np.any(keep) else coords
    cy, cx = coords2.mean(axis=0)
    return float(cx), float(cy)


def list_part_names(env):
    part_names = env._objects.get_children_names()
    return env._objects.sort_parts(part_names)


def build_part_name_to_id(part_names):
    numeric_labels = []
    for name in part_names:
        lab = get_label(name)
        try:
            numeric_labels.append(int(lab))
        except:
            pass

    max_numeric = int(max(numeric_labels)) if numeric_labels else 0
    next_id = max_numeric + 1
    used = set()
    out = {}
    for name in part_names:
        lab = get_label(name)
        v = None
        try:
            v = int(lab)
        except:
            v = None

        if v is not None and v > 0 and v not in used:
            pid = int(v)
        else:
            while next_id in used or next_id == 0:
                next_id += 1
            pid = int(next_id)
            next_id += 1

        used.add(pid)
        out[name] = pid
    return out


def extract_part_name_to_rgb(env, part_names):
    out = {}
    root = getattr(getattr(env, "_objects", None), "root", None)
    if root is None:
        return out
    worldbody = root.find("worldbody")
    if worldbody is None:
        return out

    for part_name in part_names:
        body = worldbody.find(f"./body[@name='{part_name}']")
        if body is None:
            continue
        rgb = None
        for geom in body.findall("geom"):
            gname = geom.attrib.get("name", "")
            if "noviz" in gname:
                continue
            if "rgba" not in geom.attrib:
                continue
            if ("mesh" not in geom.attrib) and ("_mesh" not in gname):
                continue
            rgba = geom.attrib.get("rgba", "").split()
            if len(rgba) < 3:
                continue
            try:
                r = float(rgba[0])
                g = float(rgba[1])
                b = float(rgba[2])
            except:
                continue
            rgb = (
                int(max(0, min(255, round(r * 255)))),
                int(max(0, min(255, round(g * 255)))),
                int(max(0, min(255, round(b * 255)))),
            )
            break
        if rgb is not None:
            out[part_name] = rgb
    return out


def compute_segmask_ids_by_xor_diff(
    env,
    cam_id,
    background="Lab",
    step_sleep=0.0,
    base_state=None,
    base_img_np=None,
    bg_np=None,
    return_meta=False,
    debug_dir=None,
    fg_thr=10,
    strategy="isolate",
    post_reset_hook=None,
):
    old_cam_ids = list(getattr(env, "_camera_ids", [cam_id]))
    old_n_del = getattr(env, "n_del", 0)
    old_hidden_parts = getattr(env, "hidden_parts", None)

    env._camera_ids = [cam_id]
    env.n_del = 0
    env.hidden_parts = None

    if base_state is None:
        env.reset(background=background)
        if post_reset_hook is not None:
            post_reset_hook(env)
        base_state = env.get_env_state()
        if step_sleep > 0:
            time.sleep(step_sleep)

    if base_img_np is None:
        img = env.render(mode="rgb_array")
        base_img_np = np.squeeze(np.array(img)).astype(np.uint8)

    if bg_np is None:
        bg_np, bg_path, bg_flipud, bg_score = _select_background_np(
            base_img_np, thr=fg_thr
        )
    else:
        bg_path = None
        bg_flipud = False
        bg_score = None

    if bg_np is None:
        fg_prev = np.any(base_img_np != 0, axis=2)
    else:
        fg_prev = _foreground_mask(base_img_np, bg_np, thr=fg_thr)
    if debug_dir is not None:
        os.makedirs(debug_dir, exist_ok=True)
        Image.fromarray(base_img_np).save(os.path.join(debug_dir, "00_base.png"))
        if bg_np is not None:
            Image.fromarray(bg_np).save(os.path.join(debug_dir, "01_bg.png"))
            xor_any = np.any(np.bitwise_xor(base_img_np, bg_np) != 0, axis=2)
            Image.fromarray((xor_any.astype(np.uint8) * 255)).save(
                os.path.join(debug_dir, "02_xor_any.png")
            )
        Image.fromarray((fg_prev.astype(np.uint8) * 255)).save(
            os.path.join(debug_dir, "03_fg_all.png")
        )
        meta = {
            "bg_path": bg_path,
            "bg_flipud": bool(bg_flipud),
            "bg_score": None if bg_score is None else int(bg_score),
            "fg_thr": int(fg_thr),
            "fg_pixels": int(np.count_nonzero(fg_prev)),
            "strategy": str(strategy),
        }
        with open(os.path.join(debug_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    part_names = list_part_names(env)
    part_name_to_id = build_part_name_to_id(part_names)

    seg_ids = np.zeros(fg_prev.shape, dtype=np.int32)
    if str(strategy) == "diff":
        hidden = []
        for part_name in reversed(part_names):
            hidden.append(part_name)
            env.hidden_parts = list(hidden)
            env.n_del = 0
            env.reset(background=background)
            env.set_env_state(base_state)
            env.sim.forward()
            if step_sleep > 0:
                time.sleep(step_sleep)
            img = env.render(mode="rgb_array")
            img_np = np.squeeze(np.array(img)).astype(np.uint8)

            if bg_np is None:
                fg_new = np.any(img_np != 0, axis=2)
            else:
                fg_new = _foreground_mask(img_np, bg_np, thr=fg_thr)

            part_mask = fg_prev & (~fg_new)
            if debug_dir is not None:
                safe = re.sub(r"[^a-zA-Z0-9_\\-\\.]+", "_", str(part_name))
                Image.fromarray(img_np).save(os.path.join(debug_dir, f"img_after_{safe}.png"))
                Image.fromarray((fg_new.astype(np.uint8) * 255)).save(
                    os.path.join(debug_dir, f"fg_after_{safe}.png")
                )
                Image.fromarray((part_mask.astype(np.uint8) * 255)).save(
                    os.path.join(debug_dir, f"partmask_{safe}.png")
                )
            seg_ids[part_mask] = int(part_name_to_id[part_name])
            fg_prev = fg_new
    else:
        for part_name in part_names:
            env.hidden_parts = [p for p in part_names if p != part_name]
            env.n_del = 0
            env.reset(background=background)
            env.set_env_state(base_state)
            env.sim.forward()
            if step_sleep > 0:
                time.sleep(step_sleep)
            img = env.render(mode="rgb_array")
            img_np = np.squeeze(np.array(img)).astype(np.uint8)

            if bg_np is None:
                fg = np.any(img_np != 0, axis=2)
            else:
                fg = _foreground_mask(img_np, bg_np, thr=fg_thr)

            if debug_dir is not None:
                safe = re.sub(r"[^a-zA-Z0-9_\\-\\.]+", "_", str(part_name))
                Image.fromarray(img_np).save(os.path.join(debug_dir, f"partonly_{safe}.png"))
                Image.fromarray((fg.astype(np.uint8) * 255)).save(
                    os.path.join(debug_dir, f"partmask_{safe}.png")
                )
            seg_ids[fg] = int(part_name_to_id[part_name])

    env.hidden_parts = old_hidden_parts
    env.n_del = old_n_del
    env._camera_ids = old_cam_ids
    env.reset(background=background)
    env.set_env_state(base_state)
    env.sim.forward()

    if return_meta:
        return seg_ids, base_img_np, part_name_to_id
    return seg_ids, base_img_np


def _encode_seg_ids_rgb(seg_ids):
    seg_ids = np.asarray(seg_ids, dtype=np.int32)
    rgb = np.zeros((seg_ids.shape[0], seg_ids.shape[1], 3), dtype=np.uint8)
    rgb[:, :, 0] = (seg_ids & 255).astype(np.uint8)
    rgb[:, :, 1] = ((seg_ids >> 8) & 255).astype(np.uint8)
    rgb[:, :, 2] = ((seg_ids >> 16) & 255).astype(np.uint8)
    return rgb


def _decode_seg_ids_rgb(rgb_np):
    rgb_np = np.asarray(rgb_np, dtype=np.uint8)
    if rgb_np.ndim != 3 or rgb_np.shape[2] != 3:
        return rgb_np.astype(np.int32)
    r = rgb_np[:, :, 0].astype(np.int32)
    g = rgb_np[:, :, 1].astype(np.int32)
    b = rgb_np[:, :, 2].astype(np.int32)
    return r + (g << 8) + (b << 16)


def save_segmask_ids_png(seg_ids, output_path):
    seg_ids = np.asarray(seg_ids)
    max_id = int(seg_ids.max()) if seg_ids.size else 0
    if max_id <= 65535:
        Image.fromarray(seg_ids.astype(np.uint16)).save(output_path)
    else:
        Image.fromarray(_encode_seg_ids_rgb(seg_ids)).save(output_path)
    return output_path


def load_segmask_ids_png(path):
    arr = np.array(Image.open(path))
    if arr.ndim == 3 and arr.shape[2] == 3:
        return _decode_seg_ids_rgb(arr)
    return arr.astype(np.int32)


def save_preprocessed_segmask(seg_ids, part_name_to_id, output_prefix, part_name_to_rgb=None):
    os.makedirs(os.path.dirname(output_prefix) or ".", exist_ok=True)
    npz_path = output_prefix + ".npz"
    png_path = output_prefix + ".png"
    vis_path = output_prefix + "_vis.png"
    meta_path = output_prefix + ".json"

    part_names = np.array(list(part_name_to_id.keys()), dtype=object)
    part_ids = np.array([int(part_name_to_id[k]) for k in part_names], dtype=np.int32)
    np.savez_compressed(
        npz_path,
        seg_ids=np.asarray(seg_ids, dtype=np.int32),
        part_names=part_names,
        part_ids=part_ids,
    )
    save_segmask_ids_png(seg_ids, png_path)
    seg_ids = np.asarray(seg_ids, dtype=np.int32)
    uniq, counts = np.unique(seg_ids, return_counts=True)
    order = np.argsort(-counts)
    uniq = uniq[order]
    counts = counts[order]
    vis = np.zeros((seg_ids.shape[0], seg_ids.shape[1], 3), dtype=np.uint8)
    id_to_rgb = {}
    for part_name, pid in part_name_to_id.items():
        pid = int(pid)
        if pid == 0:
            continue
        rgb = None
        if part_name_to_rgb is not None:
            rgb = part_name_to_rgb.get(part_name)
        if rgb is None:
            r = (pid * 37 + 17) & 255
            g = (pid * 57 + 91) & 255
            b = (pid * 97 + 53) & 255
            rgb = (int(r), int(g), int(b))
        id_to_rgb[pid] = rgb
    for sid, rgb in id_to_rgb.items():
        vis[seg_ids == int(sid)] = rgb
    Image.fromarray(vis).save(vis_path)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "part_name_to_id": {k: int(v) for k, v in part_name_to_id.items()},
                "part_name_to_rgb": None if part_name_to_rgb is None else {k: [int(c) for c in v] for k, v in part_name_to_rgb.items()},
                "seg_max": int(seg_ids.max()) if seg_ids.size else 0,
                "unique_ids": [int(x) for x in uniq[:50]],
                "unique_counts": [int(x) for x in counts[:50]],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    return npz_path, png_path, vis_path, meta_path


def load_preprocessed_segmask(output_prefix):
    npz_path = output_prefix + ".npz"
    data = np.load(npz_path, allow_pickle=True)
    seg_ids = data["seg_ids"].astype(np.int32)
    part_names = data["part_names"].tolist()
    part_ids = data["part_ids"].astype(np.int32).tolist()
    part_name_to_id = {str(k): int(v) for k, v in zip(part_names, part_ids)}
    return seg_ids, part_name_to_id


def generate_segmask(
    env,
    cam_id,
    output_prefix,
    background="Lab",
    step_sleep=0.0,
    base_state=None,
    base_img_np=None,
    bg_np=None,
    debug_dir=None,
    strategy="isolate",
    post_reset_hook=None,
    fg_thr=10,
):
    seg_ids, _, part_name_to_id = compute_segmask_ids_by_xor_diff(
        env,
        cam_id=cam_id,
        background=background,
        step_sleep=step_sleep,
        base_state=base_state,
        base_img_np=base_img_np,
        bg_np=bg_np,
        return_meta=True,
        debug_dir=debug_dir,
        fg_thr=fg_thr,
        strategy=strategy,
        post_reset_hook=post_reset_hook,
    )
    part_names = list(part_name_to_id.keys())
    part_name_to_rgb = extract_part_name_to_rgb(env, part_names)
    save_preprocessed_segmask(
        seg_ids,
        part_name_to_id,
        output_prefix=output_prefix,
        part_name_to_rgb=part_name_to_rgb,
    )
    return seg_ids, part_name_to_id


def get_segmask(
    env,
    cam_id,
    output_prefix,
    background="Lab",
    step_sleep=0.0,
    base_state=None,
    base_img_np=None,
    bg_np=None,
    debug_dir=None,
    strategy="isolate",
    post_reset_hook=None,
    fg_thr=10,
    force_regen=False,
):
    if (not force_regen) and os.path.exists(output_prefix + ".npz"):
        seg_ids, part_name_to_id = load_preprocessed_segmask(output_prefix)
        if debug_dir is not None:
            need_regen = (int(seg_ids.max()) == 0) or (not os.path.isdir(debug_dir))
            if need_regen:
                return generate_segmask(
                    env,
                    cam_id=cam_id,
                    output_prefix=output_prefix,
                    background=background,
                    step_sleep=step_sleep,
                    base_state=base_state,
                    base_img_np=base_img_np,
                    bg_np=bg_np,
                    debug_dir=debug_dir,
                    strategy=strategy,
                    post_reset_hook=post_reset_hook,
                    fg_thr=fg_thr,
                )
        return seg_ids, part_name_to_id
    return generate_segmask(
        env,
        cam_id=cam_id,
        output_prefix=output_prefix,
        background=background,
        step_sleep=step_sleep,
        base_state=base_state,
        base_img_np=base_img_np,
        bg_np=bg_np,
        debug_dir=debug_dir,
        strategy=strategy,
        post_reset_hook=post_reset_hook,
        fg_thr=fg_thr,
    )


get_or_compute_preprocessed_segmask = get_segmask


def draw_part_id_labels(img_np, seg_ids, font=None, min_pixels=20):
    img_np = np.squeeze(np.array(img_np)).astype(np.uint8)
    seg_ids = np.asarray(seg_ids)

    pil_img = Image.fromarray(img_np)
    draw = ImageDraw.Draw(pil_img)
    if font is None:
        try:
            font = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16
            )
        except:
            font = ImageFont.load_default()

    ids = [int(x) for x in np.unique(seg_ids) if int(x) != 0]
    ids.sort()
    for pid in ids:
        mask = seg_ids == pid
        if int(np.count_nonzero(mask)) < int(min_pixels):
            continue
        center = _robust_mask_center(mask)
        if center is None:
            continue
        cx, cy = center
        label = str(pid)
        for dx, dy in [
            (-2, 0),
            (2, 0),
            (0, -2),
            (0, 2),
            (-2, -2),
            (-2, 2),
            (2, -2),
            (2, 2),
        ]:
            draw.text((cx + dx, cy + dy), label, fill=(0, 0, 0), font=font, anchor="mm")
        draw.text((cx, cy), label, fill=(255, 0, 0), font=font, anchor="mm")
    return pil_img
