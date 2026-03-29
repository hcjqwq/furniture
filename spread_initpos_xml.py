import argparse
import hashlib
import os
import re


NUMERIC_INITPOS_RE = re.compile(
    r"<numeric\b(?=[^>]*\bname=\"([^\"]*_initpos)\")(?=[^>]*\bdata=\")([^>]*)\bdata=\"([^\"]+)\"",
    re.IGNORECASE,
)


def _stable_unit(name):
    h = hashlib.md5(name.encode("utf-8")).hexdigest()
    v = int(h[:8], 16)
    return (v / 0xFFFFFFFF) * 2.0 - 1.0


def _parse_floats(s):
    parts = [p for p in s.strip().split() if p]
    vals = []
    for p in parts:
        vals.append(float(p))
    return vals, parts


def _format_data(vals, parts, xy_idx=(0, 1), ndigits=6):
    out = list(parts)
    for i in range(len(out)):
        if i < len(vals):
            if i in xy_idx:
                out[i] = f"{float(vals[i]):.{ndigits}f}"
            else:
                out[i] = str(parts[i])
    return " ".join(out)


def spread_initpos_text(text, file_key, factor, jitter, center_mode, ndigits):
    matches = list(NUMERIC_INITPOS_RE.finditer(text))
    if not matches:
        return text, {"changed": False, "count": 0}

    items = []
    for m in matches:
        name = m.group(1)
        data_str = m.group(3)
        try:
            vals, parts = _parse_floats(data_str)
        except Exception:
            continue
        if len(vals) < 2:
            continue
        items.append((m.start(3), m.end(3), name, vals, parts))

    if not items:
        return text, {"changed": False, "count": 0}

    xs = [it[3][0] for it in items]
    ys = [it[3][1] for it in items]
    if center_mode == "mean":
        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)
    else:
        cx = 0.0
        cy = 0.0

    edits = []
    for start, end, name, vals, parts in items:
        key = f"{file_key}|{name}"
        jx = _stable_unit(key + "|x") * float(jitter)
        jy = _stable_unit(key + "|y") * float(jitter)
        x = float(vals[0])
        y = float(vals[1])
        x = cx + (x - cx) * float(factor) + jx
        y = cy + (y - cy) * float(factor) + jy
        vals2 = list(vals)
        vals2[0] = x
        vals2[1] = y
        new_data = _format_data(vals2, parts, ndigits=int(ndigits))
        edits.append((start, end, new_data))

    out = []
    last = 0
    for start, end, rep in sorted(edits, key=lambda x: x[0]):
        out.append(text[last:start])
        out.append(rep)
        last = end
    out.append(text[last:])
    new_text = "".join(out)
    return new_text, {"changed": new_text != text, "count": len(edits)}


def iter_object_xmls(objects_dir):
    for name in sorted(os.listdir(objects_dir)):
        if name.endswith(".xml"):
            yield os.path.join(objects_dir, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--objects_dir",
        type=str,
        default=os.path.join(
            os.path.dirname(__file__), "furniture", "env", "models", "assets", "objects"
        ),
    )
    ap.add_argument("--factor", type=float, default=1.5)
    ap.add_argument("--jitter", type=float, default=0.02)
    ap.add_argument("--center", type=str, choices=["mean", "zero"], default="mean")
    ap.add_argument("--ndigits", type=int, default=6)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--only", type=str, default=None, help="只处理指定xml文件名（如 bed_dalselv_0270.xml）")
    args = ap.parse_args()

    objects_dir = os.path.abspath(args.objects_dir)
    changed_files = 0
    total_edits = 0
    for path in iter_object_xmls(objects_dir):
        if args.only is not None and os.path.basename(path) != args.only:
            continue
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        file_key = os.path.basename(path)
        new_text, info = spread_initpos_text(
            text,
            file_key=file_key,
            factor=args.factor,
            jitter=args.jitter,
            center_mode=args.center,
            ndigits=args.ndigits,
        )
        if info["changed"]:
            changed_files += 1
            total_edits += int(info["count"])
            if not args.dry_run:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(new_text)
        else:
            total_edits += int(info["count"])

    print(
        {
            "objects_dir": objects_dir,
            "factor": float(args.factor),
            "jitter": float(args.jitter),
            "center": str(args.center),
            "dry_run": bool(args.dry_run),
            "changed_files": int(changed_files),
            "total_initpos_updated": int(total_edits),
        }
    )


if __name__ == "__main__":
    main()
