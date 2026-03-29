import os
import time
from furniture.manual_steps import render_manual_steps_for_furniture

def get_all_furniture_names(assets_path):
    """提取目录下所有 .xml 文件的前缀"""
    names = []
    if not os.path.exists(assets_path):
        return names
    for file in os.listdir(assets_path):
        if file.endswith(".xml"):
            names.append(file.replace(".xml", ""))
    return sorted(names)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=str, help="家具名称")
    parser.add_argument("--targets", type=str, help="多个家具名称，用逗号分隔")
    parser.add_argument("--all", action="store_true", help="渲染 assets 目录下所有家具")
    parser.add_argument("--assets_path", type=str, default="/home/hl_20/furni/furniture/furniture/env/models/assets/objects/")
    parser.add_argument("--base_dir", type=str, default="render_image")
    args = parser.parse_args()

    if args.all:
        furniture_list = get_all_furniture_names(args.assets_path)
    elif args.targets:
        furniture_list = [s.strip() for s in args.targets.split(",") if s.strip()]
    elif args.target:
        furniture_list = [args.target]
    else:
        raise SystemExit("请提供 --target / --targets / --all 其中之一")

    print(f"开始批量任务，共 {len(furniture_list)} 个家具")
    for name in furniture_list:
        start_time = time.time()
        render_manual_steps_for_furniture(name, base_dir=args.base_dir)
        print(f"--- 家具 {name} 完成，耗时: {time.time() - start_time:.2f}s ---")
    print("所有任务结束。")
