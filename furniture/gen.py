import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os
import time
import subprocess
import struct
import re
import json
# 导入环境类和配置解析器
from furniture.env.furniture_cursor import FurnitureCursorEnv
from furniture.config import create_parser
from furniture.get_segment import (
    draw_part_id_labels,
    get_segmask,
)
from furniture.manual_steps import render_manual_steps

def clean_unity_processes():
    """强制清理残留的 Unity 进程，防止端口占用和死锁"""
    try:
        # 杀死所有名为 Furniture 的进程
        subprocess.run(["pkill", "-9", "Furniture"], stderr=subprocess.DEVNULL)
        time.sleep(3) # 必须等待足够长的时间让系统回收端口
    except:
        pass


def _build_part_color_map(part_names, seed):
    import random
    import colorsys

    rng = random.Random(int(seed) & 0xFFFFFFFF)
    part_names = list(part_names)
    n = len(part_names)
    out = {}
    for i, part_name in enumerate(part_names):
        h = (i / max(1, n) + rng.uniform(-0.05, 0.05)) % 1.0
        s = rng.uniform(0.30, 0.50)
        v = (0.55 + 0.35 * (((i * 53) % max(1, n)) / max(1, n)) + rng.uniform(-0.08, 0.08))
        s = float(max(0.25, min(0.95, s)))
        v = float(max(0.35, min(0.95, v)))
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        out[str(part_name)] = (
            int(max(0, min(255, round(r * 255)))),
            int(max(0, min(255, round(g * 255)))),
            int(max(0, min(255, round(b * 255)))),
        )
    return out

def render_unity_states_optimized(furniture_name, manual=False):
    # 1. 初始化配置 - 传入空列表 [] 避免解析命令行冲突
    parser = create_parser(env="furniture-cursor-v0")
    config, _ = parser.parse_known_args([]) 
    
    config.furniture_name = furniture_name
    config.render_agent = False    # 隐藏光标
    config.unity = True            # 开启 Unity 模式
    config.screen_width = 1024
    config.screen_height = 1024
    config.visual_ob = True        # 必须开启视觉输出
    config.quality = 1             # 显式设置质量

    # 设定存储目录
    base_dir = "render_image"
    if manual:
        output_dir = os.path.join(base_dir, furniture_name, "manual")
    else:
        output_dir = os.path.join(base_dir, furniture_name)
    os.makedirs(output_dir, exist_ok=True)
    
    cam_ids = [0, 1]        # 0: front, 1: side
    env = None
    try:
        print(f"\n[启动 Unity] 正在加载家具: {furniture_name} (manual={manual})")
        clean_unity_processes()
        
        env = FurnitureCursorEnv(config)
        time.sleep(4) 

        # 字体加载
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
        except:
            font = ImageFont.load_default()

        env._camera_ids = [0]
        env._config.assembled = True
        env.hidden_parts = None
        env.reset(background="Lab")

        part_names = list(env.mujoco_objects.keys())
        part_names = env._objects.sort_parts(part_names)
        part_name_to_rgb = _build_part_color_map(part_names, seed=abs(hash(furniture_name)))
        env.part_rgba_map = {k: (v[0] / 255.0, v[1] / 255.0, v[2] / 255.0) for k, v in part_name_to_rgb.items()}
        env._color = []
        env.reset(background="Lab")

        data_dir = os.path.join(output_dir, "data")
        os.makedirs(data_dir, exist_ok=True)
        with open(os.path.join(data_dir, "color.json"), "w", encoding="utf-8") as f:
            json.dump(
                {"part_name_to_rgb": {k: [int(c) for c in v] for k, v in part_name_to_rgb.items()}},
                f,
                ensure_ascii=False,
                indent=2,
            )

        if manual:
            render_manual_steps(env, output_dir=output_dir, cam_ids=cam_ids)
        else:
            # 模拟 test.py 的 states [False, True]
            states = [False, True]
            for is_assembled in states:
                env.n_del = 0
                state_label = "assembled" if is_assembled else "parts"
                print(f"  状态切换: {state_label}")
                env._config.assembled = is_assembled

                for cam_id in cam_ids:
                    cam_label = "front" if cam_id == 0 else "side"
                    print(f"    渲染: {state_label} {cam_label} 视角")
                    env._camera_ids = [cam_id]
                    env.reset(background='Lab')
                    time.sleep(1.5)
                    base_state = None
                    if not is_assembled:
                        base_state = env.get_env_state()

                    img = env.render(mode="rgb_array")
                    img_np = None
                    if img is not None:
                        img_np = np.squeeze(np.array(img)).astype(np.uint8)

                    if img_np is not None:
                        if not is_assembled:
                            seg_prefix = os.path.join(
                                data_dir, f"segmask_parts_{cam_label}"
                            )
                            seg_ids, _ = get_segmask(
                                env,
                                cam_id=cam_id,
                                output_prefix=seg_prefix,
                                background="Lab",
                                step_sleep=0.2,
                                base_state=base_state,
                                base_img_np=img_np,
                                debug_dir=seg_prefix + "_debug",
                                strategy="isolate",
                            )
                            pil_img = draw_part_id_labels(img_np, seg_ids, font=font)
                        else:
                            pil_img = Image.fromarray(img_np)
                            
                        file_name = f"{state_label}_{cam_label}.png"
                        pil_img.save(os.path.join(output_dir, file_name))

    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"  [严重错误] 家具 {furniture_name} 渲染失败: {e}")
    finally:
        if env is not None:
            try:
                env.close()
            except:
                pass
        clean_unity_processes()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--manual", action="store_true", help="生成 manual 模式图（无标号）")
    # 使用 --target 避免与环境自带的 --furniture_name 缩写冲突
    parser.add_argument("--target", type=str, default="bench_bjoderna_0208", help="家具名称")
    args = parser.parse_args()

    render_unity_states_optimized(args.target, manual=args.manual)
