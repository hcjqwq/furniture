import os
import time
import subprocess
import numpy as np
from PIL import Image

def clean_unity_processes():
    try:
        subprocess.run(["pkill", "-9", "Furniture"], stderr=subprocess.DEVNULL)
        time.sleep(3)
    except:
        pass


def _init_object_colors(env):
    import random
    import colorsys

    n = env.n_objects
    for i in range(n):
        h = i / n
        h += random.uniform(-0.05, 0.05)
        h = h % 1.0
        s = random.uniform(0.2, 0.4)
        v = random.uniform(0.6, 0.9)
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        env._color.append((r, g, b))


def render_manual_steps(
    env,
    output_dir,
    cam_ids=(0, 1),
    background="Lab",
    step_sleep=1.5,
    verbose=True,
):
    os.makedirs(output_dir, exist_ok=True)
    env._config.assembled = True
    n = env.n_objects

    for i in range(n):
        env.n_del = i
        for cam_id in cam_ids:
            cam_label = "front" if cam_id == 0 else "side"
            if verbose:
                print(f"    渲染 manual: 第{i}步 {cam_label} 视角")
            env._camera_ids = [cam_id]
            env.reset(background=background)
            time.sleep(step_sleep)
            img = env.render(mode="rgb_array")
            if img is None:
                continue
            img_np = np.squeeze(np.array(img)).astype(np.uint8)
            file_name = f"{cam_label}_step_{i}.png"
            Image.fromarray(img_np).save(os.path.join(output_dir, file_name))
            if verbose:
                print(f"    [成功] 已保存 manual: {file_name}")


def render_manual_steps_for_furniture(
    furniture_name,
    base_dir="render_image",
    screen_width=1024,
    screen_height=1024,
    quality=1,
    startup_sleep=4,
    step_sleep=1.5,
    background="Lab",
    cam_ids=(0, 1),
    clean_unity=True,
):
    from furniture.env.furniture_cursor import FurnitureCursorEnv
    from furniture.config import create_parser

    parser = create_parser(env="furniture-cursor-v0")
    config, _ = parser.parse_known_args([])

    config.furniture_name = furniture_name
    config.render_agent = False
    config.unity = True
    config.screen_width = screen_width
    config.screen_height = screen_height
    config.visual_ob = True
    config.quality = quality

    output_dir = os.path.join(base_dir, furniture_name, "manual")
    os.makedirs(output_dir, exist_ok=True)

    env = None
    try:
        if clean_unity:
            clean_unity_processes()
        env = FurnitureCursorEnv(config)
        time.sleep(startup_sleep)
        _init_object_colors(env)
        render_manual_steps(
            env,
            output_dir=output_dir,
            cam_ids=cam_ids,
            background=background,
            step_sleep=step_sleep,
        )
    finally:
        if env is not None:
            try:
                env.close()
            except:
                pass
        if clean_unity:
            clean_unity_processes()

    return output_dir


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=str, required=True, help="家具名称")
    parser.add_argument("--base_dir", type=str, default="render_image", help="输出根目录")
    args = parser.parse_args()

    render_manual_steps_for_furniture(args.target, base_dir=args.base_dir)
