import numpy as np
from PIL import Image
import os
import time
import subprocess
import struct
# 导入环境类和配置解析器
from furniture.env.furniture_cursor import FurnitureCursorEnv
from furniture.config import create_parser

def clean_unity_processes():
    """强制清理残留的 Unity 进程，防止端口占用和死锁"""
    try:
        # 杀死所有名为 Furniture 的进程
        subprocess.run(["pkill", "-9", "Furniture"], stderr=subprocess.DEVNULL)
        # 额外保险：清理可能残留的端口连接（Linux常用）
        # subprocess.run(["fuser", "-k", "1050/tcp"], stderr=subprocess.DEVNULL)
        time.sleep(3) # 必须等待足够长的时间让系统回收端口
    except:
        pass

def render_unity_states_optimized(furniture_name):
    # 1. 初始化配置
    parser = create_parser(env="furniture-cursor-v0")
    config, _ = parser.parse_known_args()
    
    config.furniture_name = furniture_name
    config.render_agent = False    # 隐藏光标
    config.unity = True            # 开启 Unity 模式
    config.screen_width = 1024
    config.screen_height = 1024
    config.visual_ob = True        # 必须开启视觉输出
    config.quality = 1             # 显式设置质量，防止 set_quality 报错

    # 设定存储目录
    base_dir = "render_image"
    output_dir = os.path.join(base_dir, furniture_name)
    os.makedirs(output_dir, exist_ok=True)
    
    states = [False, True]  #  零件, 成品
    cam_ids = [0, 1]        # 0: front, 1: side

    env = None
    try:
        print(f"\n[启动 Unity] 正在加载家具: {furniture_name}")
        # 在实例化之前先清理一次，确保环境干净
        clean_unity_processes()
        
        # 实例化环境
        env = FurnitureCursorEnv(config)
        
        # --- 关键修复：给 Unity 启动留出时间 ---
        # BrokenPipe 通常是因为连接刚建立 Unity 就挂了，或者还没准备好
        time.sleep(4) 

        for is_assembled in states:
            state_label = "assembled" if is_assembled else "parts"
            print(f"  状态切换: {state_label}")
            
            # 切换状态
            # import pdb; pdb.set_trace()
            env._config.assembled = is_assembled 

            for cam_id in cam_ids:
                cam_label = "front" if cam_id == 0 else "side"
                print(f"    渲染中: {cam_label} 视角")

                # 切换相机
                env._camera_ids = [cam_id]
                env.reset(background='Lab') 
                time.sleep(1.5) # 给相机同步时间

                # 获取图像
                img = env.render(mode="rgb_array")

                if img is not None:
                    img_np = np.array(img)
                    img_squeezed = np.squeeze(img_np)
                    
                    if img_squeezed.ndim == 3:
                        file_name = f"{state_label}_{cam_label}.png"
                        save_path = os.path.join(output_dir, file_name)
                        Image.fromarray(img_squeezed.astype(np.uint8)).save(save_path)
                        print(f"    [成功] 已保存: {file_name}")
                    else:
                        print(f"    [警告] 图像维度异常: {img_np.shape}")
                else:
                    print(f"    [错误] Unity 未返回图像")

    except Exception as e:
        print(f"  [严重错误] 家具 {furniture_name} 渲染失败: {e}")
    finally:
        if env is not None:
            try:
                env.close()
            except:
                pass
        clean_unity_processes()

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
    assets_path = "/home/hl_20/furni/furniture/furniture/env/models/assets/objects/"
    furniture_list = {"bed_dalselv_0270"} #get_all_furniture_names(assets_path)
    
    print(f"开始批量任务，共 {len(furniture_list)} 个家具")
    
    for name in furniture_list:
        # 跳过已经渲染成功的家具（断点续传逻辑）
        # if os.path.exists(os.path.join("render_image", name, "parts_side.png")):
        #     print(f"跳过已存在的家具: {name}")
        #     continue
            
        start_time = time.time()
        render_unity_states_optimized(name)
        print(f"--- 家具 {name} 完成，耗时: {time.time() - start_time:.2f}s ---")

    print("所有任务结束。")