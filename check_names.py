import numpy as np
from furniture.env.furniture_cursor import FurnitureCursorEnv
from furniture.config import create_parser
import os

def check_names(furniture_name):
    parser = create_parser(env="furniture-cursor-v0")
    config, _ = parser.parse_known_args()
    config.furniture_name = furniture_name
    config.unity = False # No need for unity to check names
    
    env = FurnitureCursorEnv(config)
    env.reset()
    print(f"Object names for {furniture_name}:")
    for name in env.mujoco_objects.keys():
        print(f"  {name}")
    env.close()

if __name__ == "__main__":
    check_names("bed_dalselv_0270")
