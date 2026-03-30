# IKEA Furniture Assembly Environment for Long-Horizon Complex Manipulation Tasks

[Youngwoon Lee](https://youngwoon.github.io), [Edward S. Hu](https://www.edwardshu.com), [Joseph J. Lim](https://clvrai.com) at [USC CLVR lab](https://clvrai.com)<br/>
[[Environment website (https://clvrai.com/furniture)](https://clvrai.com/furniture)]<br/>
[[arXiv Paper](https://arxiv.org/abs/1911.07246)]

|![](docs/img/agents/video_sawyer_swivel_chair.gif)|![](docs/img/agents/video_baxter_chair.gif)|![](docs/img/agents/video_cursor_round_table.gif)|![](docs/img/agents/video_jaco_tvunit.gif)|![](docs/img/agents/video_panda_table.gif)|
| :---: | :---: | :---: |:---: |:---: |
| Sawyer | Baxter | Cursors | Jaco | Panda |


We are announcing the launch of the **IKEA Furniture Assembly environment** as a first-of-its-kind benchmark for testing and accelerating the automation of physical assembly processes.
An agent (Sawyer, Baxter, Cursor) is required to move, align, and connect furniture parts sequentially.
The task is completed when all parts are connected.


The IKEA Furniture Assembly environment provides:
- Comprehensive modeling of **furniture assembly** task
- 60+ furniture models
- Configurable and randomized backgrounds, lighting, textures
- Realistic robot simulation for Baxter, Sawyer, Jaco, Panda, and more
- Gym interface for easy RL training
- Reinforcement learning and imitation learning benchmarks
- Teleopration with 3D mouse/VR controller

<br>

## Directories
The structure of the repository:
- `docs`: Detail documentation
- `furniture`:
  - `script_agent.py`: VLM 评测核心执行器
  - `vlm_benchmark.py`: 原生评测入口（单/多家具）
  - `benchmark/`: CHAIN风格统一框架层（config/runner/evaluation/cli）
  - `gen.py`: 评测输入图像生成
  - `get_segment.py`: 零件分割与ID映射
  - `manual_steps.py`: 多步渲染辅助逻辑
  - `env`: MuJoCo + Unity 环境实现
  - `config`: 环境配置

## (0) Installation

### Prerequisites
- Ubuntu 18.04, MacOS Catalina, Windows10
- Python 3.7 (pybullet may not work with Python 3.8 or higher)
- Mujoco 2.0
- Unity 2018.4.23f1 ([Install using Unity Hub](https://unity3d.com/get-unity/download))

### Installation
```bash
git clone https://github.com/clvrai/furniture.git
cd furniture
pip install -e .
```

See [`docs/installation.md`](docs/installation.md) for more detailed instruction and troubleshooting.<br/>
If you are on a headless server, make sure you run a [virtual display](docs/installation.md#virtual-display-on-headless-machines) and use `--virtual_display` to specify the display number (e.g. :0 or :1).

## (1) VLM Benchmark: 图像生成

VLM benchmark 使用 Unity 渲染 4 张图作为输入：
- `parts_front.png` / `parts_side.png`：零件分离视图（带 ID 标号）
- `assembled_front.png` / `assembled_side.png`：成品视图

在仓库根目录（包含 `binary/` 的目录）下运行：
```bash
python -m furniture.gen --target table_lack_0825
```

输出默认保存到 `render_image/<furniture_name>/`。

## (2) VLM Benchmark: 评测运行

设置 API key（默认读 `ARK_API_KEY`）后运行：
```bash
export ARK_API_KEY="..."
python -m furniture.vlm_benchmark --target table_lack_0825
```

批量评测（逗号分隔）：
```bash
python -m furniture.vlm_benchmark --targets table_lack_0825,table_dalom_0267
```

多轮拆解（每一步重新渲染当前成品视图）：
```bash
python -m furniture.vlm_benchmark --target table_lack_0825 --multi --max_steps 20
```

一次测试（直接输出整张连接图）：
```bash
python -m furniture.vlm_benchmark --target table_lack_0825 --mode graph_once
```

每次运行会在 `vlm_benchmark_runs/<timestamp>/` 下输出：
- `results.jsonl`：逐家具结果与逐步得分
- `summary.json`：整体汇总
- 单轮：`.../prompt.txt`
- 多轮：`.../steps/step_k/prompt.txt`（重试时 `prompt_retry.txt`）

## (3) CHAIN风格 Benchmark 框架调用

为对齐 CHAIN 风格，仓库新增 `furniture.benchmark` 统一框架层，保留原始 VLM 执行逻辑不变：
- `furniture/benchmark/core`：配置与结果数据结构
- `furniture/benchmark/runner.py`：统一运行编排
- `furniture/benchmark/evaluation`：指标汇总与导出
- `furniture/benchmark/cli.py`：`run/benchmark/validate-config/quick-run/compare`
- `eval_configs/vlm_one_shot.yaml`、`eval_configs/vlm_multi_step.yaml`：YAML 配置样例

配置校验：
```bash
python -m furniture.benchmark.cli validate-config eval_configs/vlm_one_shot.yaml
```

单次运行：
```bash
python -m furniture.benchmark.cli run --config eval_configs/vlm_multi_step.yaml
```

多次 benchmark：
```bash
python -m furniture.benchmark.cli benchmark --config eval_configs/vlm_multi_step.yaml --num-runs 3
```

快速运行（免 YAML）：
```bash
python -m furniture.benchmark.cli quick-run --target table_lack_0825 --multi --max-steps 20
```

图模式快速运行：
```bash
python -m furniture.benchmark.cli quick-run --target table_lack_0825 --mode graph_once
```

统一对比运行（自动生成 problem，并分别跑 one_shot / multi_step）：
```bash
python -m furniture.benchmark.cli compare --targets chair_balser_0115,table_lack_0825
```

输出目录为：
- `logs/<experiment_name>_<timestamp>/results.jsonl`
- `logs/<experiment_name>_<timestamp>/summary.json`
- `logs/<experiment_name>_<timestamp>/runs/run_<k>/...`

<br>

## (4) Documentation
See [documentation](docs/readme.md) for installation and configuration details.

<br>

## (5) References
Our Mujoco environment is developed based on Robosuite and Unity implementation from DoorGym-Unity is used.

* Robosuite environment: https://github.com/StanfordVL/robosuite
* MuJoCo-Unity plugin: http://www.mujoco.org/book/unity.html
* DoorGym-Unity: https://github.com/PSVL/DoorGym-Unity

<br>

## (6) Citation
```
@inproceedings{lee2021ikea,
  title={{IKEA} Furniture Assembly Environment for Long-Horizon Complex Manipulation Tasks},
  author={Lee, Youngwoon and Hu, Edward S and Lim, Joseph J},
  booktitle={IEEE International Conference on Robotics and Automation (ICRA)},
  year={2021},
  url={https://clvrai.com/furniture},
}
```

## Contributors
We thank Alex Yin and Zhengyu Yang for their contributions. We would like to thank everyone who has helped IKEA Furniture Assembly Environment in any way.
