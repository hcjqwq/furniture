# Furniture VLM Benchmark

基于 IKEA Furniture Assembly Environment 改装的 **VLM 家具拆解 / 装配推理评测基准**。仓库使用 MuJoCo + Unity 渲染多视角家具图像，让视觉-语言模型（VLM）根据零件分离视图与成品视图，预测家具的拆解顺序或整体连接图，并与 XML 标注的 ground-truth 连接图进行打分。

> 仓库默认 Python 环境：`conda activate furni`

---

## 主要能力

- **图像生成（gen）**：通过 Unity 渲染零件分离图与成品图（front/side 双视图），并自动绘制零件 ID 标号与 connection point 红点。
- **VLM 评测（vlm_benchmark）**：两种评测模式
  - `disassembly`：逐步拆解，每一步预测可拆零件及其连接邻居（支持 `--multi` 多轮重渲染）。
  - `graph_once`：一次性输出整张零件连接图。
- **统一框架层（furniture.benchmark）**：CHAIN 风格的 `config / runner / evaluation / cli`，YAML 驱动、多轮 benchmark、结果汇总导出。
- **对比实验（compare）**：自动生成题目数据，并分别用 `one_shot` 与 `multi_step` 两种配置在同一批 targets 上跑，输出对照结果。

---

## 目录结构

```
furniture/
├── furniture/                   # 主 Python 包
│   ├── gen.py                   #   Unity 渲染入口（生成 4 张评测图）
│   ├── vlm_benchmark.py         #   原生评测入口（支持 --target / --targets / --all）
│   ├── script_agent.py          #   逐步拆解 VLM agent（disassembly 模式）
│   ├── graph_once_agent.py      #   一次性图预测 agent（graph_once 模式）
│   ├── get_segment.py           #   零件分割与 ID/颜色映射
│   ├── manual_steps.py          #   多步渲染辅助逻辑
│   ├── env/                     #   MuJoCo + Unity 环境实现
│   ├── config/                  #   环境配置解析
│   └── benchmark/               #   CHAIN 风格统一框架层
│       ├── core/{config,types}  #     配置与结果数据结构
│       ├── runner.py            #     评测运行编排
│       ├── evaluation/          #     指标汇总与导出
│       ├── compare.py           #     one_shot vs multi_step 对比
│       └── cli.py               #     furnbench 命令行
├── eval_configs/                # YAML 评测配置样例
│   ├── vlm_one_shot.yaml
│   └── vlm_multi_step.yaml
├── binary/                      # Unity Linux 二进制（Furniture.x86_64）
├── demos/                       # 预录制 demo 轨迹（pkl）
├── docs/                        # 原 IKEA 环境文档（安装、配置、扩展）
├── render_image/                # gen.py 默认输出目录
├── run_compare/                 # compare 命令默认输出目录
├── runs_one_shot/, runs_multi_step/  # 默认 benchmark 输出目录
├── run_compare.py               # compare 入口的薄包装
└── run_compare_all.sh           # 一键扫遍 assets 下所有家具
```

---

## 安装

### 前置条件

- Ubuntu 18.04 / WSL2（推荐，仓库自带 Linux 版 Unity 二进制 `binary/Furniture.x86_64`）
- Python 3.7（pybullet 1.9.5 与高版本 Python 不兼容）
- MuJoCo 2.0
- Unity 2018.4.23f1（如需自行重建 Unity 工程）

### 安装步骤

```bash
conda activate furni
cd furniture
pip install -e .
```

详细安装与故障排查见 [`docs/installation.md`](docs/installation.md)。**Headless 服务器** 请先启动虚拟显示器（参考 `docs/installation.md` 的 *Virtual display on headless machines* 一节），并通过 `--virtual_display :1` 指定显示编号。

### API Key

VLM 调用默认走 OpenAI 兼容协议，默认指向火山方舟（豆包），通过环境变量提供：

```bash
export ARK_API_KEY="your-key-here"
```

模型与 endpoint 可在 CLI 参数或 YAML 中覆盖（见下文）。

---

## 1. 生成评测图像（gen）

每个家具需要 4 张图作为 VLM 输入：

- `parts_front.png` / `parts_side.png`：零件分离视图，每个零件叠加整数 ID 标号
- `assembled_front.png` / `assembled_side.png`：成品视图，连接点用红点标注

在仓库根目录（含 `binary/` 的目录）下运行：

```bash
python -m furniture.gen --target table_lack_0825
```

输出默认保存到 `render_image/<furniture_name>/`，附带 `data/color.json`、零件 ID 映射等元数据。

---

## 2. 原生评测入口（vlm_benchmark）

```bash
# 单个家具 — 逐步拆解（默认）
python -m furniture.vlm_benchmark --target table_lack_0825

# 批量评测（逗号分隔）
python -m furniture.vlm_benchmark --targets table_lack_0825,table_dalom_0267

# 跑 assets/objects 下所有家具
python -m furniture.vlm_benchmark --all

# 多轮拆解：每一步重新渲染当前成品状态
python -m furniture.vlm_benchmark --target table_lack_0825 --multi --max_steps 20

# 一次性图模式：直接输出整张连接图
python -m furniture.vlm_benchmark --target table_lack_0825 --mode graph_once
```

**常用参数**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--target` / `--targets` / `--all` | — | 三选一，指定评测对象 |
| `--mode` | `disassembly` | `disassembly` 逐步拆 / `graph_once` 一次性图 |
| `--multi` | False | 多轮模式（每步重新渲染） |
| `--max_steps` | 20 | multi 模式最大轮数 |
| `--model` | `doubao-seed-2-0-pro-260215` | VLM 模型名 |
| `--base_url` | 方舟 API | OpenAI 兼容 endpoint |
| `--api_key_env` | `ARK_API_KEY` | 读取 API key 的环境变量名 |
| `--reasoning_effort` | `high` | `low` / `medium` / `high` |
| `--base_dir` | `render_image` | gen.py 输出根目录 |
| `--no_generate` | False | 缺图时不自动调用 gen |
| `--out_dir` | `vlm_benchmark_runs` | 评测结果根目录 |

**输出**（`vlm_benchmark_runs/<timestamp>/`）：

- `results.jsonl`：逐家具结果与逐步得分
- `summary.json`：整体汇总指标
- 单轮：`.../prompt.txt`
- 多轮：`.../steps/step_k/prompt.txt`（重试时 `prompt_retry.txt`）

---

## 3. 标准化风格框架（furniture.benchmark）

统一的配置驱动评测框架，保持原生执行逻辑不变。安装后可用 `furnbench` 命令，也可走 `python -m furniture.benchmark.cli`。

### 配置文件

`eval_configs/vlm_one_shot.yaml`：

```yaml
runner:
  experiment_name: one_shot
  log_dir: runs_one_shot
  num_runs: 1
agent:
  model: doubao-seed-2-0-pro-260215
  base_url: https://ark.cn-beijing.volces.com/api/v3
  api_key_env: ARK_API_KEY
  reasoning_effort: high
task:
  target: chair_balser_0115
  targets: []
  all_targets: false
  assets_path: furniture/env/models/assets/objects
  base_dir: render_image
  mode: graph_once
  auto_generate: true
  multi_round: false
  max_steps: 1
output:
  save_jsonl: true
  save_summary: true
```

`eval_configs/vlm_multi_step.yaml` 与之结构相同，区别在 `mode: disassembly`、`multi_round: true`、`max_steps: 50`。

### 常用命令

```bash
# 校验配置
python -m furniture.benchmark.cli validate-config eval_configs/vlm_one_shot.yaml

# 单次运行
python -m furniture.benchmark.cli run --config eval_configs/vlm_multi_step.yaml

# 重复 N 次 benchmark
python -m furniture.benchmark.cli benchmark --config eval_configs/vlm_multi_step.yaml --num-runs 3

# 免 YAML 快速运行
python -m furniture.benchmark.cli quick-run --target table_lack_0825 --multi --max-steps 20
python -m furniture.benchmark.cli quick-run --target table_lack_0825 --mode graph_once
```

**输出**：

- `logs/<experiment_name>_<timestamp>/results.jsonl`
- `logs/<experiment_name>_<timestamp>/summary.json`
- `logs/<experiment_name>_<timestamp>/runs/run_<k>/...`

---

## 4. one_shot vs multi_step 对比实验（compare）

自动渲染题目数据，并分别用两份配置在同一批 targets 上跑评测，输出对照结果。

```bash
# 通过 furnbench 子命令
python -m furniture.benchmark.cli compare \
    --targets chair_balser_0115,table_lack_0825

# 或使用顶层入口脚本（参数等价）
python run_compare.py --targets chair_balser_0115,table_lack_0825

# 扫遍 assets/objects 下所有家具
./run_compare_all.sh
```

**常用参数**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--targets` | — | 逗号分隔的 furniture 名称 |
| `--targets-file` | — | 一行一个 furniture 名称的文件 |
| `--one-shot-config` | `eval_configs/vlm_one_shot.yaml` | one_shot 配置路径 |
| `--multi-step-config` | `eval_configs/vlm_multi_step.yaml` | multi_step 配置路径 |
| `--shared-base-dir` | `render_image` | 题目源目录 |
| `--out-dir` | `run_compare` | 对比输出根目录 |
| `--batch-name` | 时间戳 | 本批次子目录名 |
| `--skip-generate` | False | 跳过 gen 步骤（题目已存在时用） |

输出位于 `run_compare/<batch>/<target>/{one_shot,multi_step}/`，并附 `summary.json` 汇总每个家具两种模式的指标差异。

---

## 评测指标

`furniture.benchmark.evaluation` 与原生评测脚本共用一套指标：

- **正确步数 / 总步数**：multi_step 模式逐步正确率
- **图边一致性（graph_same_edges / total_gt_edges）**：预测连接图与 XML ground-truth 的边集相似度
- **覆盖率（recall）与精度（precision）**：边集匹配的 P/R/F1
- **token 用量**：每步 prompt / completion / total tokens

`summary.json` 汇总所有家具的均值与逐项明细，`results.jsonl` 保留逐步轨迹方便 diff。

---

## Ground Truth 来源

每个家具的连接图来自 `furniture/env/models/assets/objects/<name>.xml`：

- `script_agent._build_conn_graph_from_xml` 解析 XML 中的 `<part>` / `<connection>`，构造邻接表
- `script_agent._load_part_name_to_id` 读取 `render_image/<name>/data/part_id_mapping.json`，把零件名映射为整数 ID
- 评测时对比预测边集 `{(a, b)}` 与 ground-truth 边集

---

## 常见问题

**没有 API key？** `export ARK_API_KEY=...` 或自定义 `--api_key_env`。

**Unity 启动失败 / 端口被占用？** `gen.py` 内部已通过 `pkill -9 Furniture` + `sleep` 回收，必要时手动清理：`pkill -9 Furniture`。

**Headless 服务器渲染卡住？** 先启动虚拟显示器并 `export DISPLAY=:1`，详见 [`docs/installation.md`](docs/installation.md)。

**ARK 模型限流？** 调小 `--reasoning_effort` 或换用其他 OpenAI 兼容 endpoint：`--base_url https://api.openai.com/v1 --api_key_env OPENAI_API_KEY --model gpt-4o`。

---

## References

仓库基于以下工作改装而来：

- IKEA Furniture Assembly Environment（Lee et al., ICRA 2021） — https://clvrai.com/furniture
- Robosuite — https://github.com/StanfordVL/robosuite
- MuJoCo-Unity plugin — http://www.mujoco.org/book/unity.html
- DoorGym-Unity — https://github.com/PSVL/DoorGym-Unity

CHAIN 风格框架层接口参考 CHAIN benchmark（同仓库 `CHAIN/` 子目录）。

---

## Citation

原 IKEA Furniture 环境：

```bibtex
@inproceedings{lee2021ikea,
  title     = {{IKEA} Furniture Assembly Environment for Long-Horizon Complex Manipulation Tasks},
  author    = {Lee, Youngwoon and Hu, Edward S and Lim, Joseph J},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2021},
  url       = {https://clvrai.com/furniture},
}
```
