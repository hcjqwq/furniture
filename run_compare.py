import argparse

from furniture.benchmark.compare import run_compare_command


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", type=str, default="")
    parser.add_argument("--targets-file", type=str, default="")
    parser.add_argument("--one-shot-config", type=str, default="eval_configs/vlm_one_shot.yaml")
    parser.add_argument("--multi-step-config", type=str, default="eval_configs/vlm_multi_step.yaml")
    parser.add_argument("--shared-base-dir", type=str, default="render_image")
    parser.add_argument("--out-dir", type=str, default="run_compare")
    parser.add_argument("--batch-name", type=str, default="")
    parser.add_argument("--skip-generate", action="store_true")
    args = parser.parse_args()
    run_compare_command(args)


if __name__ == "__main__":
    main()
