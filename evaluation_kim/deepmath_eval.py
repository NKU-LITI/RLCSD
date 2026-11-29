from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(os.environ.get("RLCSD_ROOT", Path(__file__).resolve().parents[1]))
EVALUATION_MODULE_DIR = Path(os.environ.get("EVALUATION_MODULE_DIR", ROOT))
sys.path.insert(0, str(EVALUATION_MODULE_DIR))
sys.path.insert(0, str(ROOT))
COMMIT = "0d97187a17b0e1b54ecef109c43a904b50c99506"
AIME26_REVISION = "79037aebdb6580008fb960d17cb21fd3099083e3"
SPECS = {
    "aime24": ("zwhe99/aime90", "2024", 32),
    "aime25": ("math-ai/aime25", "test", 32),
    "aime26": ("math-ai/aime26", "test", 32),
    "amc": ("zwhe99/amc23", "test", 32),
    "math500": ("zwhe99/MATH", "math500", 1),
    "minerva": ("zwhe99/simplerl-minerva-math", "test", 1),
    "olympiad": ("zwhe99/simplerl-OlympiadBench", "test", 1),
    "arc_c": (None, "test", 1),
    "gpqa": ("zwhe99/gpqa_diamond_mc", "test", 1),
}


def selected_datasets() -> list[str]:
    names = os.environ["DATASETS"].split()
    if not names or len(names) != len(set(names)) or any(name not in SPECS for name in names):
        raise ValueError(f"数据集列表为空、重复或不支持：{names}")
    return names


def normalize_aime26(rows: list[dict]) -> list[dict]:
    if len(rows) != 30:
        raise ValueError(f"AIME26 必须包含完整的 30 题，实际 {len(rows)} 题")
    normalized = []
    for index, row in enumerate(rows):
        problem = row.get("problem")
        answer = row.get("answer")
        if problem is None and "prompt" in row:
            users = [message for message in row["prompt"] if message.get("role") == "user"]
            if len(users) != 1:
                raise ValueError(f"第 {index} 题必须有一个 user 消息")
            problem = users[0]["content"]
            answer = row.get("reward_model", {}).get("ground_truth")
        if not isinstance(problem, str) or not problem.strip():
            raise ValueError(f"第 {index} 题缺少 problem")
        answer = str(answer).strip()
        if not re.fullmatch(r"\d{1,3}", answer):
            raise ValueError(f"第 {index} 题答案不是 0–999 整数：{answer}")
        normalized.append({"id": str(index), "problem": problem, "answer": str(int(answer))})
    if len({row["problem"] for row in normalized}) != 30:
        raise ValueError("AIME26 包含重复题目")
    return normalized


def prepare_aime26() -> tuple[Path, dict]:
    from datasets import Dataset, DatasetDict, load_from_disk

    local_file = os.environ.get("AIME26_DATA_FILE")
    if local_file and Path(local_file).is_dir():
        path = Path(local_file).expanduser().resolve()
        rows = list(load_from_disk(str(path))["test"])
        provenance = {"directory": str(path)}
    elif local_file:
        path = Path(local_file).expanduser().resolve()
        if path.suffix == ".parquet":
            import pandas as pd

            rows = pd.read_parquet(path).to_dict("records")
        elif path.suffix == ".jsonl":
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        elif path.suffix == ".json":
            rows = json.loads(path.read_text(encoding="utf-8"))
        else:
            raise ValueError("AIME26_DATA_FILE 仅支持 parquet/json/jsonl")
        provenance = {"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    else:
        cache_root = Path(os.environ.get("EVAL_RESOURCE_ROOT", ROOT))
        path = cache_root / ".cache/hpt_eval/aime26/1aa723e762f461771c984bae1a0da63a04c4bf437185bf6604fe7a418dc2329f/math-ai/aime26"
        if not path.is_dir():
            raise FileNotFoundError(f"本地 AIME26 缓存不存在：{path}；请设置 AIME26_DATA_FILE")
        rows = list(load_from_disk(str(path))["test"])
        provenance = {"directory": str(path), "revision": AIME26_REVISION}
    rows = normalize_aime26(rows)
    digest = hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    provenance["normalized_sha256"] = digest
    data_root = ROOT / ".cache" / "hpt_eval" / "aime26" / digest
    target = data_root / "math-ai" / "aime26"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        DatasetDict({"test": Dataset.from_list(rows)}).save_to_disk(str(target))
    return data_root, provenance


def build_local_gpqa_prompt(problem: str, answer: str) -> tuple[str, str]:
    prefix = "Answer the following multiple choice question. The last line of your response should be of the following format: 'ANSWER: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering."
    problem = problem.removeprefix(prefix).lstrip()
    if "ANSWER: $LETTER" in problem:
        raise ValueError("GPQA 的旧答案格式指令未能清理")
    pattern = re.compile(r"(?m)^(\s*)([A-D])\)\s+")
    labels = [match.group(2) for match in pattern.finditer(problem)]
    if labels != ["A", "B", "C", "D"] or answer not in labels:
        raise ValueError(f"GPQA 选项或答案无效：{labels}/{answer}")
    problem = pattern.sub(lambda match: f"{match.group(1)}({match.group(2)}) ", problem).rstrip()
    return problem + "\n\nPlease write your final answer in the form of \\boxed{A}, \\boxed{B}, \\boxed{C}, or \\boxed{D}", answer


def prepare_local(benchmark: str, evaluator) -> tuple[Path, dict]:
    import pandas as pd
    from datasets import Dataset, DatasetDict

    sources = {"aime24": "aime", "aime25": "aime25", "amc": "amc", "math500": "math",
               "minerva": "minerva", "olympiad": "olympiad_bench", "gpqa": "gpqa"}
    expected = {"aime24": 30, "aime25": 30, "amc": 83, "math500": 500,
                "minerva": 272, "olympiad": 675, "gpqa": 198}
    data_dir = Path(os.environ.get("DATA_DIR", ROOT / "data/SRFT-data"))
    path = data_dir / ("valid.gpqa.parquet" if benchmark == "gpqa" else "valid.all.parquet")
    frame = pd.read_parquet(path)
    frame = frame[frame["data_source"] == sources[benchmark]]
    data_id, split, _ = SPECS[benchmark]
    info = evaluator.DATASET_INFO[data_id]
    info.pop("category_keys", None)
    questions = {}
    for _, row in frame.iterrows():
        users = [message for message in row["prompt"] if message.get("role") == "user"]
        if len(users) != 1:
            raise ValueError(f"本地 {benchmark} 题目必须包含一个 user 消息")
        problem = users[0]["content"]
        answer = str(row["reward_model"]["ground_truth"])
        if benchmark == "gpqa":
            problem, answer = build_local_gpqa_prompt(problem, answer)
        key = str(row["extra_info"]["index"])
        question = {"id": key, info["problem_key"]: problem, info["answer_key"]: answer}
        if key in questions and questions[key] != question:
            raise ValueError(f"重复题目答案或提示不一致：{benchmark}/{key}")
        questions[key] = question
    rows = list(questions.values())
    if len(rows) != expected[benchmark]:
        raise ValueError(f"本地 {benchmark} 题数错误：{len(rows)}，要求 {expected[benchmark]}")
    digest = hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    data_root = ROOT / ".cache/hpt_eval/local_kim" / digest
    target = data_root / data_id
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        DatasetDict({split: Dataset.from_list(rows)}).save_to_disk(str(target))
    return data_root, {"file": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                       "normalized_sha256": digest, "questions": len(rows), "protocol": "local-parquet-deepmath-scoring-v1"}


def load_evaluator():
    from packaging.version import Version

    required = {
        "torch": "2.5.1", "transformers": "4.49.0", "vllm": "0.7.3",
        "math-verify": "0.7.0", "antlr4-python3-runtime": "4.11.0",
    }
    for package, expected in required.items():
        actual = version(package)
        matches = Version(actual).public == expected if package == "torch" else actual == expected
        if not matches:
            raise ValueError(f"评估依赖版本不匹配：{package}={actual}，要求 {expected}")
    directory = Path(os.environ["DEEPMATH_DIR"]).resolve()
    if not directory.exists():
        raise FileNotFoundError(f"本地 DeepMath 不存在：{directory}，请将固定版本 checkout 放到该路径")
    actual = subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()
    if actual != COMMIT:
        raise ValueError(f"DeepMath commit 不匹配：{actual}")
    for staged in (False, True):
        command = ["git", "-C", str(directory), "diff"]
        if staged:
            command.append("--cached")
        subprocess.run(command + ["--quiet", "--", "uni_eval.py", "utils"], check=True)
    sys.path.insert(0, str(directory))
    evaluator = importlib.import_module("uni_eval")
    evaluator.DATASET_INFO["math-ai/aime26"] = {
        "default_split": "test", "problem_key": "problem", "answer_key": "answer",
    }
    return evaluator


def check() -> None:
    from transformers import AutoConfig, AutoTokenizer

    names = selected_datasets()
    checkpoint = Path(os.environ["CKPT"])
    if not (checkpoint / "config.json").is_file() or not (
        list(checkpoint.glob("*.safetensors")) or list(checkpoint.glob("pytorch_model*.bin"))
    ):
        raise ValueError(f"CKPT 必须指向完整 HF 模型：{checkpoint}")
    AutoConfig.from_pretrained(str(checkpoint), local_files_only=True)
    AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
    tp = int(os.environ["TP_SIZE"])
    if tp < 1 or len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) < tp:
        raise ValueError("可见 GPU 数量小于 TP_SIZE 或 TP_SIZE 无效")
    if not 0 < float(os.environ["GPU_MEMORY_UTILIZATION"]) < 1:
        raise ValueError("GPU_MEMORY_UTILIZATION 必须在 0 和 1 之间")
    if int(os.environ["MAX_MODEL_LEN"]) < 1:
        raise ValueError("MAX_MODEL_LEN 必须大于 0")
    evaluator = load_evaluator()
    for name in names:
        if name not in ("arc_c", "aime26"):
            _, provenance = prepare_local(name, evaluator)
            print(f"{name} 本地数据验证通过：{provenance['questions']} 题，{provenance['file']}")
    if "arc_c" in names:
        from evaluation.deepmath_arc_eval import load_arc_questions

        print(f"ARC-C 数据验证通过：{len(load_arc_questions(Path(os.environ['ARC_DATA_FILE'])))} 条")
    if "aime26" in names:
        _, provenance = prepare_aime26()
        print(f"AIME26 数据验证通过：30 题，{provenance}")
    print("DeepMath 版本、依赖、模型及适配数据检查通过，未启动 GPU 推理。")


def run(benchmark: str) -> None:
    if benchmark not in selected_datasets():
        raise ValueError(f"未选中数据集：{benchmark}")
    evaluator = load_evaluator()
    data_id, split, samples = SPECS[benchmark]
    output = Path(os.environ["OUTPUT_ROOT"]) / benchmark
    config = {
        "base_model": str(Path(os.environ["CKPT"]).resolve()),
        "deepmath_commit": COMMIT, "data_id": data_id, "split": split,
        "n": samples, "seed": int(os.environ["SEED"]),
        "max_tokens": int(os.environ["MAX_MODEL_LEN"]),
        "temperature": 0.6, "top_p": 0.95, "top_k": -1,
        "repetition_penalty": 1.0, "dtype": "bfloat16",
        "tensor_parallel_size": int(os.environ["TP_SIZE"]),
        "gpu_memory_utilization": float(os.environ["GPU_MEMORY_UTILIZATION"]),
    }
    data_root = None
    if benchmark == "aime26":
        data_root, config["data_provenance"] = prepare_aime26()
    elif benchmark == "arc_c":
        path = Path(os.environ["ARC_DATA_FILE"]).resolve()
        config["data_provenance"] = {"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        config["max_tokens"] = 8192
    else:
        data_root, config["data_provenance"] = prepare_local(benchmark, evaluator)
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "kim_config.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != config:
            raise ValueError(f"已有结果配置不同，请使用新的 OUTPUT_ROOT：{manifest}")
    elif (output / "generation.jsonl").exists():
        raise ValueError(f"已有生成结果但缺少配置记录：{output}")
    else:
        manifest.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if benchmark == "arc_c":
        from evaluation.deepmath_arc_eval import run as run_arc

        run_arc(argparse.Namespace(
            base_model=Path(config["base_model"]), deepmath_dir=Path(os.environ["DEEPMATH_DIR"]),
            deepmath_commit=COMMIT, data_file=Path(os.environ["ARC_DATA_FILE"]),
            output_dir=output, tensor_parallel_size=config["tensor_parallel_size"],
            gpu_memory_utilization=config["gpu_memory_utilization"], seed=config["seed"],
        ))
        return
    evaluator.eval(
        base_model=config["base_model"], chat_template_name="default", system_prompt_name="disabled",
        output_dir=str(output), bf16=True, tensor_parallel_size=config["tensor_parallel_size"],
        gpu_memory_utilization=config["gpu_memory_utilization"],
        data_dir=str(data_root) if data_root else None, data_id=data_id, split=split,
        max_model_len=config["max_tokens"], temperature=0.6, top_p=0.95,
        top_k=-1, repetition_penalty=1.0, n=samples, seed=config["seed"],
    )


def summarize(output: Path, names: list[str]) -> dict:
    from evaluation.summarize_hpt_deepmath import parse_deepmath_pass1

    rows = []
    for name in names:
        path = output / name / "result.log"
        rows.append({"benchmark": name, "score_percent": parse_deepmath_pass1(path) if path.is_file() else None,
                     "samples_per_question": SPECS[name][2]})
    scores = {row["benchmark"]: row["score_percent"] for row in rows}

    def mean(keys):
        return sum(scores[key] for key in keys) / len(keys) if all(scores.get(key) is not None for key in keys) else None

    return {"deepmath_commit": COMMIT, "datasets": rows,
            "status": "complete" if all(row["score_percent"] is not None for row in rows) else "partial",
            "original_id_mean_percent": mean(("aime24", "aime25", "amc", "math500", "minerva", "olympiad")),
            "extended_math_mean_percent": mean(("aime24", "aime25", "aime26", "amc", "math500", "minerva", "olympiad")),
            "ood_mean_percent": mean(("arc_c", "gpqa"))}


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--benchmark", choices=tuple(SPECS))
    group.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
    elif args.benchmark:
        run(args.benchmark)
    else:
        output = Path(os.environ["OUTPUT_ROOT"])
        summary = summarize(output, selected_datasets())
        output.mkdir(parents=True, exist_ok=True)
        (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=("benchmark", "score_percent", "samples_per_question"))
            writer.writeheader()
            writer.writerows(summary["datasets"])
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
