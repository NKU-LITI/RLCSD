from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from threading import Lock
from typing import Optional

_MODULE = None
_MODULE_LOCK = Lock()


def _load_entropy_math():
    global _MODULE
    if _MODULE is not None:
        return _MODULE
    with _MODULE_LOCK:
        if _MODULE is None:
            source = Path(__file__).resolve().parents[2] / "FadePO" / "hpt" / "verl" / "verl" / "mix_src" / "entropy_math" / "__init__.py"
            if not source.is_file():
                raise FileNotFoundError(f"FadePO reward implementation not found: {source}")
            spec = spec_from_file_location("fadepo_entropy_math_reward", source)
            if spec is None or spec.loader is None:
                raise ImportError(f"Unable to load FadePO reward implementation: {source}")
            module = module_from_spec(spec)
            spec.loader.exec_module(module)
            _MODULE = module
    return _MODULE


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str | list[str],
    extra_info: Optional[dict] = None,
    **kwargs,
) -> dict:
    del data_source, extra_info, kwargs
    score = float(_load_entropy_math().compute_score(f"<think>\n{solution_str}", ground_truth, fast=False))
    return {"score": score, "acc": score}
