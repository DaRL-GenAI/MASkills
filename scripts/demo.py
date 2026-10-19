#!/usr/bin/env python3
"""One-command MASkills demo on HotpotQA.

Fetches HotpotQA if it is not already on disk, then trains a two-agent skill
library for a few iterations on small slices, through the same library API
the README walks through. Every trained library is written under
``experiments/runs/<run id>/skills_autogen/iter_<i>/`` as readable ``SKILL.md`` files.

Usage:
    export OPENAI_API_KEY=...
    python scripts/demo.py                    # 20 train / 50 val / 100 test, 10 iterations
    python scripts/demo.py --iters 3 --n-train 50
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("OPENAI_BASE_URL", "https://api.openai.com/v1")

import maskills  # noqa: E402

BENCHMARK_PATH = PROJECT_ROOT / "env" / "lang_benchmark" / "HotPotQA"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-train", type=int, default=20)
    p.add_argument("--n-val", type=int, default=50)
    p.add_argument("--n-test", type=int, default=100)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--model", default="gpt-4o-mini", help="LLM preset the agents roll out with")
    p.add_argument("--critic-model", default="gpt-5.1",
                   help="LLM preset for the critic and the operators, as in the paper")
    return p


def ensure_data() -> None:
    """Run scripts/fetch_hotpotqa.py unless the data is already in place."""
    if (BENCHMARK_PATH / "hotpot_dev_distractor_v1.json").exists():
        return
    print(f"[demo] HotpotQA not found under {BENCHMARK_PATH}; fetching it", flush=True)
    subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "fetch_hotpotqa.py"),
         "--out", str(BENCHMARK_PATH)],
        check=True,
    )


def main() -> None:
    args = build_parser().parse_args()
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set:\n  export OPENAI_API_KEY=<your-api-key>")
    ensure_data()

    config = maskills.LanguageTaskConfig(
        exp_name="demo_hotpotqa",
        task_type="qa",
        paradigm="central_credit",
        benchmark_path=str(BENCHMARK_PATH),
        n_train=args.n_train, n_val=args.n_val, n_test=args.n_test,
        num_iterations=args.iters,
        eval_test_every_iter=True,  # a test score per iteration, not only at the ends
        skill_evolution=True,
        llm=maskills.LLMConfig.from_preset(args.model),
        critic_llm=maskills.LLMConfig.from_preset(args.critic_model),
        optimizer_llm=maskills.LLMConfig.from_preset(args.critic_model),
    )

    env = maskills.make_env("language", config)
    trainer = maskills.SkillEvolutionTrainer(
        config=config,
        env=env,
        critic=maskills.SkillCreditCritic(config),
        optimizer=maskills.SkillEvolutionOptimizer(config.get_optimizer_llm()),
    )
    trainer.train()

    print(f"[demo] done. Skill libraries and metrics: "
          f"{trainer.store.get_run_dir(trainer.run_id)}")


if __name__ == "__main__":
    main()
