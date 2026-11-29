"""Command-line interface. Run `python -m analogy --help` for all options."""

import argparse

from .config import env, load_env
from .llm import make_client
from .runner import run_trials
from .scorer import compare_handcheck, export_handcheck, score_model
from .stimuli import CONDITIONS, load_stimuli
from .summary import summarize


def main() -> None:
    load_env()
    p = argparse.ArgumentParser(prog="python -m analogy", description="Analogical transfer experiments with LLMs.")
    sub = p.add_subparsers(dest="command", required=True)

    def add_model_args(sp, default_provider="openai"):
        sp.add_argument("--provider", default=default_provider, choices=["openai", "mock"],
                        help="'mock' is a free fake model for testing the pipeline.")
        sp.add_argument("--model", help="Model name, e.g. the one set as OPENAI_MODEL in .env.")

    run = sub.add_parser("run", help="Give the problems to a model and save the answers.")
    add_model_args(run)
    run.add_argument("--targets", nargs="+", help="Problem ids (default: all).")
    run.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    run.add_argument("--n", type=int, help="Answers per problem per condition (default: from stimuli.json).")
    run.add_argument("--temperature", type=float, help="Default: from stimuli.json.")
    run.add_argument("--max-tokens", type=int, default=4000)
    run.add_argument("--seed", type=int, default=2026)
    run.add_argument("--workers", type=int, default=4, help="Parallel requests.")

    score = sub.add_parser("score", help="Score saved answers for the split-and-meet solution.")
    add_model_args(score)
    score.add_argument("--judge-model", help="Model used as the scorer (default: OPENAI_JUDGE_MODEL in .env).")
    score.add_argument("--workers", type=int, default=4)

    for name, helptext in [("summary", "Print solve rates, transfer, and hint gain."),
                           ("handcheck-export", "Write a 20%% sample to CSV for hand-scoring."),
                           ("handcheck-compare", "Compare your hand scores with the automatic scores.")]:
        sp = sub.add_parser(name, help=helptext)
        add_model_args(sp)
        if name == "handcheck-compare":
            sp.add_argument("--file", help="Hand-scored CSV (default: data/results/handcheck_<model>.csv).")

    an = sub.add_parser("analyze", help="Chi-square tests for P1-P3, figures, and analysis.md.")
    an.add_argument("--provider", default="openai", choices=["openai", "mock"])
    an.add_argument("--model", nargs="+", help="One or more models to analyze and compare (first one = baseline).")
    an.add_argument("--no-figures", action="store_true", help="Skip the PNG figures.")

    args = p.parse_args()
    if args.command == "analyze":
        from .analysis import analyze
        default = env("OPENAI_MODEL") if args.provider == "openai" else "mock-model"
        models = args.model or ([default] if default else [])
        if not models:
            raise SystemExit("Choose models with --model or set OPENAI_MODEL in .env.")
        analyze(models, figures=not args.no_figures)
        return

    stimuli = load_stimuli()
    model = args.model or (env("OPENAI_MODEL") if args.provider == "openai" else "mock-model")
    if not model:
        raise SystemExit("Choose a model with --model or set OPENAI_MODEL in .env.")

    if args.command == "run":
        temperature = args.temperature if args.temperature is not None else stimuli["design"]["temperature"]
        n = args.n or stimuli["design"]["samples_per_target_per_condition"]
        client = make_client(args.provider, model, temperature, args.max_tokens, args.seed)
        targets = args.targets or [t["id"] for t in stimuli["targets"]]
        unknown = set(targets) - set(stimuli["targets_by_id"])
        if unknown:
            raise SystemExit(f"Unknown problem ids: {', '.join(unknown)}")
        run_trials(client, stimuli, targets, args.conditions, n, args.seed, args.workers)
    elif args.command == "score":
        judge_model = args.judge_model or (env("OPENAI_JUDGE_MODEL") if args.provider == "openai" else "mock-judge")
        if not judge_model:
            raise SystemExit("Choose a scorer with --judge-model or set OPENAI_JUDGE_MODEL in .env.")
        judge = make_client(args.provider, judge_model, None, 1000)
        score_model(judge, stimuli, model, args.workers)
    elif args.command == "summary":
        summarize(model)
    elif args.command == "handcheck-export":
        export_handcheck(model)
    elif args.command == "handcheck-compare":
        compare_handcheck(model, args.file)


if __name__ == "__main__":
    main()
