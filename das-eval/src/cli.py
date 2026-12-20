"""Command-line entry point for das-eval."""

import argparse
import re
from pathlib import Path

from . import bsc, mar, prepare, tsq_hdq
from .config import DEFAULT_CONFIG, default_root, load_config


def method_name(value: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value):
        raise argparse.ArgumentTypeError("Invalid method name.")
    return value


def topic_id(value: str) -> str:
    if not re.fullmatch(r"[0-9]{1,3}|all", value):
        raise argparse.ArgumentTypeError("Use a numeric topic ID such as 001.")
    return value.zfill(3)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="das-eval", description="Evaluate academic surveys.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, module, description in (
        ("tsq-hdq", tsq_hdq, "Judge survey structure and writing together."),
        ("mar", mar, "Judge manuscript artifacts from a PDF or cached pages."),
        ("bsc", bsc, "Build citation evidence or judge citation quality."),
        ("prepare", prepare, "Extract Markdown and pages with MinerU."),
    ):
        cmd = commands.add_parser(name, help=description, description=description)
        cmd.set_defaults(run=module.run)
        cmd.add_argument(
            "--root",
            type=Path,
            default=default_root(),
            help="Evaluation workspace (default: ./das-eval if present, otherwise .).",
        )
        methods = cmd.add_mutually_exclusive_group()
        methods.add_argument("--method", type=method_name, help="Method name (default: das).")
        selection = cmd.add_mutually_exclusive_group(required=name == "bsc")
        topic_help = "Three-digit topic ID, e.g. 001."
        if name == "prepare":
            topic_help += " If omitted, prepare all PDFs."
        elif name != "bsc":
            topic_help += " Defaults to 001."
        selection.add_argument("--topic-id", type=topic_id, help=topic_help)
        selection.add_argument("--all", action="store_true", help="Process all topics for this command.")
        cmd.add_argument(
            "--overwrite",
            action="store_true",
            help="Allow replacing existing outputs after a successful run.",
        )
        if name == "prepare":
            methods.add_argument("--dataset-name", dest="method", type=method_name, help=argparse.SUPPRESS)
            prepare.add_arguments(cmd)
            continue
        cmd.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Custom judge settings JSON.")
        cmd.add_argument(
            "--api-mode",
            "--api",
            choices=("off", "on", "config"),
            default="off",
            help="off = Chat Completions (default), on = Responses. Both make API calls.",
        )
        cmd.add_argument("--model-name", default="", help="Override the judge model.")
        if name in {"mar", "tsq-hdq"}:
            cmd.add_argument("--pdf", type=Path, help="Survey PDF for one method and topic.")
        if name == "tsq-hdq":
            methods.add_argument("--methods", help="Comma-separated method names.")
        elif name == "mar":
            cmd.add_argument("--cache-root", type=Path)
            cmd.add_argument("--results-root", type=Path)
            cmd.add_argument(
                "--max-pages", type=int, default=50, help="Maximum pages to judge (default: 50)."
            )
        else:
            bsc.add_arguments(cmd)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.root = args.root.expanduser().resolve()
    args.method = args.method or "das"
    if args.topic_id == "all":
        args.all, args.topic_id = True, None
    if args.command == "tsq-hdq":
        try:
            args.methods = (
                [method_name(m.strip()) for m in args.methods.split(",")] if args.methods else [args.method]
            )
        except argparse.ArgumentTypeError as exc:
            parser.error(str(exc))
    if args.command == "mar" and args.max_pages < 1:
        parser.error("--max-pages must be positive.")
    if getattr(args, "pdf", None) is not None:
        if args.all or len(getattr(args, "methods", [])) > 1:
            parser.error("--pdf requires one method and one topic.")
        args.pdf = args.pdf.expanduser().resolve()
        if not args.pdf.is_file():
            parser.error(f"Missing PDF: {args.pdf}")
        if args.pdf.suffix.lower() != ".pdf":
            parser.error("--pdf expects a PDF file.")
    if args.command in {"mar", "tsq-hdq"} and not args.all:
        args.topic_id = args.topic_id or "001"
    try:
        if args.command != "prepare" and not getattr(args, "build_only", False):
            args.settings = load_config(args.config.expanduser(), args.root)
            if args.api_mode == "config":
                args.api_mode = args.settings["llm_api"].get("api_mode", "off")
                if args.api_mode not in {"on", "off"}:
                    parser.error("Configured api_mode must be on or off.")
        return args.run(args)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"das-eval: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
