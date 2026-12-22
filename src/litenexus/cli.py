"""Discover, check and run the inference modules bundled with this checkout."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from .weights import prepare

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "src/litenexus/launcher.sh"
TASKS = {
    "micro": ("LiTEN-Micro", "3D SDF", "atomic charges and molecular dipoles"),
    "admet": ("LiTEN-ADMET", "SMILES, CSV or SDF", "ADMET property tables"),
    "clip": ("LiTENCLIP", "ligand/pocket LMDB + FASTA", "ranked ligand library"),
    "molcraft": ("Mol-Craft", "lead and objectives in JSON", "scored candidates and shortlist"),
    "lamgen": ("LaMGen", "1-3 targets + ESMC embeddings", "generated SMILES and torsions"),
}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="run_litenexus.py", description=__doc__)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("list", help="show available tasks, inputs and outputs")
    download = commands.add_parser("download", help="fetch and verify release weights without running models")
    download.add_argument("task", nargs="?", choices=["all", *TASKS], default="all")
    check = commands.add_parser("check", help="check dependencies and files for bundled examples")
    check.add_argument("task", nargs="?", choices=["all", *TASKS], default="all")
    run = commands.add_parser("run", help="run inference with the task's native options")
    run.add_argument("task", choices=["all", *TASKS])
    run.add_argument("options", nargs=argparse.REMAINDER, help="task arguments, e.g. admet --smiles CCO")
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "list":
        print(f"{'TASK':<10}{'MODEL':<16}{'INPUT':<32}OUTPUT")
        for key, (name, inputs, outputs) in TASKS.items():
            print(f"{key:<10}{name:<16}{inputs:<32}{outputs}")
        return 0
    # A ZIP extractor may discard executable bits on the shell launcher.
    shell = ["bash", str(LAUNCHER)]
    if args.command == "check":
        tasks = TASKS if args.task == "all" else [args.task]
        failed = []
        for task in tasks:
            status = subprocess.run([*shell, "check", task], check=False).returncode
            if status:
                failed.append(task)
        if failed:
            print("Check failed for " + ", ".join(failed), file=sys.stderr)
        return int(bool(failed))
    if args.command == "download" or (not any(x in args.options for x in ("-h", "--help"))
                                      and (args.task != "all" or not args.options)):
        try:
            prepare(args.task, getattr(args, "options", []), prefetch=args.command == "download")
        except (ValueError, OSError, RuntimeError, KeyError, TypeError) as exc:
            parser.error(str(exc))
    if args.command == "download":
        return 0
    os.execvp("bash", [*shell, args.task, *args.options])
