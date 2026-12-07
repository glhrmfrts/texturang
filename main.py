from __future__ import annotations

import argparse
import multiprocessing as mp
import json
import sys
from typing import Any
from texturang.model import Project


def str_to_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if str(v).lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif str(v).lower() in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Texturang — Procedural Node-Based Texture Studio"
    )
    parser.add_argument(
        "--test-frames",
        type=int,
        default=None,
        help="Run for N frames and exit automatically (used for automated verification).",
    )
    parser.add_argument(
        "--project",
        type=str,
        default=None,
        help="Initial project to open or render",
    )
    parser.add_argument(
        "--headless",
        nargs="?",
        const=True,
        default=False,
        type=str_to_bool,
        help="Render a project in headless mode without opening a GUI window",
    )
    parser.add_argument(
        "--render-job",
        type=str,
        default=None,
        help="Which render job to execute in headless mode (execute all if unspecified)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Custom output directory for rendered textures (default: exports/)",
    )
    args = parser.parse_args()

    project = None
    if args.project:
        with open(args.project, "rb") as fh:
            projdata = json.load(fh)
            project = Project.from_dict(projdata, args.project)

    if args.headless:
        from texturang.headless import render_project_headless

        if project is None:
            print(
                "[Texturang Headless Error] No project specified to render. Use --project <path.txproj>",
                file=sys.stderr,
            )
            sys.exit(1)

        frames = render_project_headless(
            project,
            render_job_name_or_id=args.render_job,
            output_dir=args.output_dir,
        )
        sys.exit(0 if frames > 0 else 1)

    from texturang.ui import TexturangApp

    app = TexturangApp(
        project,
        headless=args.headless,
        render_job=args.render_job,
        output_dir=args.output_dir,
    )
    app.run(max_frames=args.test_frames)


if __name__ == "__main__":
    mp.freeze_support()
    main()
