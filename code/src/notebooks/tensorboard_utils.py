import os
from typing import Dict, List, Optional

import pandas as pd

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
except Exception as e:
    raise ImportError(
        "tensorboard package is required. Install with `pip install tensorboard`."
    )
try:
    from tensorboard.backend.event_processing.event_file_loader import (
        RawEventFileLoader,
        event_pb2,
    )
except Exception:
    RawEventFileLoader = None
    event_pb2 = None


def find_event_files(root_dir: str) -> List[str]:
    """Recursively find TensorBoard event files under ``root_dir``.

    Matches filenames that start with ``events.out.tfevents`` or end with
    the custom ``.blog`` extension used in this workspace.
    Returns absolute file paths.
    """
    # if a single file path is provided, return it directly
    if os.path.isfile(root_dir):
        return [root_dir]

    matches: List[str] = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fn in filenames:
            if fn.startswith("events.out.tfevents") or fn.endswith(".blog"):
                matches.append(os.path.join(dirpath, fn))
    return matches


def read_event_file_to_dfs(
    event_file: str, tags: Optional[List[str]] = None
) -> Dict[str, pd.DataFrame]:
    """Read scalar tags from a single TensorBoard event file into DataFrames.

    Returns a dict mapping ``tag`` -> DataFrame with columns ``['step','wall_time','value']``.
    If ``tags`` is provided, only those scalar tags are returned (if present).
    """
    ea = EventAccumulator(event_file, size_guidance={"scalars": 0})
    ea.Reload()

    scalar_tags = ea.Tags().get("scalars", [])
    if tags is not None:
        scalar_tags = [t for t in scalar_tags if t in tags]

    out: Dict[str, pd.DataFrame] = {}
    for tag in scalar_tags:
        events = ea.Scalars(tag)
        if not events:
            continue
        rows = [
            {"step": e.step, "wall_time": e.wall_time, "value": e.value} for e in events
        ]
        out[tag] = pd.DataFrame(rows)

    return out


def read_event_file_raw(
    event_file: str, tags: Optional[List[str]] = None
) -> Dict[str, pd.DataFrame]:
    """Parse raw Event protos using RawEventFileLoader -> event_pb2.Event.

    This handles event files that may not match the standard naming or
    are written by different writers. Returns a mapping tag->DataFrame
    with columns ['step','wall_time','value'].
    """
    if RawEventFileLoader is None or event_pb2 is None:
        raise ImportError("tensorboard RawEventFileLoader/event_pb2 not available")

    loader = RawEventFileLoader(event_file)
    tag_rows: Dict[str, List[dict]] = {}
    for raw in loader.Load():
        ev = event_pb2.Event()
        ev.ParseFromString(raw)
        step = int(ev.step) if hasattr(ev, "step") else None
        wall_time = float(ev.wall_time) if hasattr(ev, "wall_time") else None
        if not ev.summary:
            continue
        for v in ev.summary.value:
            tag = v.tag
            if tags is not None and tag not in tags:
                continue
            if hasattr(v, "simple_value"):
                val = float(v.simple_value)
            else:
                continue
            tag_rows.setdefault(tag, []).append(
                {"step": step, "wall_time": wall_time, "value": val}
            )

    return {t: pd.DataFrame(rows) for t, rows in tag_rows.items()}


def collect_dataframes(
    root_dir: str, tags: Optional[List[str]] = None
) -> Dict[str, Dict[str, pd.DataFrame]]:
    """Walk ``root_dir``, find event files and read them into DataFrames.

    Returns a dict mapping ``run_dir`` -> { ``tag``: DataFrame }.
    ``run_dir`` is the directory containing the event file (useful to identify runs).
    """
    event_files = find_event_files(root_dir)
    runs: Dict[str, Dict[str, pd.DataFrame]] = {}
    for ef in event_files:
        run_dir = os.path.dirname(ef)
        dfs: Dict[str, pd.DataFrame] = {}
        try:
            dfs = read_event_file_to_dfs(ef, tags=tags)
        except Exception:
            dfs = {}

        if not dfs:
            try:
                dfs = read_event_file_raw(ef, tags=tags)
            except Exception as exc:
                runs[run_dir] = {"_error": pd.DataFrame([{"error": str(exc)}])}
                continue

        runs[run_dir] = dfs
    return runs


def merge_tag_across_runs(
    runs: Dict[str, Dict[str, pd.DataFrame]], tag: str
) -> pd.DataFrame:
    """Concatenate a single ``tag`` across all runs into one DataFrame.

    The resulting DataFrame has columns ``['run','step','wall_time','value']`` and
    can be grouped or pivoted for comparisons.
    """
    frames: List[pd.DataFrame] = []
    for run_dir, tag_map in runs.items():
        df = tag_map.get(tag)
        if df is None:
            continue
        tmp = df.copy()
        tmp.insert(0, "run", run_dir)
        frames.append(tmp)
    if not frames:
        return pd.DataFrame(columns=["run", "step", "wall_time", "value"])
    return pd.concat(frames, ignore_index=True)


def merge_all_tags_long(runs: Dict[str, Dict[str, pd.DataFrame]]) -> pd.DataFrame:
    """Merge all tags from all runs into a long-format DataFrame.

    Columns: ``run``, ``tag``, ``step``, ``wall_time``, ``value``.
    Empty or missing tags are ignored.
    """
    rows: List[dict] = []
    for run_dir, tag_map in runs.items():
        for tag, df in tag_map.items():
            if tag == "_error":
                continue
            if df is None or df.empty:
                continue
            for _, r in df.iterrows():
                rows.append(
                    {
                        "run": run_dir.split(os.sep)[
                            -1
                        ],  # just the last part of the path for readability
                        "tag": tag,
                        "step": r.get("step"),
                        "wall_time": r.get("wall_time"),
                        "value": r.get("value"),
                    }
                )
    return pd.DataFrame(rows)


def merge_all_tags_wide(
    runs: Dict[str, Dict[str, pd.DataFrame]], index_cols: List[str] = None
) -> pd.DataFrame:
    """Return a wide DataFrame with one column per tag.

    By default the index columns are ``['run','step']``. The function pivots the
    long-format DataFrame produced by :func:`merge_all_tags_long`.
    """
    long = merge_all_tags_long(runs)
    if long.empty:
        return pd.DataFrame()
    if index_cols is None:
        index_cols = ["run", "step"]
    pivot = long.pivot_table(
        index=index_cols, columns="tag", values="value", aggfunc="first"
    ).reset_index()
    pivot.columns.name = None
    return pivot


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Collect TensorBoard scalars into pandas DataFrames"
    )
    parser.add_argument(
        "root",
        nargs="?",
        default=os.path.join("code", "src", "notebooks", "anal-data"),
        help="Root directory to search for event files",
    )
    parser.add_argument("--tag", help="Optional single tag to merge across runs")
    args = parser.parse_args()

    runs = collect_dataframes(args.root)
    print(f"Found {len(runs)} run directories with event files")
    if args.tag:
        merged = merge_tag_across_runs(runs, args.tag)
        print(merged.head())
    else:
        # print a short summary
        for run_dir, tag_map in runs.items():
            tags = [t for t in tag_map.keys() if t != "_error"]
            if not tags:
                print(f"{run_dir}: no scalar tags (or error)")
            else:
                print(f"{run_dir}: tags={tags}")
