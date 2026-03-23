from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from html import escape
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
COMPARISON_DIR = RESULTS_DIR / "comparison"
PLOTS_DIR = COMPARISON_DIR / "plots"


def safe_int(value: str) -> int:
    return int(str(value).strip())


def parse_reference_string(value: str) -> Tuple[int, int]:
    match = re.search(r"Ps[, _]+(\d+):(\d+)", str(value))
    if not match:
        raise ValueError(f"Could not parse Psalm reference from: {value}")
    return int(match.group(1)), int(match.group(2))


def build_gold_rows(path: Path) -> List[dict]:
    rows: List[dict] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            chapter = safe_int(row["REF_chapter"])
            verse = safe_int(row["REF_verse"])
            paragraph_id = str(row["paragraph_id"]).strip()
            rows.append(
                {
                    "source_id": f"Ps_{chapter}:{verse}_{paragraph_id}",
                    "psalm_ref": str(chapter),
                    "verse_ref": f"Ps_{chapter}:{verse}",
                }
            )
    return rows


def calc_metrics(predicted: Iterable[Tuple[str, str]], gold: Iterable[Tuple[str, str]]) -> Dict[str, float]:
    predicted_set = set(predicted)
    gold_set = set(gold)

    tp = len(predicted_set & gold_set)
    fp = len(predicted_set - gold_set)
    fn = len(gold_set - predicted_set)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = tp / len(gold_set) if gold_set else 0.0

    return {
        "predictions": len(predicted_set),
        "gold_rows": len(gold_set),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


def paragraph_id_from_source_id(source_id: str) -> str:
    return str(source_id).rsplit("_", 1)[-1]


def detect_passim_config(path: Path) -> Dict[str, str]:
    name = path.name
    reference_level = "verse" if name.startswith("merged__verses_") else "psalm"
    source_level = "paragraph" if "paragraphs" in name else "quotation"
    experiment = f"{reference_level}s_in_{source_level}s"
    if source_level == "quotation":
        experiment = f"{reference_level}s_in_psalms"
    return {
        "reference_level": reference_level,
        "source_level": source_level,
        "experiment": experiment,
    }


def parse_passim_params(path: Path) -> Dict[str, str]:
    stem = path.stem
    match = re.search(r"__n(?P<n>[^_]+)_a(?P<a>[^_]+)_m(?P<m>[^_]+)_df(?P<df>[^_]+)_g(?P<g>[^_]+)$", stem)
    if not match:
        return {
            "passim_n": "",
            "passim_a": "",
            "passim_m": "",
            "passim_df": "",
            "passim_g": "",
            "parameter_combo": stem,
        }

    params = {
        "passim_n": match.group("n"),
        "passim_a": match.group("a"),
        "passim_m": match.group("m"),
        "passim_df": match.group("df"),
        "passim_g": match.group("g"),
    }
    params["parameter_combo"] = (
        f"n{params['passim_n']}_a{params['passim_a']}_m{params['passim_m']}_"
        f"df{params['passim_df']}_g{params['passim_g']}"
    )
    return params


def build_passim_plot_label(row: dict) -> str:
    return (
        f"{row['experiment']} | "
        f"{row['matching_scope']} | "
        f"{row['parameter_combo']}"
    )


def build_trace_plot_label(row: dict) -> str:
    return f"{row['experiment']} | {row['mode']} | s{row['shingle_s']} | thr{row['threshold']}"


def build_vulgata_plot_label(row: dict) -> str:
    return f"{row['experiment']} | {row['mode']} | thr{row['threshold']}"


def build_top_f1_label(row: dict) -> str:
    parts = [row["method"], row.get("experiment", "")]
    if row["method"] == "passim":
        parts.extend([row.get("matching_scope", ""), row.get("parameter_combo", "")])
    else:
        parts.append(row.get("parameter_combo", ""))
    return " | ".join(part for part in parts if part)


def to_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def build_sort_key(row: dict) -> Tuple:
    if row["method"] == "passim":
        return (
            row.get("experiment", ""),
            row.get("matching_scope", ""),
            to_float(row.get("passim_n")),
            to_float(row.get("passim_a")),
            to_float(row.get("passim_m")),
            str(row.get("passim_df", "")),
            to_float(row.get("passim_g")),
        )
    if row["method"] == "TRACE":
        return (
            row.get("experiment", ""),
            row.get("mode", ""),
            to_float(row.get("shingle_s")),
            to_float(row.get("threshold")),
        )
    return (
        row.get("experiment", ""),
        row.get("mode", ""),
        to_float(row.get("threshold")),
    )


def build_plot_label(row: dict) -> str:
    if row["method"] == "passim":
        return build_passim_plot_label(row)
    if row["method"] == "TRACE":
        return build_trace_plot_label(row)
    return build_vulgata_plot_label(row)


def method_slug(method: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", method.lower()).strip("_")


def write_text(handle, x: float, y: float, text: str, **attrs) -> None:
    attr_str = " ".join(f'{key.replace("_", "-")}="{escape(str(value))}"' for key, value in attrs.items())
    handle.write(f'<text x="{x:.2f}" y="{y:.2f}" {attr_str}>{escape(text)}</text>\n')


def svg_header(handle, width: int, height: int) -> None:
    handle.write(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">\n'
    )
    handle.write('<rect width="100%" height="100%" fill="white"/>\n')


def draw_axes(handle, left: int, top: int, plot_width: int, plot_height: int) -> None:
    handle.write(
        f'<line x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" y2="{top + plot_height}" '
        'stroke="#333" stroke-width="1.5"/>\n'
    )
    handle.write(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" '
        'stroke="#333" stroke-width="1.5"/>\n'
    )


def draw_rotated_labels(handle, labels: List[str], x_positions: List[float], baseline_y: int) -> None:
    for label, x_pos in zip(labels, x_positions):
        handle.write(
            f'<text x="{x_pos:.2f}" y="{baseline_y}" font-size="10" fill="#333" '
            f'text-anchor="end" transform="rotate(-35 {x_pos:.2f} {baseline_y})">{escape(label)}</text>\n'
        )


def draw_legend(handle, items: List[Tuple[str, str]], x: int, y: int) -> None:
    current_x = x
    for label, color in items:
        handle.write(f'<rect x="{current_x}" y="{y - 10}" width="16" height="10" fill="{color}"/>\n')
        write_text(handle, current_x + 22, y, label, font_size="11", fill="#333")
        current_x += 100


def draw_y_grid(
    handle,
    left: int,
    top: int,
    plot_width: int,
    plot_height: int,
    ticks: List[float],
    max_value: float,
    formatter,
) -> None:
    for tick in ticks:
        y_pos = top + plot_height - (tick / max_value) * plot_height if max_value else top + plot_height
        handle.write(
            f'<line x1="{left}" y1="{y_pos:.2f}" x2="{left + plot_width}" y2="{y_pos:.2f}" '
            'stroke="#d9d9d9" stroke-width="1" stroke-dasharray="4 3"/>\n'
        )
        write_text(handle, left - 10, y_pos + 4, formatter(tick), font_size="10", fill="#555", text_anchor="end")


def percent_label(value: float) -> str:
    return f"{value:.1f}%"


def plot_method_metrics(method: str, rows: List[dict]) -> None:
    sorted_rows = sorted(rows, key=build_sort_key)
    labels = [build_plot_label(row) for row in sorted_rows]
    metric_names = ["precision", "recall", "f1"]
    colors = {
        "precision": "#1b9e77",
        "recall": "#d95f02",
        "f1": "#7570b3",
    }

    width = max(1200, 220 + len(sorted_rows) * 140)
    height = 780
    left = 90
    top = 70
    plot_width = width - 150
    plot_height = 420
    baseline_y = top + plot_height + 140
    step = plot_width / max(len(sorted_rows) - 1, 1)
    x_positions = [left + (index * step if len(sorted_rows) > 1 else plot_width / 2) for index in range(len(sorted_rows))]

    path = PLOTS_DIR / f"{method_slug(method)}_metrics_by_params.svg"
    with path.open("w", encoding="utf-8") as handle:
        svg_header(handle, width, height)
        write_text(handle, width / 2, 34, f"{method}: metrics by parameter configuration", font_size="22", fill="#111", text_anchor="middle")
        draw_axes(handle, left, top, plot_width, plot_height)
        draw_y_grid(handle, left, top, plot_width, plot_height, [0.0, 25.0, 50.0, 75.0, 100.0], 100.0, percent_label)
        write_text(handle, 28, top + plot_height / 2, "Percent", font_size="12", fill="#333", text_anchor="middle", transform=f"rotate(-90 28 {top + plot_height / 2:.2f})")
        write_text(handle, width / 2, height - 24, "Parameter configuration", font_size="13", fill="#333", text_anchor="middle")

        for metric in metric_names:
            points = []
            for x_pos, row in zip(x_positions, sorted_rows):
                value = max(0.0, min(100.0, to_float(row.get(metric)) * 100.0))
                y_pos = top + plot_height - (value / 100.0) * plot_height
                points.append((x_pos, y_pos, value))

            polyline_points = " ".join(f"{x_pos:.2f},{y_pos:.2f}" for x_pos, y_pos, _ in points)
            handle.write(
                f'<polyline fill="none" stroke="{colors[metric]}" stroke-width="2.5" points="{polyline_points}"/>\n'
            )
            for x_pos, y_pos, value in points:
                handle.write(f'<circle cx="{x_pos:.2f}" cy="{y_pos:.2f}" r="4" fill="{colors[metric]}"/>\n')
                write_text(handle, x_pos, y_pos - 10, percent_label(value), font_size="9", fill=colors[metric], text_anchor="middle")

        for x_pos in x_positions:
            handle.write(
                f'<line x1="{x_pos:.2f}" y1="{top + plot_height}" x2="{x_pos:.2f}" y2="{top + plot_height + 6}" '
                'stroke="#333" stroke-width="1"/>\n'
            )

        draw_rotated_labels(handle, labels, x_positions, baseline_y)
        draw_legend(handle, [(metric, colors[metric]) for metric in metric_names], left, top - 22)
        handle.write("</svg>\n")


def plot_method_confusion_counts(method: str, rows: List[dict]) -> None:
    sorted_rows = sorted(rows, key=build_sort_key)
    labels = [build_plot_label(row) for row in sorted_rows]
    count_names = ["TP", "FP", "FN"]
    colors = {"TP": "#2e8b57", "FP": "#d62728", "FN": "#7570b3"}

    width = max(1200, 220 + len(sorted_rows) * 140)
    height = 780
    left = 90
    top = 70
    plot_width = width - 150
    plot_height = 420
    baseline_y = top + plot_height + 140
    slot_width = plot_width / max(len(sorted_rows), 1)
    group_width = min(84, slot_width * 0.72)
    bar_width = group_width / len(count_names)
    x_positions = [left + slot_width * (index + 0.5) for index in range(len(sorted_rows))]

    path = PLOTS_DIR / f"{method_slug(method)}_tp_fp_fn_percent.svg"
    with path.open("w", encoding="utf-8") as handle:
        svg_header(handle, width, height)
        write_text(handle, width / 2, 34, f"{method}: TP / FP / FN share by parameter configuration", font_size="22", fill="#111", text_anchor="middle")
        draw_axes(handle, left, top, plot_width, plot_height)
        draw_y_grid(handle, left, top, plot_width, plot_height, [0.0, 25.0, 50.0, 75.0, 100.0], 100.0, percent_label)
        write_text(handle, 28, top + plot_height / 2, "Percent", font_size="12", fill="#333", text_anchor="middle", transform=f"rotate(-90 28 {top + plot_height / 2:.2f})")
        write_text(handle, width / 2, height - 24, "Parameter configuration", font_size="13", fill="#333", text_anchor="middle")

        for x_center, row in zip(x_positions, sorted_rows):
            start_x = x_center - group_width / 2
            total = sum(to_float(row.get(count_name)) for count_name in count_names)
            for index, count_name in enumerate(count_names):
                raw_value = to_float(row.get(count_name))
                value = (raw_value / total * 100.0) if total else 0.0
                bar_height = (value / 100.0) * plot_height
                x_pos = start_x + index * bar_width
                y_pos = top + plot_height - bar_height
                handle.write(
                    f'<rect x="{x_pos:.2f}" y="{y_pos:.2f}" width="{bar_width - 2:.2f}" height="{bar_height:.2f}" '
                    f'fill="{colors[count_name]}"/>\n'
                )
                write_text(handle, x_pos + (bar_width - 2) / 2, y_pos - 8, percent_label(value), font_size="9", fill=colors[count_name], text_anchor="middle")

            handle.write(
                f'<line x1="{x_center:.2f}" y1="{top + plot_height}" x2="{x_center:.2f}" y2="{top + plot_height + 6}" '
                'stroke="#333" stroke-width="1"/>\n'
            )

        draw_rotated_labels(handle, labels, x_positions, baseline_y)
        draw_legend(handle, [(count_name, colors[count_name]) for count_name in count_names], left, top - 22)
        handle.write("</svg>\n")


def plot_top_f1_overall(rows: List[dict]) -> None:
    top_rows = sorted(
        rows,
        key=lambda row: (
            float_or_default(row.get("f1")),
            float_or_default(row.get("recall")),
            float_or_default(row.get("precision")),
        ),
        reverse=True,
    )[:5]
    labels = [build_top_f1_label(row) for row in top_rows]
    metric_names = ["precision", "recall", "f1"]
    colors = {
        "precision": "#1b9e77",
        "recall": "#d95f02",
        "f1": "#7570b3",
    }

    width = 1400
    height = 760
    left = 90
    top = 70
    plot_width = width - 150
    plot_height = 410
    baseline_y = top + plot_height + 135
    slot_width = plot_width / max(len(top_rows), 1)
    group_width = min(120, slot_width * 0.75)
    bar_width = group_width / len(metric_names)
    x_positions = [left + slot_width * (index + 0.5) for index in range(len(top_rows))]

    path = PLOTS_DIR / "top5_f1_overall.svg"
    with path.open("w", encoding="utf-8") as handle:
        svg_header(handle, width, height)
        write_text(handle, width / 2, 34, "Top-5 configurations by F1 across all methods", font_size="22", fill="#111", text_anchor="middle")
        draw_axes(handle, left, top, plot_width, plot_height)
        draw_y_grid(handle, left, top, plot_width, plot_height, [0.0, 25.0, 50.0, 75.0, 100.0], 100.0, percent_label)
        write_text(handle, 28, top + plot_height / 2, "Percent", font_size="12", fill="#333", text_anchor="middle", transform=f"rotate(-90 28 {top + plot_height / 2:.2f})")
        write_text(handle, width / 2, height - 24, "Top configurations", font_size="13", fill="#333", text_anchor="middle")

        for x_center, row in zip(x_positions, top_rows):
            start_x = x_center - group_width / 2
            for index, metric_name in enumerate(metric_names):
                value = max(0.0, min(100.0, to_float(row.get(metric_name)) * 100.0))
                bar_height = (value / 100.0) * plot_height
                x_pos = start_x + index * bar_width
                y_pos = top + plot_height - bar_height
                handle.write(
                    f'<rect x="{x_pos:.2f}" y="{y_pos:.2f}" width="{bar_width - 3:.2f}" height="{bar_height:.2f}" '
                    f'fill="{colors[metric_name]}"/>\n'
                )
                write_text(handle, x_pos + (bar_width - 3) / 2, y_pos - 8, percent_label(value), font_size="9", fill=colors[metric_name], text_anchor="middle")

            handle.write(
                f'<line x1="{x_center:.2f}" y1="{top + plot_height}" x2="{x_center:.2f}" y2="{top + plot_height + 6}" '
                'stroke="#333" stroke-width="1"/>\n'
            )

        draw_rotated_labels(handle, labels, x_positions, baseline_y)
        draw_legend(handle, [(metric_name, colors[metric_name]) for metric_name in metric_names], left, top - 22)
        handle.write("</svg>\n")


def plot_top_f1_counts(rows: List[dict]) -> None:
    top_rows = sorted(
        rows,
        key=lambda row: (
            float_or_default(row.get("f1")),
            float_or_default(row.get("recall")),
            float_or_default(row.get("precision")),
        ),
        reverse=True,
    )[:5]
    labels = [build_top_f1_label(row) for row in top_rows]
    count_names = ["TP", "FP", "FN"]
    colors = {"TP": "#2e8b57", "FP": "#d62728", "FN": "#7570b3"}

    width = 1400
    height = 760
    left = 90
    top = 70
    plot_width = width - 150
    plot_height = 410
    baseline_y = top + plot_height + 135
    slot_width = plot_width / max(len(top_rows), 1)
    group_width = min(120, slot_width * 0.75)
    bar_width = group_width / len(count_names)
    x_positions = [left + slot_width * (index + 0.5) for index in range(len(top_rows))]
    max_value = max(max(to_float(row.get(name)) for name in count_names) for row in top_rows) if top_rows else 1.0
    max_value = max(max_value, 1.0)
    y_limit = math.ceil(max_value * 1.1)
    tick_step = max(1, math.ceil(y_limit / 5))
    ticks = [float(value) for value in range(0, y_limit + 1, tick_step)]

    path = PLOTS_DIR / "top5_f1_tp_fp_fn.svg"
    with path.open("w", encoding="utf-8") as handle:
        svg_header(handle, width, height)
        write_text(handle, width / 2, 34, "Top-5 configurations by F1: TP / FP / FN counts", font_size="22", fill="#111", text_anchor="middle")
        draw_axes(handle, left, top, plot_width, plot_height)
        draw_y_grid(handle, left, top, plot_width, plot_height, ticks, float(y_limit), lambda value: str(int(value)))
        write_text(handle, 28, top + plot_height / 2, "Count", font_size="12", fill="#333", text_anchor="middle", transform=f"rotate(-90 28 {top + plot_height / 2:.2f})")
        write_text(handle, width / 2, height - 24, "Top configurations", font_size="13", fill="#333", text_anchor="middle")

        for x_center, row in zip(x_positions, top_rows):
            start_x = x_center - group_width / 2
            for index, count_name in enumerate(count_names):
                value = to_float(row.get(count_name))
                bar_height = (value / y_limit) * plot_height if y_limit else 0.0
                x_pos = start_x + index * bar_width
                y_pos = top + plot_height - bar_height
                handle.write(
                    f'<rect x="{x_pos:.2f}" y="{y_pos:.2f}" width="{bar_width - 3:.2f}" height="{bar_height:.2f}" '
                    f'fill="{colors[count_name]}"/>\n'
                )
                write_text(handle, x_pos + (bar_width - 3) / 2, y_pos - 8, str(int(value)), font_size="9", fill=colors[count_name], text_anchor="middle")

            handle.write(
                f'<line x1="{x_center:.2f}" y1="{top + plot_height}" x2="{x_center:.2f}" y2="{top + plot_height + 6}" '
                'stroke="#333" stroke-width="1"/>\n'
            )

        draw_rotated_labels(handle, labels, x_positions, baseline_y)
        draw_legend(handle, [(count_name, colors[count_name]) for count_name in count_names], left, top - 22)
        handle.write("</svg>\n")


def create_method_plots(rows: List[dict]) -> None:
    grouped: Dict[str, List[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["method"]].append(row)

    for method, method_rows in grouped.items():
        plot_method_metrics(method, method_rows)
        plot_method_confusion_counts(method, method_rows)
    plot_top_f1_overall(rows)
    plot_top_f1_counts(rows)


def load_passim_summary() -> List[dict]:
    gold_rows = build_gold_rows(ROOT / "data" / "annotations" / "annotated_psalms_for_eval_5collections.csv")
    gold_psalm = {(row["source_id"], row["psalm_ref"]) for row in gold_rows}
    gold_verse = {(row["source_id"], row["verse_ref"]) for row in gold_rows}
    gold_psalm_by_paragraph = {
        (paragraph_id_from_source_id(row["source_id"]), row["psalm_ref"]) for row in gold_rows
    }
    gold_verse_by_paragraph = {
        (paragraph_id_from_source_id(row["source_id"]), row["verse_ref"]) for row in gold_rows
    }

    summary_rows: List[dict] = []

    for path in sorted((RESULTS_DIR / "passim").glob("*.json")):
        config = detect_passim_config(path)
        params = parse_passim_params(path)
        gold = gold_verse if config["reference_level"] == "verse" else gold_psalm
        paragraph_gold = (
            gold_verse_by_paragraph if config["reference_level"] == "verse" else gold_psalm_by_paragraph
        )

        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)

        ref_by_uid: Dict[int, str] = {}
        strict_pairs = set()
        paragraph_pairs = set()

        for row in data:
            if row.get("series") == "ref_psalms":
                try:
                    ref_by_uid[int(row["uid"])] = str(row["id"]).strip()
                except (KeyError, TypeError, ValueError):
                    continue

        for row in data:
            if row.get("series") != "distinctiones":
                continue
            source_id = str(row.get("id", "")).strip()
            for src in row.get("src", []):
                try:
                    ref_id = ref_by_uid[int(src["uid"])]
                except (KeyError, TypeError, ValueError):
                    continue
                strict_pairs.add((source_id, ref_id))
                paragraph_pairs.add((paragraph_id_from_source_id(source_id), ref_id))

        for matching_scope, predicted, current_gold in [
            ("strict_source", strict_pairs, gold),
            ("paragraph_aware", paragraph_pairs, paragraph_gold),
        ]:
            metrics = calc_metrics(predicted, current_gold)
            summary_rows.append(
                {
                    "method": "passim",
                    "config_label": path.stem,
                    "experiment": config["experiment"],
                    "reference_level": config["reference_level"],
                    "source_level": config["source_level"],
                    "mode": "",
                    "threshold": "",
                    "shingle_s": "",
                    "score_label": "alignment",
                    "matching_scope": matching_scope,
                    "source_file": path.as_posix(),
                    **params,
                    **metrics,
                }
            )

    return summary_rows


def load_trace_summary() -> List[dict]:
    rows: List[dict] = []
    candidates = [RESULTS_DIR / "trace" / "trace_results_all_march.csv"]
    seen = set()

    for path in candidates:
        if not path.exists():
            continue
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                experiment = str(row.get("experiment", "")).strip()
                mode = str(row.get("mode", "")).strip()
                shingle_s = str(row.get("shingle_s", "")).strip()
                threshold = str(row.get("threshold", "")).strip()
                key = (experiment, mode, shingle_s, threshold)
                if key in seen:
                    continue
                seen.add(key)

                reference_level = "verse" if experiment.startswith("verses_") else "psalm"
                source_level = "paragraph" if experiment.endswith("_paragraphs") else "quotation"

                rows.append(
                    {
                        "method": "TRACE",
                        "config_label": f"{experiment}__{mode}__s{shingle_s}__thr{threshold}",
                        "parameter_combo": f"{mode}__s{shingle_s}__thr{threshold}",
                        "experiment": experiment,
                        "reference_level": reference_level,
                        "source_level": source_level,
                        "mode": mode,
                        "threshold": threshold,
                        "shingle_s": shingle_s,
                        "passim_n": "",
                        "passim_a": "",
                        "passim_m": "",
                        "passim_df": "",
                        "passim_g": "",
                        "score_label": "similarity_threshold",
                        "matching_scope": "exported_table",
                        "source_file": path.as_posix(),
                        "predictions": row.get("n_pred") or row.get("n_pred_rows") or "",
                        "gold_rows": "",
                        "TP": row.get("TP", ""),
                        "FP": row.get("FP", ""),
                        "FN": row.get("FN", ""),
                        "precision": row.get("precision", ""),
                        "recall": row.get("recall", ""),
                        "f1": row.get("f1", ""),
                        "accuracy": row.get("accuracy", ""),
                    }
                )

    return rows


def parse_vulgata_distance(path: Path) -> str:
    match = re.search(r"_(\d+\.\d+)\.csv$", path.name)
    return match.group(1) if match else ""


def load_vulgata_summary() -> List[dict]:
    rows: List[dict] = []

    for path in sorted((RESULTS_DIR / "vulgataspacy").glob("psalms_results_*.csv")):
        status_counts: Dict[str, int] = defaultdict(int)
        total = 0

        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                total += 1
                status_counts[str(row.get("Status", "")).strip()] += 1

        correct = status_counts["Correct"]
        multiple_correct = status_counts["Multiple (including correct one)"]
        not_identified = status_counts["Not identified"]
        recognized = total - not_identified

        precision = correct / recognized if recognized else 0.0
        recall = correct / total if total else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        accuracy = recall

        rows.append(
            {
                "method": "VulgataSpaCy",
                "config_label": path.stem,
                "parameter_combo": f"sent__thr{parse_vulgata_distance(path)}",
                "experiment": "verses_in_quotations",
                "reference_level": "verse",
                "source_level": "quotation",
                "mode": "sent",
                "threshold": parse_vulgata_distance(path),
                "shingle_s": "",
                "passim_n": "",
                "passim_a": "",
                "passim_m": "",
                "passim_df": "",
                "passim_g": "",
                "score_label": "max_distance",
                "matching_scope": "exported_table",
                "source_file": path.as_posix(),
                "predictions": recognized,
                "gold_rows": total,
                "TP": correct,
                "FP": max(recognized - correct, 0),
                "FN": max(total - correct, 0),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "accuracy": accuracy,
                "fuzzy_TP": correct + multiple_correct,
                "not_identified": not_identified,
            }
        )

    return rows


def float_or_default(value, default: float = -1.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    passim_rows = load_passim_summary()
    trace_rows = load_trace_summary()
    vulgata_rows = load_vulgata_summary()
    all_rows = passim_rows + trace_rows + vulgata_rows

    best_by_method: List[dict] = []
    grouped: Dict[str, List[dict]] = defaultdict(list)
    for row in all_rows:
        grouped[row["method"]].append(row)

    for method, rows in grouped.items():
        best = sorted(
            rows,
            key=lambda row: (
                float_or_default(row.get("f1")),
                float_or_default(row.get("recall")),
                float_or_default(row.get("precision")),
            ),
            reverse=True,
        )[0]
        best_by_method.append(best)

    write_csv(COMPARISON_DIR / "method_comparison_all_configs.csv", all_rows)
    write_csv(COMPARISON_DIR / "method_comparison_best_configs.csv", best_by_method)
    write_csv(COMPARISON_DIR / "passim_metrics.csv", passim_rows)
    write_csv(COMPARISON_DIR / "trace_metrics.csv", trace_rows)
    write_csv(COMPARISON_DIR / "vulgataspacy_metrics.csv", vulgata_rows)
    create_method_plots(all_rows)

    print(f"Wrote {len(all_rows)} rows to {COMPARISON_DIR / 'method_comparison_all_configs.csv'}")
    print(f"Wrote {len(best_by_method)} rows to {COMPARISON_DIR / 'method_comparison_best_configs.csv'}")
    print(f"Wrote {len(passim_rows)} rows to {COMPARISON_DIR / 'passim_metrics.csv'}")
    print(f"Wrote {len(trace_rows)} rows to {COMPARISON_DIR / 'trace_metrics.csv'}")
    print(f"Wrote {len(vulgata_rows)} rows to {COMPARISON_DIR / 'vulgataspacy_metrics.csv'}")
    print(f"Wrote method plots to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
