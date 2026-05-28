#!/usr/bin/env python3
"""Convert an Excel/CSV cut-time table into split_lerobot_episodes.py plan JSON.

Expected columns in the current template:

task_id, episode, cut_time_1, cut_time_2, cut_time_3, cut_time_4

More cut_time columns can be added if an episode needs more cuts. The task_id
column is used to select special prompt logic for T2/T3, and older tables without
task_id are still supported.

Each cut_time value is interpreted as seconds. Empty cut_time cells are ignored.
For T3 screw tasks, tagged values such as 13-l or 24-s are supported: the part
before "-" is the cut time, and the part after "-" is the screw type
(l/long or s/short). Multiple values can also be placed in one cell using comma,
semicolon, Chinese comma, or a newline.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import zipfile
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET


XLSX_NS = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
BEARING_TASK_IDS = {"T2-1", "T2-2"}
SCREW_TASK_IDS = {"T3-1", "T3-2"}


def column_name_to_index(cell_ref: str) -> int:
    match = re.match(r"([A-Z]+)", cell_ref.upper())
    if not match:
        raise ValueError(f"Invalid Excel cell reference: {cell_ref!r}")
    index = 0
    for char in match.group(1):
        index = index * 26 + (ord(char) - ord("A") + 1)
    return index - 1


def normalize_header(value: str) -> str:
    return value.strip().lower().replace(" ", "_")


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample)
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(f, dialect=dialect)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no header row.")
        fieldnames = [normalize_header(name) for name in reader.fieldnames]
        rows = []
        for raw_row in reader:
            rows.append({fieldnames[i]: (raw_row.get(reader.fieldnames[i]) or "") for i in range(len(fieldnames))})
        return rows


def read_xlsx_shared_strings(archive: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in archive.namelist():
        return []
    root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
    strings = []
    for si in root.findall("main:si", XLSX_NS):
        parts = []
        for text_node in si.findall(".//main:t", XLSX_NS):
            parts.append(text_node.text or "")
        strings.append("".join(parts))
    return strings


def cell_text(cell: ET.Element, shared_strings: list[str]) -> str:
    cell_type = cell.attrib.get("t")
    if cell_type == "inlineStr":
        parts = [node.text or "" for node in cell.findall(".//main:t", XLSX_NS)]
        return "".join(parts).strip()

    value_node = cell.find("main:v", XLSX_NS)
    if value_node is None or value_node.text is None:
        return ""

    raw_value = value_node.text.strip()
    if cell_type == "s":
        return shared_strings[int(raw_value)].strip()
    if cell_type == "b":
        return "TRUE" if raw_value == "1" else "FALSE"
    return raw_value


def read_xlsx_rows(path: Path, sheet: str | None = None) -> list[dict[str, str]]:
    with zipfile.ZipFile(path) as archive:
        shared_strings = read_xlsx_shared_strings(archive)
        sheet_path = sheet if sheet else "xl/worksheets/sheet1.xml"
        if sheet_path not in archive.namelist():
            raise ValueError(f"{path} does not contain {sheet_path}. Use the first worksheet or pass its XML path.")
        root = ET.fromstring(archive.read(sheet_path))

    table_rows: list[list[str]] = []
    for row_node in root.findall(".//main:sheetData/main:row", XLSX_NS):
        row_values: list[str] = []
        for cell in row_node.findall("main:c", XLSX_NS):
            ref = cell.attrib.get("r", "")
            col_index = column_name_to_index(ref) if ref else len(row_values)
            while len(row_values) <= col_index:
                row_values.append("")
            row_values[col_index] = cell_text(cell, shared_strings)
        if any(value.strip() for value in row_values):
            table_rows.append(row_values)

    if not table_rows:
        return []

    headers = [normalize_header(value) for value in table_rows[0]]
    rows = []
    for raw_row in table_rows[1:]:
        row = {}
        for index, header in enumerate(headers):
            if header:
                row[header] = raw_row[index] if index < len(raw_row) else ""
        rows.append(row)
    return rows


def parse_episode(value: str) -> str:
    text = str(value).strip()
    if not text:
        raise ValueError("Episode cell is empty.")
    if re.fullmatch(r"episode_\d{6}", text):
        return text
    if re.fullmatch(r"\d+(?:\.0+)?", text):
        return f"episode_{int(float(text)):06d}"
    match = re.fullmatch(r"episode_(\d+)(?:\.(?:mp4|parquet))?", text)
    if match:
        return f"episode_{int(match.group(1)):06d}"
    raise ValueError(f"Invalid episode value: {value!r}")


def parse_duration_seconds(value: Any) -> float:
    text = str(value).strip()
    if ":" in text:
        parts = [float(part) for part in text.split(":")]
        if len(parts) == 2:
            minutes, seconds = parts
            return minutes * 60.0 + seconds
        if len(parts) == 3:
            hours, minutes, seconds = parts
            return hours * 3600.0 + minutes * 60.0 + seconds
        raise ValueError(f"Invalid time value: {value!r}")
    return float(text)


def normalize_cut_label(label: str) -> str:
    text = label.strip().lower()
    normalized = re.sub(r"[\s_-]+", "_", text)
    aliases = {
        "l": "l",
        "long": "l",
        "long_screw": "l",
        "longscrew": "l",
        "s": "s",
        "short": "s",
        "short_screw": "s",
        "shortscrew": "s",
    }
    if normalized not in aliases:
        raise ValueError(f"Cut label {label!r} is not supported. Use l/long or s/short.")
    return aliases[normalized]


def parse_cut_marker(value: Any) -> tuple[float, str | None] | None:
    text = str(value).strip()
    if not text:
        return None
    match = re.fullmatch(r"(.+?)\s*[-_]\s*([A-Za-z][A-Za-z_\-\s]*)", text)
    if match:
        raw_time, raw_label = match.groups()
        return parse_duration_seconds(raw_time), normalize_cut_label(raw_label)
    return parse_duration_seconds(text), None


def parse_cut_cell(value: Any) -> list[tuple[float, str | None]]:
    text = str(value).strip()
    if not text:
        return []
    parts = [part.strip() for part in re.split(r"[,，;；\n]+", text) if part.strip()]
    cuts = []
    for part in parts:
        parsed = parse_cut_marker(part)
        if parsed is not None:
            cuts.append(parsed)
    return cuts


def cut_columns(row: dict[str, str]) -> list[str]:
    columns = []
    for key in row:
        normalized = normalize_header(key)
        if normalized.startswith("cut_time") or normalized.startswith("cut_sec") or normalized.startswith("cut"):
            columns.append(key)
    return sorted(columns, key=lambda name: (len(name), name))


def rows_to_plan(rows: list[dict[str, str]], copy_unspecified: bool, tasks: str) -> dict[str, Any]:
    episodes: dict[str, dict[str, Any]] = {}
    skipped_without_cuts = 0
    current_task_id = ""
    for row_number, row in enumerate(rows, start=2):
        row = {normalize_header(key): value for key, value in row.items()}
        raw_task_id = str(row.get("task_id") or row.get("task") or "").strip()
        if raw_task_id:
            current_task_id = raw_task_id

        episode_value = row.get("episode") or row.get("episode_index") or row.get("episode_id")
        if not episode_value or not str(episode_value).strip():
            continue
        episode = parse_episode(episode_value)
        task_id = raw_task_id or current_task_id
        normalized_task_id = task_id.upper()

        cuts = []
        cut_labels = []
        for column in cut_columns(row):
            for cut, cut_label in parse_cut_cell(row[column]):
                if cut < 0:
                    raise ValueError(f"Row {row_number} has a negative cut time: {cut}")
                cuts.append(cut)
                cut_labels.append(cut_label)

        if not cuts:
            skipped_without_cuts += 1
            continue
        if any(cuts[i] >= cuts[i + 1] for i in range(len(cuts) - 1)):
            raise ValueError(f"Row {row_number} cut times must be strictly increasing: {cuts}")
        if any(label is not None for label in cut_labels) and any(label is None for label in cut_labels):
            raise ValueError(
                f"Row {row_number} mixes tagged and untagged cut times. "
                "Use tags on every cut for T3 screw tasks, or no tags for normal cuts."
            )

        episode_plan: dict[str, Any] = {"cut_times_sec": cuts, "tasks": tasks}
        if task_id:
            episode_plan["task_id"] = task_id
        if normalized_task_id in BEARING_TASK_IDS:
            episode_plan["task_strategy"] = "bearing_grasp_place"
        if any(label is not None for label in cut_labels):
            episode_plan["cut_labels"] = [str(label) for label in cut_labels]
            if normalized_task_id in SCREW_TASK_IDS:
                episode_plan["task_strategy"] = "screw_markers"

        episodes[episode] = episode_plan

    return {"copy_unspecified": copy_unspecified, "episodes": episodes, "_skipped_without_cuts": skipped_without_cuts}


def read_table(path: Path, sheet: str | None = None) -> list[dict[str, str]]:
    suffix = path.suffix.lower()
    with path.open("rb") as f:
        signature = f.read(4)
    if signature.startswith(b"PK\x03\x04"):
        return read_xlsx_rows(path, sheet=sheet)
    if suffix in {".csv", ".tsv"}:
        return read_csv_rows(path)
    if suffix == ".xlsx":
        return read_xlsx_rows(path, sheet=sheet)
    raise ValueError(f"Unsupported table type {suffix!r}. Use .csv, .tsv, or .xlsx.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True, help="Input .csv/.tsv/.xlsx table.")
    parser.add_argument("--output", type=Path, required=True, help="Output plan.json path.")
    parser.add_argument("--sheet", default=None, help="Advanced: worksheet XML path inside .xlsx.")
    parser.add_argument(
        "--copy-unspecified",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether split_lerobot_episodes.py should copy episodes not listed in the table.",
    )
    parser.add_argument(
        "--tasks",
        default="auto",
        choices=["auto", "sentences", "bearing_grasp_place", "screw_markers"],
        help="Default task assignment mode for split segments.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_table(args.table, sheet=args.sheet)
    plan = rows_to_plan(rows, copy_unspecified=args.copy_unspecified, tasks=args.tasks)
    skipped_without_cuts = plan.pop("_skipped_without_cuts")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(
        f"Wrote {len(plan['episodes'])} episode split plan(s) to {args.output} "
        f"({skipped_without_cuts} row(s) had no cut times and were left unspecified)."
    )


if __name__ == "__main__":
    main()
