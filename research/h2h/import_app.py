"""Explicit CSV/TSV/XLSX column mapping to main-video event sidecars.

No column/value guessing. XLSX uses only the standard library, reads cached cell
values, and rejects formulas without a cached value. Legacy XLS is unsupported.
"""
from __future__ import annotations
import argparse
import csv
import io
import json
import math
from pathlib import Path
import re
import zipfile
import xml.etree.ElementTree as ET
try:
    from .common import dump, validate
except ImportError:
    from common import dump, validate


def xlsx_rows(path: Path, sheet_name: str | None):
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        if sum(info.file_size for info in z.infolist()) > 20_000_000:
            raise ValueError("XLSX uncompressed size exceeds 20 MB limit")
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            shared = ["".join(e.itertext()) for e in root.findall("s:si", ns)]
        book = ET.fromstring(z.read("xl/workbook.xml"))
        sheets = book.findall("s:sheets/s:sheet", ns)
        if sheet_name is None and len(sheets) != 1:
            raise ValueError("multiple worksheets: mapping requires sheet name")
        sheet = next((s for s in sheets if sheet_name is None or s.get("name") == sheet_name), None)
        if sheet is None:
            raise ValueError("mapped sheet not found")
        rid = sheet.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        target = next(r.get("Target") for r in rels if r.get("Id") == rid)
        target = target.lstrip("/") if target.startswith("/") else "xl/" + target
        if ".." in target.split("/"):
            raise ValueError("unsupported worksheet relationship")
        root = ET.fromstring(z.read(target))
        for row in root.findall("s:sheetData/s:row", ns):
            cells = {}
            for cell in row.findall("s:c", ns):
                ref = cell.get("r", "")
                letters = re.match(r"[A-Z]+", ref)
                if not letters:
                    raise ValueError("cell reference missing")
                col = 0
                for char in letters.group():
                    col = col*26 + ord(char)-64
                value = cell.find("s:v", ns)
                text = value.text if value is not None else None
                if cell.find("s:f", ns) is not None and text is None:
                    raise ValueError("formula lacks cached value; export CSV or recalculate workbook")
                if cell.get("t") == "s":
                    text = shared[int(text)]
                elif cell.get("t") == "inlineStr":
                    text = "".join(cell.find("s:is", ns).itertext())
                cells[col-1] = text or ""
            if cells:
                yield [cells.get(i, "") for i in range(max(cells)+1)]


def read_rows(path: Path, mapping):
    if path.suffix.lower() == ".xlsx":
        rows = iter(xlsx_rows(path, mapping.get("sheet")))
    elif path.suffix.lower() in (".csv", ".tsv", ".txt"):
        delimiter = mapping.get("delimiter")
        if not isinstance(delimiter, str) or len(delimiter) != 1:
            raise ValueError("mapping delimiter must be explicit (e.g. comma or tab)")
        rows = iter(csv.reader(io.StringIO(path.read_text(encoding=mapping.get("encoding", "utf-8-sig"))), delimiter=delimiter))
    else:
        raise ValueError("supported inputs: CSV, TSV, TXT or XLSX (not legacy XLS)")
    header = next(rows, None)
    if not header or len(set(header)) != len(header) or any(not h for h in header):
        raise ValueError("header must contain unique nonempty column names")
    result = []
    for row in rows:
        if not any(row):
            continue
        if len(row) > len(header):
            raise ValueError("row has more cells than header")
        result.append(dict(zip(header, row + [""]*(len(header)-len(row)))))
    return header, result


def convert(path: Path, mapping: dict) -> dict:
    allowed_options = {"fps", "video", "delimiter", "encoding", "sheet", "columns", "constants",
                       "required_fields", "value_maps", "time_offset_seconds", "frame_origin",
                       "speed_to_kmh", "tags_separator"}
    if set(mapping) - allowed_options:
        raise ValueError(f"unknown mapping options: {sorted(set(mapping)-allowed_options)}")
    if mapping.get("frame_origin", 0) not in (0, 1):
        raise ValueError("frame_origin must be 0 or 1")
    for option in ("time_offset_seconds", "speed_to_kmh"):
        value = mapping.get(option, 1 if option == "speed_to_kmh" else 0)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            raise ValueError(f"{option} must be a finite number")
        if option == "speed_to_kmh" and value <= 0:
            raise ValueError("speed_to_kmh must be positive")
    fps = mapping.get("fps")
    if not isinstance(fps, (int, float)) or isinstance(fps, bool) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("mapping requires finite positive fps")
    columns, constants = mapping.get("columns", {}), mapping.get("constants", {})
    allowed = {"frame", "time_seconds", "label", "player", "stroke", "call", "distance_band", "line", "rally_id", "tags", "speed_kmh"}
    if set(columns) - allowed or set(constants) - allowed:
        raise ValueError("unknown mapped field")
    if set(columns) & set(constants):
        raise ValueError("field cannot be both a column and a constant")
    supplied = set(columns) | set(constants)
    required = set(mapping.get("required_fields", ["label", "stroke", "call"])) | {"label"}
    if required - supplied:
        raise ValueError(f"unmapped required columns: {sorted(required-supplied)}")
    if ("frame" in supplied) == ("time_seconds" in supplied):
        raise ValueError("map exactly one of frame or time_seconds")
    header, rows = read_rows(path, mapping)
    if any(column not in header for column in columns.values()):
        raise ValueError(f"mapped source column absent; available={header}")
    events = []
    value_maps = mapping.get("value_maps", {})
    enums = {"label", "player", "stroke", "call", "distance_band", "line"}
    for number, row in enumerate(rows, 2):
        e = dict(constants)
        e.update({key: row[column] for key, column in columns.items()})
        for key in list(e):
            if e[key] == "":
                e.pop(key)
                continue
            if key in value_maps:
                if str(e[key]) not in value_maps[key]:
                    raise ValueError(f"row {number}: unmapped {key} value {e[key]!r}")
                e[key] = value_maps[key][str(e[key])]
            elif key in enums:
                raise ValueError(f"row {number}: explicit value_maps.{key} required, even for identity mapping")
        if not e.get("label"):
            raise ValueError(f"row {number}: empty label")
        for key in required:
            # Stroke/call are conditionally required for their applicable class.
            applicable = (key != "stroke" or e["label"] == "H") and (key != "call" or e["label"] == "B")
            if applicable and e.get(key) in (None, ""):
                raise ValueError(f"row {number}: empty required {key}")
        try:
            offset = float(mapping.get("time_offset_seconds", 0))
            if "time_seconds" in supplied:
                seconds = float(e.pop("time_seconds")) + offset
                frame = round(seconds*fps)
            else:
                raw = float(e["frame"])
                if not raw.is_integer():
                    raise ValueError("frame must be integral")
                frame = int(raw) - int(mapping.get("frame_origin", 0)) + round(offset*fps)
            e["frame"] = frame
            if "speed_kmh" in e:
                e["speed_kmh"] = float(e["speed_kmh"])*float(mapping.get("speed_to_kmh", 1))
            if "tags" in e and isinstance(e["tags"], str):
                if "tags_separator" not in mapping:
                    raise ValueError("tags_separator required")
                e["tags"] = [t.strip() for t in e["tags"].split(mapping["tags_separator"]) if t.strip()]
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"row {number}: {exc}") from exc
        e["id"] = f"import-{number-1}"
        events.append(e)
    return validate({"video": mapping.get("video", ""), "fps": fps, "frame_offset": 0,
                     "policy_version": 1, "events": events,
                     "import_provenance": {"source": path.name, "mapping": mapping}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        dump(args.output, convert(args.table, json.loads(args.mapping.read_text())))
    except (ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
