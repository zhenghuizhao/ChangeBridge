"""Render caption + geometry JSON as coloured scribbles and caption sidecars.

This does not infer geometry from natural language. At least one geometry field
is required; an explicit empty objects list represents a genuine empty scene.
As in the original converter, each point with both coordinates in [0, 1] is
scaled by image size; other points are interpreted as pixel coordinates.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def _positive(value, name):
    # Positive
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(name + ' must be a positive integer')


def _points(values, width, height):
    # Points
    pts = []
    for pair in values:
        if not isinstance(pair, (list, tuple)) or len(pair) < 2:
            raise ValueError('Geometry points must contain x and y coordinates')
        x, y = float(pair[0]), float(pair[1])
        if not np.isfinite([x, y]).all():
            raise ValueError('Geometry coordinates must be finite')
        # Preserve the original per-point normalized/pixel coordinate convention.
        if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
            x, y = x * width, y * height
        if max(abs(x), abs(y)) > np.iinfo(np.int32).max:
            raise ValueError('Geometry coordinates exceed the supported integer range')
        pts.append([int(round(x)), int(round(y))])
    return np.asarray(pts, dtype=np.int32).reshape(-1, 1, 2)


def _instance_color(index, category):
    """Deterministic building colours; reserve cyan for roads (OpenCV BGR)."""
    if category == 'road':
        return (255, 255, 0)
    hue = (index * 27) % 180
    hsv = np.uint8([[[hue, 230, 255]]])
    color = tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])
    blue, green, red = color
    if red < 80 and green > 170 and blue > 170:
        # Only alter colours that the layout converter would classify as roads.
        # Offset by a non-multiple of 9 to avoid the original building hue slots.
        hsv[0, 0, 0] = (hue + 46) % 180
        color = tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])
    return color


def _objects(item, field):
    # Objects
    if field not in item:
        return []
    group = item[field]
    if not isinstance(group, dict) or not isinstance(group.get('objects'), list):
        raise ValueError(field + ' must contain an objects list (possibly empty)')
    if not all(isinstance(obj, dict) for obj in group['objects']):
        raise ValueError(field + '.objects must contain JSON objects')
    return group['objects']


def render(item, size=256, line_width=2):
    # Render
    _positive(size, 'size')
    _positive(line_width, 'line_width')
    if not isinstance(item, dict):
        raise ValueError('Each record must be a JSON object')
    if not any(field in item for field in ('instances_buildings', 'roads_lines')):
        raise ValueError('Caption-only input has no geometry; supply instances_buildings or roads_lines')
    buildings, roads = _objects(item, 'instances_buildings'), _objects(item, 'roads_lines')
    canvas = np.full((size, size, 3), 255, dtype=np.uint8)
    for index, obj in enumerate(buildings):
        pts = _points(obj.get('corners_xy', obj.get('points', [])), size, size)
        if len(pts) < 3:
            raise ValueError('Each building requires at least three corners/points')
        cv2.polylines(canvas, [pts], True, _instance_color(index, 'building'), line_width)
    for index, obj in enumerate(roads):
        pts = _points(obj.get('polyline', obj.get('points', [])), size, size)
        if len(pts) < 2:
            raise ValueError('Each road requires at least two polyline/points coordinates')
        cv2.polylines(canvas, [pts], False, _instance_color(index, 'road'), line_width)
    if (buildings or roads) and np.all(canvas == 255):
        raise ValueError('No supplied geometry intersects the output image')
    return canvas


def caption(item):
    # Caption
    sentences = item.get('sentences', [])
    values = [str(s.get('raw', '')).strip() for s in sentences if isinstance(s, dict)]
    return ' '.join(v for v in values if v)


def main(argv=None):
    # Command-line entry point
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', required=True, help='Caption + geometry JSON, images list or top-level list')
    parser.add_argument('--out', required=True, help='Output scribble directory')
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--line-width', type=int, default=2)
    parser.add_argument('--overwrite', action='store_true', help='Replace existing PNG and caption files')
    args = parser.parse_args(argv)
    try:
        _positive(args.size, 'size')
        _positive(args.line_width, 'line_width')
        data = json.loads(Path(args.json).read_text(encoding='utf-8'))
        records = data.get('images') if isinstance(data, dict) else data
        if not isinstance(records, list) or not records:
            raise ValueError('Input must contain a nonempty images list or top-level record list')
        names = []
        out = Path(args.out)
        for item in records:
            if not isinstance(item, dict):
                raise ValueError('Each record must be a JSON object')
            filename = item.get('filename', item.get('file_name'))
            if not isinstance(filename, str) or not filename.strip():
                raise ValueError('Each record requires filename or file_name')
            name = Path(filename.replace('\\', '/')).stem
            if name in ('', '.', '..') or name in names:
                raise ValueError('Invalid or duplicate output filename stem: ' + name)
            for suffix in ('.png', '.txt'):
                if (out / (name + suffix)).exists() and not args.overwrite:
                    raise ValueError('Output exists; use --overwrite: ' + name + suffix)
            names.append(name)
        out.mkdir(parents=True, exist_ok=True)
        for name, item in zip(names, records):
            image = render(item, args.size, args.line_width)
            if not cv2.imwrite(str(out / (name + '.png')), image):
                raise OSError('Could not write scribble: ' + name)
            (out / (name + '.txt')).write_text(caption(item), encoding='utf-8')
    except (OSError, ValueError, TypeError, cv2.error) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
