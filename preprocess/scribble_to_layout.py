"""Convert coloured cond scribbles to black/white/grey LEVIR-MCI layouts.

Cyan strokes become grey dilated roads, other saturated coloured contours
become filled white objects, and the remaining background is black.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def _validate_width(road_width):
    # Validate width
    if isinstance(road_width, bool) or not isinstance(road_width, (int, np.integer)) or road_width <= 0:
        raise ValueError('road_width must be a positive integer')


def convert(src, dst, road_width=13):
    # Convert
    _validate_width(road_width)
    if Path(src).resolve() == Path(dst).resolve():
        raise ValueError('Scribble input and layout output must be different files')
    with Image.open(src) as image:
        rgb = np.asarray(image.convert('RGB'))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    coloured = (hsv[..., 1] > 100) & (hsv[..., 2] > 80)
    road = coloured & (rgb[..., 0] < 80) & (rgb[..., 1] > 170) & (rgb[..., 2] > 170)
    out = np.zeros(rgb.shape, dtype=np.uint8)
    if road.any():
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (road_width, road_width))
        out[cv2.dilate(road.astype(np.uint8), kernel) > 0] = (128, 128, 128)
    objects = (coloured & ~road).astype(np.uint8)
    contours, _ = cv2.findContours(objects, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 255, 255), thickness=cv2.FILLED)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out, mode='RGB').save(dst)


def main(argv=None):
    # Command-line entry point
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='Directory of PNG/JPEG/BMP scribbles')
    parser.add_argument('--output', required=True, help='Separate output layout directory')
    parser.add_argument('--road-width', type=int, default=13)
    parser.add_argument('--overwrite', action='store_true', help='Replace existing layout files')
    args = parser.parse_args(argv)
    try:
        _validate_width(args.road_width)
        source, target = Path(args.input), Path(args.output)
        if not source.is_dir():
            raise ValueError('--input must be an existing directory')
        if source.resolve() == target.resolve():
            raise ValueError('Input and output directories must be different')
        images = [p for p in sorted(source.iterdir()) if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp'}]
        if not images:
            raise ValueError('Input directory contains no supported images')
        if len({p.stem for p in images}) != len(images):
            raise ValueError('Input images have duplicate filename stems')
        for src in images:
            dst = target / (src.stem + '.png')
            if dst.exists() and not args.overwrite:
                raise ValueError('Output exists; use --overwrite: ' + dst.name)
        for src in images:
            convert(src, target / (src.stem + '.png'), args.road_width)
    except (OSError, ValueError, cv2.error) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
