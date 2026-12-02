"""Create an explicit local format fixture from synthetic geometry only."""

import argparse
import json
from pathlib import Path
import struct
import zlib


WIDTH, HEIGHT = 512, 384


def project(point):
    x, y, z = point
    return (256 + 0.32 * (x - 400 - y), 245 + 0.16 * (x - 400 + y) - 0.45 * z)


def fill_polygon(pixels, vertices, color):
    low = max(0, int(min(point[1] for point in vertices)))
    high = min(HEIGHT - 1, int(max(point[1] for point in vertices)) + 1)
    for y in range(low, high + 1):
        scan = y + 0.5
        intersections = []
        for a, b in zip(vertices, vertices[1:] + vertices[:1]):
            if (a[1] <= scan < b[1]) or (b[1] <= scan < a[1]):
                intersections.append(a[0] + (scan - a[1]) * (b[0] - a[0]) / (b[1] - a[1]))
        intersections.sort()
        for left, right in zip(intersections[::2], intersections[1::2]):
            for x in range(max(0, int(left)), min(WIDTH - 1, int(right)) + 1):
                offset = (y * WIDTH + x) * 3
                pixels[offset:offset + 3] = bytes(color)


def synthetic_png(objects):
    pixels = bytearray(bytes((240, 243, 246)) * WIDTH * HEIGHT)
    ordered = [obj for obj in objects if obj["id"] == "ground"]
    ordered += sorted((obj for obj in objects if obj["id"] != "ground"), key=lambda item: sum(item["center_cm"][:2]), reverse=True)
    for obj in ordered:
        cx, cy, cz = obj["center_cm"]
        sx, sy, sz = obj["size_cm"]
        x0, x1 = cx - sx / 2, cx + sx / 2
        y0, y1 = cy - sy / 2, cy + sy / 2
        z0, z1 = cz - sz / 2, cz + sz / 2
        shades = ((119, 146, 171), (154, 181, 205), (183, 205, 224)) if obj["id"] != "ground" else ((134, 142, 146), (162, 170, 173), (194, 201, 204))
        faces = [
            ([(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)], shades[0]),
            ([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], shades[1]),
            ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], shades[2]),
        ]
        for face, color in faces:
            fill_polygon(pixels, [project(point) for point in face], color)
    raw = b"".join(b"\x00" + pixels[y * WIDTH * 3:(y + 1) * WIDTH * 3] for y in range(HEIGHT))

    def chunk(kind, payload):
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)

    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", WIDTH, HEIGHT, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--accept-synthetic", action="store_true", help="Mark this known synthetic fixture accepted for export validation only")
    args = parser.parse_args()
    output = args.output_root.resolve()
    if output.exists():
        raise SystemExit("Choose a new output directory; existing output is never overwritten")
    sample = json.loads(Path(__file__).with_name("synthetic_platform.sample.json").read_text(encoding="utf-8"))
    if args.accept_synthetic:
        sample["review"] = "accepted"
    (output / "images").mkdir(parents=True)
    (output / "samples").mkdir()
    (output / sample["image_ref"]).write_bytes(synthetic_png(sample["plan"]["scene"]["objects"]))
    (output / "samples" / "synthetic_platform.json").write_text(json.dumps(sample, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {"manifest_version": 1, "batch_id": "synthetic-format-example", "source_kind": "synthetic", "image_count": 1,
                "sample_count": 1, "split_counts": {"train": 0, "validation": 1, "test": 0},
                "license": "Project-created synthetic fixture; permitted for copying, modification and format validation",
                "privacy_review": "Contains only generated primitive geometry", "training_completed": False}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Created one local synthetic image/sample fixture; review=" + sample["review"])


if __name__ == "__main__":
    main()
