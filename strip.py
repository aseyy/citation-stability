"""Render the decision strips: one row per unstable pair, colored by the winning assignment.

Input: results/strips.json (robustness.py) and results/strips-embedding.json (embedding.py).
Each entry is [winner just after w=0, reversal points...]. Output: figures/strip-*.png
plus figures/strip-counts.tex for the axis limits.
"""
import json
from math import ceil
from pathlib import Path
import struct
import zlib

BASE = Path(__file__).resolve().parent
SEA, RUST = (0x00, 0x75, 0x70), (0xAE, 0x43, 0x0B)
COLUMNS, ROWS = 240, 320
MACRO = dict(tf='TF', tfidf='IDF', embedding='Emb')


def png(path, pixels):
    """Write 8-bit RGB rows with the standard library only."""
    height, width = len(pixels), len(pixels[0])
    raw = b''.join(b'\0' + bytes(c for px in row for c in px) for row in pixels)
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    path.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
                     + chunk(b'IDAT', zlib.compress(raw, 9)) + chunk(b'IEND', b''))


def winner(entry, w):
    start, *roots = entry
    return start * (-1) ** sum(r < w for r in roots)


def render(entries, per_row):
    # Pairs that start with the recorded assignment first, each group ordered by its first reversal.
    entries = sorted(entries, key=lambda e: (-e[0], e[1]))
    pixels = []
    for top in range(0, len(entries), per_row):
        block = entries[top:top + per_row]
        row = []
        for j in range(COLUMNS):
            w = (j + .5) / COLUMNS
            f = sum(winner(e, w) > 0 for e in block) / len(block)
            row.append(tuple(round(f*a + (1-f)*b) for a, b in zip(SEA, RUST)))
        pixels.append(row)
    return pixels[::-1]  # PNG rows run top to bottom; the plot's first pair sits at the bottom


def run():
    data = json.loads((BASE / 'results/strips.json').read_text())
    data['embedding'] = json.loads((BASE / 'results/strips-embedding.json').read_text())
    per_row = ceil(max(map(len, data.values())) / ROWS)
    macros = []
    for name, entries in data.items():
        png(BASE / f'figures/strip-{name}.png', render(entries, per_row))
        # The image covers whole blocks, so its top edge is a multiple of per_row.
        macros.append(f'\\def\\pairs{MACRO[name]}{{{len(entries):,}}}')
        macros.append(f'\\def\\strip{MACRO[name]}'
                      f'{{{ceil(len(entries)/per_row)*per_row}}}% {len(entries)} pairs')
    (BASE / 'figures/strip-counts.tex').write_text('\n'.join(macros) + '\n')
    print('\n'.join(macros))


if __name__ == '__main__':
    run()
