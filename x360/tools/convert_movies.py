"""Converts the game's WMV movies, from your own copy of the game, for the Xbox 360's native player (game/movie.cpp).

  python x360/tools/convert_movies.py <ffmpeg> <game movie dir> <output dir> [name ...]

Each .brm holds a header, then for each frame its sound (16 bit stereo, the console's byte order) and its picture
(DXT1, which the GPU reads as it is, so no CPU goes to decoding). The files hold the game's content: never share them.
"""
import os
import struct
import subprocess
import sys

import numpy as np

W, H = 640, 480
FRAME_BYTES = W * H // 2
RATE = 44100


def encode_dxt1(rgb):
    """rgb: H x W x 3 uint8. Colours along each block's main axis, four colour mode."""
    blocks = rgb.reshape(H // 4, 4, W // 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 3).astype(np.float32)
    mean = blocks.mean(axis=1, keepdims=True)
    d = blocks - mean
    cov = np.einsum('nij,nik->njk', d, d)
    axis = np.tile(np.array([0.577, 0.577, 0.577], dtype=np.float32), (len(blocks), 1))
    for _ in range(3):
        axis = np.einsum('njk,nk->nj', cov, axis)
        axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-6)
        axis[np.abs(axis).sum(axis=1) < 1e-3] = 0.577
    t = np.einsum('nij,nj->ni', d, axis)
    lo = mean[:, 0] + axis * t.min(axis=1, keepdims=True)
    hi = mean[:, 0] + axis * t.max(axis=1, keepdims=True)

    def to565(c):
        c = np.clip(np.rint(c), 0, 255).astype(np.int32)
        return ((c[:, 0] >> 3) << 11) | ((c[:, 1] >> 2) << 5) | (c[:, 2] >> 3)

    c0, c1 = to565(hi), to565(lo)
    swap = c0 < c1
    c0, c1 = np.where(swap, c1, c0), np.where(swap, c0, c1)
    same = c0 == c1
    c0 = np.where(same & (c0 < 0xFFFF), c0 + 1, c0)  # c0 > c1 keeps the four colour mode
    c1 = np.where(same & (c0 == 0xFFFF) & (c1 == 0xFFFF), 0xFFFE, c1)

    def expand(c):
        r, g, b = (c >> 11) & 31, (c >> 5) & 63, c & 31
        return np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)], axis=1).astype(np.float32)

    p0, p1 = expand(c0), expand(c1)
    palette = np.stack([p0, p1, (2 * p0 + p1) / 3, (p0 + 2 * p1) / 3], axis=1)
    err = ((blocks[:, :, None, :] - palette[:, None, :, :]) ** 2).sum(axis=3)
    idx = err.argmin(axis=2).astype(np.uint32)
    bits = (idx << (2 * np.arange(16, dtype=np.uint32))).sum(axis=1).astype(np.uint32)
    out = np.zeros(len(blocks), dtype=[('c0', '<u2'), ('c1', '<u2'), ('i', '<u4')])
    out['c0'], out['c1'], out['i'] = c0, c1, bits
    return out.tobytes()


def decode_dxt1(data):
    """For checking the result."""
    b = np.frombuffer(data, dtype=[('c0', '<u2'), ('c1', '<u2'), ('i', '<u4')])

    def expand(c):
        c = c.astype(np.int32)
        r, g, b2 = (c >> 11) & 31, (c >> 5) & 63, c & 31
        return np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b2 << 3) | (b2 >> 2)], axis=1).astype(np.float32)

    p0, p1 = expand(b['c0']), expand(b['c1'])
    pal = np.stack([p0, p1, (2 * p0 + p1) / 3, (p0 + 2 * p1) / 3], axis=1)
    idx = (b['i'][:, None] >> (2 * np.arange(16, dtype=np.uint32))) & 3
    px = pal[np.arange(len(b))[:, None], idx]
    return px.reshape(H // 4, W // 4, 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(H, W, 3).astype(np.uint8)


def convert(ffmpeg, src, dst):
    probe = subprocess.run([ffmpeg, '-hide_banner', '-i', src], capture_output=True, text=True).stderr
    fps = 30000 / 1001 if '29.97 fps' in probe else 30.0
    audio = subprocess.run([ffmpeg, '-loglevel', 'error', '-i', src, '-vn', '-ac', '2', '-ar', str(RATE), '-f', 's16be', '-'],
                           capture_output=True).stdout
    per_frame = int(round(RATE / fps)) * 4
    video = subprocess.Popen([ffmpeg, '-loglevel', 'error', '-i', src, '-an', '-vf', 'scale=%d:%d' % (W, H), '-f', 'rawvideo',
                              '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
    tmp = dst + '.tmp'
    frames = 0
    with open(tmp, 'wb') as f:
        f.write(b'\0' * 64)
        while True:
            raw = video.stdout.read(W * H * 3)
            if len(raw) < W * H * 3:
                break
            piece = audio[frames * per_frame:(frames + 1) * per_frame]
            f.write(piece + b'\0' * (per_frame - len(piece)))
            f.write(encode_dxt1(np.frombuffer(raw, dtype=np.uint8).reshape(H, W, 3)))
            frames += 1
        f.seek(0)
        # big endian, as the console reads it
        f.write(struct.pack('>4s7I', b'BRM1', W, H, frames, int(round(fps * 1000)), RATE, per_frame, FRAME_BYTES))
    video.wait()
    os.replace(tmp, dst)
    print('%s: %d frames, %.1f s, %.0f MB' % (os.path.basename(dst), frames, frames / fps, os.path.getsize(dst) / 1e6))


def main():
    ffmpeg, src_dir, out_dir = sys.argv[1:4]
    names = sys.argv[4:] or [n for n in os.listdir(src_dir) if n.lower().endswith('.wmv')]
    os.makedirs(out_dir, exist_ok=True)
    for n in names:
        n = n if n.lower().endswith('.wmv') else n + '.wmv'
        convert(ffmpeg, os.path.join(src_dir, n), os.path.join(out_dir, os.path.splitext(n)[0].lower() + '.brm'))


if __name__ == '__main__':
    main()
