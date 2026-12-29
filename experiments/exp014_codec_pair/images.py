"""One rollout of recorded physics, two losslessly stored versions of its pixels."""
from fractions import Fraction
from pathlib import Path
import hashlib
import io
import json
import os
import tempfile
import zipfile

import numpy as np

from . import require, CAMERAS
from .plan import fingerprint

RATE = 20
X264 = {'crf': '23', 'preset': 'medium',
        'x264-params': 'threads=4:sliced-threads=1:slices=4'}


def encoder():
    import av
    buf = io.BytesIO()
    out = av.open(buf, 'w', format='mp4')
    stream = out.add_stream('libx264', rate=RATE)
    stream.width = stream.height = 256
    stream.pix_fmt = 'yuv420p'
    stream.options = dict(X264)
    return buf, out, stream


def push(track, pixels, t):
    import av
    _, out, stream = track
    frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(pixels), format='rgb24')
    frame.pts, frame.time_base = t, Fraction(1, RATE)
    for packet in stream.encode(frame):
        out.mux(packet)


def finish(track, length, keep):
    import av
    buf, out, stream = track
    for packet in stream.encode():
        out.mux(packet)
    out.close()
    with av.open(io.BytesIO(buf.getvalue())) as video:
        st = video.streams.video[0]
        require(st.codec_context.name == 'h264' and st.pix_fmt == 'yuv420p', 'codec')
        st.thread_count = 1
        count = 0
        for i, frame in enumerate(video.decode(st)):
            require(frame.pts * st.time_base == Fraction(i, RATE), 'time alignment')
            count += 1
            if i in keep:
                yield i, frame.to_ndarray(format='rgb24')
        require(count == length, 'decoded frame count')


def validate_rgb(x):
    require(x.shape == (3, 256, 256, 3) and x.dtype == np.uint8
            and all(im.max() > im.min() for im in x), 'invalid camera image')


def long_input(history):
    """At most ten real past frames, one current, six replicas. No future."""
    require(1 <= len(history) <= 11, 'need 1-11 observed frames')
    for frame in history:
        validate_rgb(frame)
    t = len(history)-1
    result = []
    for k in range(3):
        track = encoder()
        for j in range(t+7):
            push(track, history[min(j,t)][k], j)
        (_, current), = finish(track, t+7, {t})
        result.append(current)
    rgb = np.stack(result)
    validate_rgb(rgb)
    return rgb


def name(arm, t, cam):
    return f'{arm}/{t:06d}_{cam}.png'


def unpack(z, arm, t, cam):
    from PIL import Image
    with Image.open(io.BytesIO(z.read(name(arm,t,cam)))) as im:
        require(im.size == (256,256) and im.mode == 'RGB', 'PNG shape')
        return np.array(im)


def _put(pack, arm, t, j, x):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(x).save(buf, format='PNG', compress_level=2)
    with Image.open(io.BytesIO(buf.getvalue())) as im:
        require(np.array_equal(np.asarray(im), x), 'PNG roundtrip')
    pack.writestr(name(arm,t,j), buf.getvalue())


def encode(images, row, ids, destination, context):
    """Consume ALL frames before discarding non-sampled frames. No virtual reset at a sampled frame."""
    import av
    dst = Path(destination)
    keep = set(map(int, ids))
    n = row['length']
    require(len(keep) == row['n_keep'] == len(ids) and 0 <= min(keep) <= max(keep) < n,
            'invalid keep mask')
    dst.parent.mkdir(parents=True, exist_ok=True)
    require(not dst.exists(), 'refuse overwrite')
    tracks = [encoder() for _ in CAMERAS]
    h = hashlib.sha256()
    count = 0
    with tempfile.TemporaryDirectory(dir=dst.parent, prefix='.building-') as temp:
        part = Path(temp)/'episode.zip'
        with zipfile.ZipFile(part,'w',compression=zipfile.ZIP_STORED) as z:
            for t, rgb in enumerate(images):
                require(t < n, 'extra time point')
                validate_rgb(rgb)
                h.update(rgb.tobytes())
                for j, track in enumerate(tracks):
                    if t in keep:
                        _put(z, 'U', t, j, rgb[j])
                    push(track, rgb[j], t)
                count += 1
            require(count == n, 'short episode')
            for j, track in enumerate(tracks):
                for t, pixels in finish(track, n, keep):
                    _put(z, 'C', t, j, pixels)
            require(len(z.namelist()) == 6*len(keep), 'missing camera')
            meta = dict(row=fingerprint(row), indices=sorted(keep), context=context,
                        rgb_sha256=h.hexdigest(), cameras=CAMERAS, av=av.__version__,
                        rate=RATE, codec=X264)
            z.writestr('pair.json',json.dumps(meta, sort_keys=True, allow_nan=False))
        if os.name == 'nt':
            os.rename(part,dst)
        else:
            os.link(part,dst)  # no overwrite, same POSIX filesystem
    return meta
