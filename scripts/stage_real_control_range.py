#!/usr/bin/env python3
"""Stage a short excerpt by seeking the publisher's MP4 with HTTP byte ranges."""

import argparse
from collections import OrderedDict
from fractions import Fraction
import io
import json
from pathlib import Path
import re
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

import av
import imageio_ffmpeg


class RangeReader(io.RawIOBase):
    block_size = 4 * 1024 * 1024
    transfer_limit = 150 * 1024 * 1024

    def __init__(self, url):
        super().__init__()
        self.url = url
        self.pos = 0
        self.transferred = 0
        self.total = None
        self.cache = OrderedDict()
        self.fetch(0, 0)

    def fetch(self, first, last):
        length = last - first + 1
        if self.transferred + length > self.transfer_limit:
            raise OSError("Only the source region needed for the excerpt may be fetched")
        request = Request(self.url, headers={"Range": f"bytes={first}-{last}",
                                             "Accept-Encoding": "identity"})
        for attempt in range(3):
            try:
                with urlopen(request, timeout=45) as response:
                    content_range = response.headers.get("Content-Range", "")
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                    if response.status != 206 or not match:
                        raise ValueError(f"Publisher did not return a byte range: {response.status}")
                    endpoints = tuple(map(int, match.groups()))
                    if endpoints[:2] != (first, last) or self.total not in (None, endpoints[2]):
                        raise ValueError(f"Unexpected publisher range: {content_range}")
                    self.total = endpoints[2]
                    data = response.read(length + 1)
                    if len(data) != length:
                        raise OSError(f"Short range: {len(data)} of {length} bytes")
                    self.transferred += length
                    print(f"Read {first}-{last} ({self.transferred}/{self.total} bytes fetched)", flush=True)
                    return data
            except (URLError, OSError) as error:
                if attempt == 2:
                    raise
                print(f"Retrying byte range: {error}", flush=True)
                time.sleep(attempt + 1)
        raise AssertionError("Unreachable byte range retry")

    def read(self, size=-1):
        if self.pos >= self.total:
            return b""
        remaining = min(size if size >= 0 else self.total, self.total - self.pos)
        chunks = []
        while remaining:
            block, offset = divmod(self.pos, self.block_size)
            if block not in self.cache:
                start = block * self.block_size
                self.cache[block] = self.fetch(start, min(start + self.block_size, self.total) - 1)
                if len(self.cache) > 12:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(block)
            data = self.cache[block]
            take = min(remaining, len(data) - offset)
            chunks.append(data[offset:offset + take])
            self.pos += take
            remaining -= take
        return b"".join(chunks)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.total}[whence] + offset
        if pos < 0:
            raise ValueError(f"Negative byte offset: {pos}")
        self.pos = pos
        return pos


def remux_excerpt(remote, destination, start, duration):
    with av.open(remote, mode="r", format="mp4", buffer_size=131072) as source:
        video, audio = source.streams.video[0], source.streams.audio[0]
        video_start = (video.start_time or 0) * video.time_base
        target = video_start + start
        deadline = target + duration + 3
        seek = max(video_start, target - 3)
        source.seek(int(seek / video.time_base), stream=video, backward=True, any_frame=False)
        origin = None
        reached = set()
        counts = {video.index: 0, audio.index: 0}
        last_pts = {}
        with av.open(str(destination), mode="w", format="mp4") as output:
            streams = {stream.index: output.add_stream_from_template(stream) for stream in (video, audio)}
            for packet in source.demux(video, audio):
                index = packet.stream.index
                if packet.dts is None or packet.pts is None or not packet.size:
                    continue
                time_base = packet.time_base
                decode_time = packet.dts * time_base
                presentation_time = packet.pts * time_base
                if origin is None:
                    if index != video.index or not packet.is_keyframe:
                        continue
                    origin = decode_time
                    if presentation_time > target:
                        raise ValueError("Could not find a keyframe before the requested start")
                if decode_time >= deadline:
                    reached.add(index)
                    if len(reached) == 2:
                        break
                    continue
                if decode_time < origin:
                    continue
                last_pts[index] = max(last_pts.get(index, presentation_time), presentation_time)
                shift = round(origin / time_base)
                packet.dts -= shift
                packet.pts -= shift
                packet.stream = streams[index]
                packet.time_base = time_base
                output.mux(packet)
                counts[index] += 1
        if origin is None or any(counts[i] == 0 or last_pts[i] < target + duration
                                 for i in counts):
            raise ValueError("Fetched packets did not cover the full requested interval with audio")
        return target - origin, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("start", type=Fraction)
    parser.add_argument("duration", type=Fraction)
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    staging = args.work / "publisher-window.mp4"
    with RangeReader(args.url) as remote:
        offset, counts = remux_excerpt(remote, staging, args.start, args.duration)
        received, total = remote.transferred, remote.total
    print(f"Trimming local media at {float(offset):.6f} s after {received} bytes of range reads",
          flush=True)
    subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-xerror", "-y",
        "-seek_timestamp", "1", "-ss", f"{float(offset):.6f}", "-i", str(staging),
        "-t", f"{float(args.duration):.6f}", "-map", "0:v:0", "-map", "0:a:0",
        "-vf", "scale=1280:720:flags=lanczos,setsar=1", "-c:v", "libx264", "-threads", "4",
        "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac",
        "-b:a", "192k", "-movflags", "+faststart", str(args.out),
    ], check=True, timeout=160)
    args.receipt.write_text(json.dumps({
        "start_s": float(args.start), "duration_s": float(args.duration),
        "bytes_fetched": received, "source_bytes": total, "packets_staged": counts,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
