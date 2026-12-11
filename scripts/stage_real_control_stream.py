#!/usr/bin/env python3
"""Trim a stream-friendly publisher MP4 using one ordinary sequential download."""

import argparse
import json
from pathlib import Path
import struct
import subprocess

import av
import imageio_ffmpeg


def read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise OSError(f"Publisher download ended after {len(data)} of {size} expected bytes")
    return data


def read_header(stream):
    prefix = bytearray()
    index_found = False
    while len(prefix) < 32 * 1024 * 1024:
        header = read_exact(stream, 8)
        size, kind = struct.unpack(">I4s", header)
        if size == 1:
            long_size = read_exact(stream, 8)
            size = struct.unpack(">Q", long_size)[0]
            header += long_size
        print(f"Publisher box {kind.decode('ascii', errors='replace')} ({size} bytes)", flush=True)
        prefix.extend(header)
        if kind == b"mdat":
            if not index_found:
                raise ValueError("Publisher stores the video index after its media; the full file is needed")
            return prefix
        amount = size - len(header)
        if amount < 0 or len(prefix) + amount > 32 * 1024 * 1024:
            raise ValueError("Publisher MP4 header exceeds the expected size")
        prefix.extend(read_exact(stream, amount))
        index_found = index_found or kind == b"moov"
    raise ValueError("No media data box in the publisher MP4 header")


def stop(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def trim(url, start, duration, output):
    source = subprocess.Popen([
        "curl", "--fail", "--location", "--silent", "--show-error",
        "--connect-timeout", "15", "--speed-time", "60", "--speed-limit", "32768",
        "--max-time", "1620", url,
    ], stdout=subprocess.PIPE)
    encoder = None
    count = 0
    try:
        prefix = read_header(source.stdout)
        encoder = subprocess.Popen([
            imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-xerror", "-y",
            "-i", "pipe:0", "-ss", str(start), "-t", str(duration),
            "-map", "0:v:0", "-map", "0:a:0",
            "-vf", "scale=1280:720:flags=lanczos,setsar=1", "-c:v", "libx264",
            "-threads", "4", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(output),
        ], stdin=subprocess.PIPE)
        data = prefix
        next_report = 8 * 1024 * 1024
        try:
            while data:
                encoder.stdin.write(data)
                count += len(data)
                if count >= next_report:
                    print(f"Forwarded {count} publisher bytes", flush=True)
                    next_report += 8 * 1024 * 1024
                data = source.stdout.read(128 * 1024)
        except BrokenPipeError:
            pass
        try:
            encoder.stdin.close()
        except BrokenPipeError:
            pass
        if encoder.wait(timeout=90):
            raise ValueError("FFmpeg failed to produce the requested excerpt")
    finally:
        stop(encoder)
        source.stdout.close()
        stop(source)
    with av.open(str(output)) as clip:
        video, audio = clip.streams.video[0], clip.streams.audio[0]
        video_duration = float(video.duration * video.time_base)
        audio_duration = float(audio.duration * audio.time_base)
        if abs(video_duration - duration) > 0.09 or abs(audio_duration - duration) > 0.09:
            raise ValueError(f"Incomplete output: {video_duration:.3f}s video and {audio_duration:.3f}s audio")
        return {"start_s": start, "duration_s": duration, "bytes_forwarded": count,
                "video_s": video_duration, "audio_s": audio_duration,
                "resolution": [video.width, video.height],
                "fps": float(video.average_rate), "sample_rate": audio.sample_rate}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("start", type=float)
    parser.add_argument("duration", type=float)
    parser.add_argument("output", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    receipt = trim(args.url, args.start, args.duration, args.output)
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
