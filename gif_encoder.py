#!/usr/bin/env python3
"""
multi_png_video_encode_decode_gif.py

Encode large file into grayscale GIF frames storing chunks, then decode frame-by-frame using Pillow.

Uses zlib compression for chunk data, embeds a custom header, and optimizes GIF with pygifsicle.

Requirements:
    pip install pillow numpy pygifsicle
    gifsicle binary installed and in your system PATH
"""

import math
import os
import struct
import zlib
from datetime import datetime
from tkinter import filedialog, Tk, simpledialog
from PIL import Image, ImageSequence
import numpy as np
import pygifsicle

MAGIC = b'PIMG'      # 4 bytes magic
VERSION = 1          # 1 byte

FRAME_SIZE = 256  # Frame width and height (square grayscale frames)
TOTAL_PIXELS = FRAME_SIZE * FRAME_SIZE
TOTAL_BYTES = TOTAL_PIXELS  # 1 byte per pixel grayscale

def _build_header(filename: str, total_chunks: int, chunk_index: int, orig_size: int, last_modified: int) -> bytes:
    name_b = filename.encode('utf-8')
    if len(name_b) > 255:
        raise ValueError("Filename too long (max 255 bytes).")
    header = bytearray()
    header += MAGIC
    header += struct.pack("B", VERSION)
    header += struct.pack("B", len(name_b))
    header += name_b
    header += struct.pack(">I", total_chunks)
    header += struct.pack(">I", chunk_index)
    header += struct.pack(">Q", orig_size)
    header += struct.pack(">Q", last_modified)
    return bytes(header)

def _parse_header(data: bytes):
    if len(data) < 4+1+1:
        raise ValueError("Data too short for header.")
    if data[0:4] != MAGIC:
        raise ValueError("Frame does not contain PIMG magic header.")
    ver = data[4]
    if ver != VERSION:
        raise ValueError(f"Unsupported version {ver}.")
    name_len = data[5]
    idx = 6
    name = data[idx: idx + name_len].decode('utf-8')
    idx += name_len
    total_chunks = struct.unpack(">I", data[idx:idx+4])[0]; idx += 4
    chunk_index = struct.unpack(">I", data[idx:idx+4])[0]; idx += 4
    orig_size = struct.unpack(">Q", data[idx:idx+8])[0]; idx += 8
    last_modified = struct.unpack(">Q", data[idx:idx+8])[0]; idx += 8
    header_len = idx
    return name, total_chunks, chunk_index, orig_size, last_modified, header_len

def chunk_to_frame(chunk_bytes: bytes, header_bytes: bytes) -> Image.Image:
    # Compress chunk with zlib (max compression)
    comp = zlib.compress(chunk_bytes, level=9)
    combined = header_bytes + comp
    padding = (TOTAL_BYTES - len(combined))
    if padding < 0:
        raise ValueError(f"Chunk too large for {FRAME_SIZE}x{FRAME_SIZE} frame.")
    combined += b'\x00' * padding

    # Convert to numpy array (grayscale)
    arr = np.frombuffer(combined, dtype=np.uint8).reshape((FRAME_SIZE, FRAME_SIZE))
    img = Image.fromarray(arr, mode='L')  # 'L' = grayscale
    return img

def encode_file_to_gif(input_file: str, output_gif: str, chunk_size: int = None):
    filename = os.path.basename(input_file)
    orig_size = os.path.getsize(input_file)
    last_mod = int(os.path.getmtime(input_file))

    max_chunk_size = TOTAL_BYTES - 512
    if chunk_size is None or chunk_size > max_chunk_size:
        chunk_size = max_chunk_size

    total_chunks = math.ceil(orig_size / chunk_size)
    print(f"Encoding '{filename}' into GIF '{output_gif}' with {total_chunks} frames (chunk size {chunk_size} bytes)")

    frames = []
    with open(input_file, "rb") as f:
        for i in range(total_chunks):
            chunk_bytes = f.read(chunk_size)
            header = _build_header(filename, total_chunks, i, orig_size, last_mod)
            frame = chunk_to_frame(chunk_bytes, header)
            frames.append(frame)

    # Save frames as GIF, with optimization
    frames[0].save(output_gif, save_all=True, append_images=frames[1:], loop=0, duration=100, optimize=True)
    print("GIF saved, starting optimization with pygifsicle...")

    # Optimize GIF using pygifsicle
    try:
        pygifsicle.optimize(output_gif, options=["-O3", "--colors", "256"])
        print("GIF optimized with pygifsicle.")
    except Exception as e:
        print("pygifsicle optimization failed:", e)

def decode_gif_to_file(gif_path: str, output_folder: str):
    print(f"Decoding GIF '{gif_path}'")

    img = Image.open(gif_path)
    chunks = {}
    filename = None
    orig_size = None
    last_mod = None
    total_chunks = None

    for i, frame in enumerate(ImageSequence.Iterator(img)):
        frame_bytes = frame.tobytes()
        try:
            name, t_chunks, c_index, o_size, l_mod, header_len = _parse_header(frame_bytes)
        except Exception as e:
            print(f"Skipping frame {i}: {e}")
            continue
        if filename is None:
            filename = name
            total_chunks = t_chunks
            orig_size = o_size
            last_mod = l_mod
            print(f"File info: {filename}, total chunks: {total_chunks}, original size: {orig_size}, last modified: {datetime.fromtimestamp(last_mod)}")
        else:
            if name != filename:
                raise ValueError("Mismatched filenames among frames.")
            if t_chunks != total_chunks:
                raise ValueError("Mismatched total_chunks among frames.")

        comp_chunk = frame_bytes[header_len:]
        chunks[c_index] = comp_chunk
        print(f"Decoded frame {i+1}/{total_chunks} chunk index {c_index}")

    if total_chunks is None:
        raise ValueError("No valid frames found in GIF.")
    missing = [i for i in range(total_chunks) if i not in chunks]
    if missing:
        raise ValueError(f"Missing chunk indices in GIF: {missing}")

    output_path = os.path.join(output_folder, filename)
    with open(output_path, "wb") as out_f:
        for i in range(total_chunks):
            comp = chunks[i]
            try:
                dec = zlib.decompress(comp)
            except zlib.error:
                dec = zlib.decompress(comp.rstrip(b'\x00'))
            out_f.write(dec)

    if orig_size is not None:
        with open(output_path, "rb+") as f:
            f.truncate(orig_size)
    if last_mod is not None:
        os.utime(output_path, (last_mod, last_mod))

    print(f"Decoded file written: {output_path}")
    return output_path

def choose_encode_flow():
    root = Tk()
    root.withdraw()
    input_file = filedialog.askopenfilename(title="Select file to encode")
    if not input_file:
        print("No file selected.")
        return
    output_gif = filedialog.asksaveasfilename(title="Save GIF as", defaultextension=".gif", filetypes=[("GIF image", "*.gif")])
    if not output_gif:
        print("No output GIF selected.")
        return
    # Skip chunk size input; always use default max chunk size
    chunk_size = None
    try:
        encode_file_to_gif(input_file, output_gif, chunk_size=chunk_size)
    except Exception as e:
        print("Encoding failed:", e)


def choose_decode_flow():
    root = Tk()
    root.withdraw()
    gif_path = filedialog.askopenfilename(title="Select GIF to decode", filetypes=[("GIF image", "*.gif")])
    if not gif_path:
        print("No GIF selected.")
        return
    output_folder = filedialog.askdirectory(title="Select folder to save decoded file")
    if not output_folder:
        print("No output folder selected.")
        return
    try:
        decode_gif_to_file(gif_path, output_folder)
    except Exception as e:
        print("Decoding failed:", e)

if __name__ == "__main__":
    print("Multi-chunk file encoder/decoder using GIF frames and pygifsicle optimization")
    mode = input("Choose mode: (e)ncode or (d)ecode? ").strip().lower()
    if mode == 'e':
        choose_encode_flow()
    elif mode == 'd':
        choose_decode_flow()
    else:
        print("Invalid choice. Use 'e' or 'd'.")
