#!/usr/bin/env python3
"""
multi_png_encode_decode.py

Encode any large file into multiple PNGs (parallel) and decode them back.

Requirements:
    pip install pillow numpy
"""

import os
import math
import struct
import zlib
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
from tkinter import filedialog, Tk, simpledialog
from PIL import Image
import numpy as np

MAGIC = b'PIMG'      # 4 bytes magic
VERSION = 1          # 1 byte
# Header layout (variable length because filename length varies):
# [MAGIC(4)][VER(1)][name_len(1)][name_bytes][total_chunks(4)][chunk_index(4)]
# [orig_size(8)][last_modified(8)]
# > = big-endian for integer packing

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
    # Returns: (filename, total_chunks, chunk_index, orig_size, last_modified, header_length)
    if len(data) < 4+1+1:
        raise ValueError("Data too short for header.")
    if data[0:4] != MAGIC:
        raise ValueError("PNG does not contain PIMG magic header.")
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

def _bytes_to_png_and_save(payload_bytes: bytes, out_path: str):
    """
    payload_bytes length is guaranteed multiple of 3 by caller.
    Use numpy to reshape and save RGB PNG.
    """
    arr = np.frombuffer(payload_bytes, dtype=np.uint8)
    pixels = arr.reshape(-1, 3)
    total_pixels = pixels.shape[0]
    side = int(math.ceil(math.sqrt(total_pixels)))
    if total_pixels < side * side:
        pad_count = side * side - total_pixels
        pad = np.zeros((pad_count, 3), dtype=np.uint8)
        pixels = np.vstack((pixels, pad))
    img_arr = pixels.reshape((side, side, 3))
    img = Image.fromarray(img_arr, mode='RGB')
    img.save(out_path, "PNG")

def _process_chunk_and_write(args):
    """
    Runs in worker process.
    args: (chunk_bytes, header_bytes, out_path)
    returns out_path
    """
    chunk_bytes, header_bytes, out_path = args
    # compress chunk bytes (zlib)
    comp = zlib.compress(chunk_bytes, level=6)
    combined = header_bytes + comp
    # pad to multiple of 3
    padding = (3 - (len(combined) % 3)) % 3
    combined += b'\x00' * padding
    _bytes_to_png_and_save(combined, out_path)
    return out_path

# ---------------- ENCODING ----------------
def encode_file_to_multi_pngs(input_file: str, out_dir: str, chunk_size: int = 5 * 1024 * 1024, max_workers: int = None):
    """
    Splits file into chunks and writes one PNG per chunk in parallel.
    chunk_size default 5MB (adjust for speed / memory).
    """
    os.makedirs(out_dir, exist_ok=True)
    filename = os.path.basename(input_file)
    orig_size = os.path.getsize(input_file)
    last_mod = int(os.path.getmtime(input_file))
    total_chunks = math.ceil(orig_size / chunk_size)
    print(f"Encoding '{filename}' -> {total_chunks} PNG(s). Chunk size {chunk_size} bytes.")

    tasks = []
    with open(input_file, "rb") as f:
        for i in range(total_chunks):
            chunk_index = i  # 0-based
            chunk_bytes = f.read(chunk_size)
            header = _build_header(filename, total_chunks, chunk_index, orig_size, last_mod)
            # output filename: originalname.partXXX.png
            safe_name = filename.replace(os.sep, "_")
            out_name = f"{safe_name}.part{chunk_index+1:03d}.png"
            out_path = os.path.join(out_dir, out_name)
            tasks.append((chunk_bytes, header, out_path))

    # Parallel processing
    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as exe:
        futures = {exe.submit(_process_chunk_and_write, t): t for t in tasks}
        for fut in as_completed(futures):
            try:
                outp = fut.result()
                results.append(outp)
                print(f"Written: {outp}")
            except Exception as e:
                print("Error writing chunk:", e)
                raise

    print("Encoding complete. Files written to:", out_dir)
    return results

# ---------------- DECODING ----------------
def decode_multi_pngs_to_file(parts_folder: str, output_folder: str):
    """
    Reads all PNGs in parts_folder, parses their headers and compressed payloads,
    reconstructs the original file in output_folder.
    """
    png_files = [os.path.join(parts_folder, p) for p in os.listdir(parts_folder) if p.lower().endswith(".png")]
    if not png_files:
        raise FileNotFoundError("No PNG files found in selected folder.")

    chunks = {}
    filename = None
    orig_size = None
    last_mod = None
    total_chunks = None

    for p in png_files:
        img = Image.open(p)
        arr = np.array(img).reshape(-1, 3).astype(np.uint8).flatten()
        raw = arr.tobytes()
        try:
            name, t_chunks, c_index, o_size, l_mod, header_len = _parse_header(raw)
        except Exception as e:
            print(f"Skipping {p}: {e}")
            continue
        if filename is None:
            filename = name
            total_chunks = t_chunks
            orig_size = o_size
            last_mod = l_mod
        else:
            if name != filename:
                raise ValueError("Mismatched filenames among parts.")
            if t_chunks != total_chunks:
                raise ValueError("Mismatched total_chunks among parts.")
        compressed_chunk = raw[header_len:]
        # store compressed bytes; decompress when assembling
        chunks[c_index] = compressed_chunk
        print(f"Found part {c_index+1}/{t_chunks}: {os.path.basename(p)} size {len(compressed_chunk)} bytes (compressed)")

    # Check completeness
    if total_chunks is None:
        raise ValueError("No valid PIMG parts found.")
    missing = [i for i in range(total_chunks) if i not in chunks]
    if missing:
        raise ValueError(f"Missing chunk indices: {missing}")

    # Assemble
    out_path = os.path.join(output_folder, filename)
    with open(out_path, "wb") as out_f:
        for i in range(total_chunks):
            comp = chunks[i]
            # remove padding zeros that might have been appended to make multiple of 3;
            # zlib.decompress will ignore trailing zeros if they are after the compressed stream, but to be safe:
            # Try decompress directly; if fails, attempt to strip trailing nulls.
            try:
                dec = zlib.decompress(comp)
            except zlib.error:
                # strip trailing nulls
                comp_stripped = comp.rstrip(b'\x00')
                dec = zlib.decompress(comp_stripped)
            out_f.write(dec)

    # truncate if there were any extra bytes (shouldn't be but safe)
    if orig_size is not None:
        with open(out_path, "rb+") as f:
            f.truncate(orig_size)

    # restore modified time
    if last_mod is not None:
        os.utime(out_path, (last_mod, last_mod))

    print(f"Decoded file written: {out_path}")
    print(f"Original size: {orig_size} bytes | Restored mtime: {datetime.fromtimestamp(last_mod)}")
    return out_path

# ---------------- CLI + GUI integration ----------------
def choose_encode_flow():
    root = Tk(); root.withdraw()
    input_file = filedialog.askopenfilename(title="Select file to encode")
    if not input_file:
        print("No file selected.")
        return
    out_dir = filedialog.askdirectory(title="Select output folder for PNG parts")
    if not out_dir:
        print("No output folder selected.")
        return
    # ask chunk size
    chunk_mb = simpledialog.askinteger("Chunk size (MB)", "Enter chunk size in MiB (recommended 2-50):", initialvalue=5, minvalue=1)
    if chunk_mb is None:
        chunk_size = 5 * 1024 * 1024
    else:
        chunk_size = chunk_mb * 1024 * 1024
    # optional: number of workers
    workers = simpledialog.askinteger("Workers", "Enter max worker processes (leave empty for CPU count):", initialvalue=None)
    try:
        encode_file_to_multi_pngs(input_file, out_dir, chunk_size=chunk_size, max_workers=workers)
    except Exception as e:
        print("Encoding failed:", e)

def choose_decode_flow():
    root = Tk(); root.withdraw()
    parts_folder = filedialog.askdirectory(title="Select folder containing PNG parts")
    if not parts_folder:
        print("No folder selected.")
        return
    output_folder = filedialog.askdirectory(title="Select folder to save decoded file")
    if not output_folder:
        print("No output folder selected.")
        return
    try:
        decode_multi_pngs_to_file(parts_folder, output_folder)
    except Exception as e:
        print("Decoding failed:", e)

if __name__ == "__main__":
    print("Multi-PNG encoder/decoder")
    mode = input("Choose mode: (e)ncode or (d)ecode? ").strip().lower()
    if mode == 'e':
        choose_encode_flow()
    elif mode == 'd':
        choose_decode_flow()
    else:
        print("Invalid choice. Use 'e' or 'd'.")
