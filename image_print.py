#!/usr/bin/env python3
"""
image_print.py -- print an arbitrary image on the D21 label printer over
classic Bluetooth SPP/RFCOMM.

The image is scaled to fit the printer's fixed dot width, dithered down to
1-bit monochrome, packed into the printer's raster format, LZO-compressed
in chunks, wrapped in the same packet framing the app uses, and sent
through the same connect/begin-print/setup/image/complete handshake
verified working in test_image_only.py.

See app-discovery.txt for the full protocol writeup this is based on.

Usage:
    python3 image_print.py image=/path/to/file.png
    python3 image_print.py image=/path/to/file.png copies=2
    python3 image_print.py image=/path/to/file.png dither=false mac=D5:E7:26:97:B9:0A
    python3 image_print.py image=/path/to/file.png width=384

Recognized key=value arguments (all optional except image):
    image     path to the image file to print (required)
    mac       printer Bluetooth MAC address (default: D5:E7:26:97:B9:0A)
    copies    number of copies, 1-4 (default: 1)
    width     printer dot width in pixels (default: 384 -- D21/48mm)
    dither    "true"/"false" -- Floyd-Steinberg dither vs plain threshold
              (default: true)
    flag      "true"/"false" -- passed to the c() setup command, meaning
              unconfirmed from the capture (observed as True) (default: true)
"""

import socket
import sys
import time

import bluetooth
import lzo
import numpy as np
from PIL import Image

# --- printer / protocol constants ------------------------------------------

DEFAULT_MAC = "D5:E7:26:97:B9:0A"
BLUETOOTH_UUID = "00001101-0000-1000-8000-00805F9B34FB"  # standard SPP UUID
DEFAULT_PRINTER_WIDTH_PX = 384   # D21 (48mm) label width -- 48 bytes/row @ ~203dpi
CHUNK_SIZE = 4096                 # matches AbstractC4536b.d()'s raw-chunk size


# --- CLI argument parsing ---------------------------------------------------

def parse_args(argv):
    """Parse simple key=value style CLI arguments (e.g. image=foo.png)."""
    args = {}
    for arg in argv:
        if "=" not in arg:
            print(f"[!] Ignoring unrecognized argument: {arg}")
            continue
        key, _, value = arg.partition("=")
        args[key.strip().lower()] = value.strip()
    return args


def parse_bool(value, default):
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "y", "on")


# --- image preparation -------------------------------------------------------

def load_and_prepare_image(path, target_width, dither=True):
    """Load an image of arbitrary size/format, scale it to fit target_width
    (preserving aspect ratio), dither to 1-bit, and pack it into the
    printer's raster byte format: row-major, MSB-first, 1 bit/pixel,
    where bit=1 means "print ink" (dark pixel), each row padded to a
    whole byte.

    Returns (raw_bytes, width_bytes, height_px).
    """
    img = Image.open(path)

    # Flatten any transparency onto a white background so transparent
    # regions print as blank paper rather than as black ink.
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img).convert("RGB")
    else:
        img = img.convert("RGB")

    # Scale to fit the printer's fixed dot width, preserving aspect ratio.
    orig_w, orig_h = img.size
    if orig_w != target_width:
        scale = target_width / orig_w
        new_h = max(1, round(orig_h * scale))
        img = img.resize((target_width, new_h), Image.LANCZOS)

    # Grayscale, then 1-bit with (optional) Floyd-Steinberg dithering --
    # matches how the app's InstructionHelper.a() thresholds luma, except
    # here we let Pillow do proper error-diffusion dithering for better
    # perceived quality on photos/gradients (dither=False replicates the
    # app's plain hard-threshold-at-128 behavior instead).
    gray = img.convert("L")
    dither_mode = Image.FLOYDSTEINBERG if dither else Image.NONE
    bw = gray.convert("1", dither=dither_mode)

    # Pillow's mode '1' convention: pixel value 0 = black/dark, 255 (True
    # in the numpy bool view) = white/blank. The printer wants the
    # opposite: bit=1 means "print ink here". So invert.
    arr = np.array(bw)          # bool array, True = white/blank pixel
    ink_mask = ~arr              # True = dark pixel = print ink

    # Pack 8 pixels/byte, MSB-first, per row (np.packbits pads any
    # trailing partial byte per row with zeros automatically, which is
    # exactly the "blank" padding the printer format expects).
    packed = np.packbits(ink_mask, axis=-1)
    raw = packed.tobytes()

    height, width_bytes = packed.shape
    assert len(raw) == width_bytes * height, "unexpected raster size"
    return raw, width_bytes, height


# --- command builders (mirrors z6/AbstractC4536b.java) ----------------------

def cmd_a():
    """a() opcode 0x2F -- 'begin print' / prepare-to-print."""
    return bytes([0x1F, 0x11, 0x05, 0x2F])


def cmd_l(param: int):
    """l(byte) family-B opcode 0x0A -- observed as page/label index (0 in capture)."""
    return bytes([0x1B, 0x4E, 0x06, 0x0A, param & 0xFF])


def cmd_b(copies: int):
    """b(copies) opcode 0x02 -- set copy count, clamped 1..4."""
    copies = max(1, min(4, copies))
    return bytes([0x1F, 0x11, 0x05, 0x02, copies])


def cmd_c(flag: bool):
    """c(bool) opcode 0x35 -- unknown boolean flag, observed as True in capture."""
    return bytes([0x1F, 0x11, 0x05, 0x35, 1 if flag else 0])


def build_image_command(raw: bytes, width_bytes: int, height: int) -> bytes:
    """Build the full 0x1D 0x76 0x30 ... image packet: header + LZO1x
    compressed raster, chunked at CHUNK_SIZE bytes with each compressed
    chunk prefixed by a 3-byte little-endian length (mirrors
    AbstractC4536b.d()'s compressed code path, verified against the
    real capture in app-discovery.txt)."""
    header = bytes([
        0x1D, 0x76, 0x30, 0x00,
        width_bytes & 0xFF, (width_bytes >> 8) & 0xFF,
        height & 0xFF, (height >> 8) & 0xFF,
    ])

    out = bytearray(header)
    for offset in range(0, len(raw), CHUNK_SIZE):
        chunk = raw[offset:offset + CHUNK_SIZE]
        compressed = lzo.compress(chunk, 1, False)  # level=1 (lzo1x_1), no header
        length = len(compressed)
        out += bytes([length & 0xFF, (length >> 8) & 0xFF, (length >> 16) & 0xFF])
        out += compressed
    return bytes(out)


# --- response frame decoding (0x1C <field_id> <payload...> 0x0D) -----------

FIELD_NAMES = {
    0x03: "field_0x03 (raw sensor?)",
    0x04: "battery? (%)",
    0x05: "field_0x05 (raw sensor?)",
    0x06: "field_0x06 (raw sensor?)",
    0x07: "firmware version (bytes)",
    0x08: "serial number (ascii)",
    0x09: "status flag (cover/paper?)",
    0x38: "ACK (begin-print)",
    0x0F: "print status/complete",
}


def decode_frames(buf: bytes):
    """Split a buffer of one-or-more 0x1C ... 0x0D frames, return (frames, leftover)."""
    frames = []
    while True:
        start = buf.find(b"\x1c")
        if start == -1:
            break
        end = buf.find(b"\x0d", start)
        if end == -1:
            break
        frame = buf[start:end + 1]
        frames.append(frame)
        buf = buf[end + 1:]
    return frames, buf


def print_frame(frame: bytes):
    field_id = frame[1]
    payload = frame[2:-1]
    name = FIELD_NAMES.get(field_id, "unknown")
    if payload and all(32 <= b < 127 for b in payload):
        payload_repr = f'ascii="{payload.decode()}"'
    else:
        payload_repr = f"hex={payload.hex()}"
    print(f"    <- field 0x{field_id:02X} ({name}): {payload_repr}")


def drain(sock, duration: float):
    """Read+decode whatever arrives from the socket for up to `duration` seconds."""
    sock.settimeout(0.5)
    end_time = time.time() + duration
    buf = b""
    while time.time() < end_time:
        try:
            chunk = sock.recv(1024)
            if not chunk:
                break
            buf += chunk
        except socket.timeout:
            continue
        except bluetooth.BluetoothError as e:
            # PyBluez wraps its underlying _bluetooth.timeout as
            # bluetooth.BluetoothError("timed out") instead of letting
            # socket.timeout propagate, so it must be caught separately.
            if "timed out" in str(e).lower():
                continue
            raise
        frames, buf = decode_frames(buf)
        for f in frames:
            print_frame(f)


def send_all(sock, data: bytes):
    """RFCOMM sockets aren't guaranteed to accept an arbitrarily large
    buffer in a single send() call, so loop until everything is sent."""
    view = memoryview(data)
    total = len(data)
    sent = 0
    while sent < total:
        n = sock.send(view[sent:])
        if n <= 0:
            raise IOError("socket send() returned no progress")
        sent += n
    return sent


# --- main --------------------------------------------------------------------

def main():
    args = parse_args(sys.argv[1:])

    image_path = args.get("image")
    if not image_path:
        print(__doc__)
        print("[!] Missing required argument: image=/path/to/file.png")
        sys.exit(1)

    mac = args.get("mac", DEFAULT_MAC)
    copies = int(args.get("copies", "1"))
    width = int(args.get("width", str(DEFAULT_PRINTER_WIDTH_PX)))
    dither = parse_bool(args.get("dither"), True)
    flag = parse_bool(args.get("flag"), True)

    print(f"[*] Loading and preparing image: {image_path}")
    raw, width_bytes, height = load_and_prepare_image(image_path, width, dither=dither)
    print(f"[+] Prepared raster: {width}px wide ({width_bytes} bytes/row) x {height}px tall "
          f"({len(raw)} raw bytes)")

    print("[*] Building print command (LZO-compressing raster)...")
    image_command = build_image_command(raw, width_bytes, height)
    ratio = len(raw) / max(1, len(image_command))
    print(f"[+] Compressed to {len(image_command)} bytes (~{ratio:.1f}x smaller than raw)")

    print(f"[*] Connecting to {mac}...")
    services = bluetooth.find_service(uuid=BLUETOOTH_UUID, address=mac)
    if not services:
        print("[!] No service found via SDP, using known channel 1 (JL_SPP)")
        channel = 1
    else:
        channel = services[0]["port"]
        print(f"[+] Found SPP on channel {channel}")

    sock = bluetooth.BluetoothSocket(bluetooth.RFCOMM)
    sock.connect((mac, channel))
    print("[+] Connected!")

    try:
        print("[*] Sending begin-print command a() (0x1F 0x11 0x05 0x2F)...")
        send_all(sock, cmd_a())
        drain(sock, 1.0)  # expect: field 0x38 ACK

        print(f"[*] Sending setup commands: l(page=0), b(copies={copies}), c(flag={flag})...")
        send_all(sock, cmd_l(0) + cmd_b(copies) + cmd_c(flag))
        drain(sock, 1.0)

        print(f"[*] Sending image command ({len(image_command)} bytes)...")
        send_all(sock, image_command)
        print("[+] Sent. Waiting up to 20s for print-complete status (field 0x0F)...")
        drain(sock, 20.0)  # capture showed ~10s between send and completion event
    finally:
        sock.close()
        print("[*] Done")


if __name__ == "__main__":
    main()
