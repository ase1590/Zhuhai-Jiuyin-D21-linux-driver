#!/usr/bin/env python3
"""
image_print.py -- print an arbitrary image on the D21 label printer over
classic Bluetooth SPP/RFCOMM.

CLI mode (pass image=... args):
    python3 image_print.py image=/path/to/file.png
    python3 image_print.py image=/path/to/file.png copies=2
    python3 image_print.py image=/path/to/file.png dither=false mac=D5:E7:26:97:B9:0A
    python3 image_print.py image=/path/to/file.png width=384

GUI mode (no arguments):
    python3 image_print.py
"""

import socket
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import bluetooth
import lzo
import numpy as np
from PIL import Image, ImageTk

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


# --- CLI printing ------------------------------------------------------------

def cli_print(image_path, mac, copies, width, dither, flag):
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
        drain(sock, 1.0)

        print(f"[*] Sending setup commands: l(page=0), b(copies={copies}), c(flag={flag})...")
        send_all(sock, cmd_l(0) + cmd_b(copies) + cmd_c(flag))
        drain(sock, 1.0)

        print(f"[*] Sending image command ({len(image_command)} bytes)...")
        send_all(sock, image_command)
        print("[+] Sent. Waiting up to 20s for print-complete status (field 0x0F)...")
        drain(sock, 20.0)
    finally:
        sock.close()
        print("[*] Done")


# --- GUI ----------------------------------------------------------------------

COLORS = {
    "bg":         "#1e1e2e",
    "bg_light":   "#313244",
    "bg_surface": "#45475a",
    "fg":         "#cdd6f4",
    "fg_dim":     "#a6adc8",
    "accent":     "#89b4fa",
    "accent_dim": "#74c7ec",
    "green":      "#a6e3a1",
    "red":        "#f38ba8",
    "yellow":     "#f9e2af",
    "border":     "#585b70",
}


class PrintApp:
    def __init__(self, root):
        self.root = root
        self.root.title("D21 Label Printer")
        self.root.configure(bg=COLORS["bg"])
        self.root.minsize(700, 620)
        self.root.geometry("780x680")

        self.image_path = None
        self.image_preview = None      # PhotoImage kept as ref
        self.raw_raster = None
        self.image_command = None
        self.width_bytes = 0
        self.height = 0
        self.connected_sock = None
        self.printing = False

        self._build_ui()

    # ---- UI construction ---------------------------------------------------

    def _build_ui(self):
        style = ttk.Style()
        style.theme_use("clam")

        style.configure(".", background=COLORS["bg"], foreground=COLORS["fg"],
                        borderwidth=0, focuscolor=COLORS["accent"])
        style.configure("TFrame", background=COLORS["bg"])
        style.configure("TLabel", background=COLORS["bg"], foreground=COLORS["fg"])
        style.configure("Dim.TLabel", foreground=COLORS["fg_dim"])
        style.configure("Header.TLabel", font=("monospace", 13, "bold"),
                        foreground=COLORS["accent"])
        style.configure("Section.TLabel", font=("monospace", 10, "bold"),
                        foreground=COLORS["yellow"])
        style.configure("Status.TLabel", font=("monospace", 9),
                        foreground=COLORS["green"], background=COLORS["bg_light"])

        style.configure("TButton", font=("monospace", 10, "bold"), padding=(12, 6),
                        background=COLORS["bg_surface"], foreground=COLORS["fg"])
        style.map("TButton",
                  background=[("active", COLORS["accent"]), ("disabled", COLORS["bg_surface"])],
                  foreground=[("active", COLORS["bg"]), ("disabled", COLORS["border"])])

        style.configure("Accent.TButton", background=COLORS["accent"],
                        foreground=COLORS["bg"])
        style.map("Accent.TButton",
                  background=[("active", COLORS["accent_dim"]), ("disabled", COLORS["bg_surface"])],
                  foreground=[("active", COLORS["bg"]), ("disabled", COLORS["border"])])

        style.configure("Green.TButton", background=COLORS["green"],
                        foreground=COLORS["bg"])
        style.map("Green.TButton",
                  background=[("active", "#89d88e"), ("disabled", COLORS["bg_surface"])],
                  foreground=[("active", COLORS["bg"]), ("disabled", COLORS["border"])])

        style.configure("Red.TButton", background=COLORS["red"],
                        foreground=COLORS["bg"])
        style.map("Red.TButton",
                  background=[("active", "#e06d8e"), ("disabled", COLORS["bg_surface"])],
                  foreground=[("active", COLORS["bg"]), ("disabled", COLORS["border"])])

        style.configure("TCheckbutton", background=COLORS["bg"],
                        foreground=COLORS["fg"], indicatorcolor=COLORS["bg_surface"])
        style.map("TRadiobutton", background=[("active", COLORS["bg"])])

        style.configure("TEntry", fieldbackground=COLORS["bg_surface"],
                        foreground=COLORS["fg"], insertcolor=COLORS["fg"])

        style.configure("Horizontal.TScale", background=COLORS["bg"],
                        troughcolor=COLORS["bg_surface"])

        style.configure("TSpinbox", fieldbackground=COLORS["bg_surface"],
                        foreground=COLORS["fg"])

        # ---- header ----
        hdr = ttk.Frame(self.root)
        hdr.pack(fill="x", padx=16, pady=(14, 4))
        ttk.Label(hdr, text="D21 Label Printer", style="Header.TLabel").pack(side="left")
        self.status_label = ttk.Label(hdr, text="disconnected", style="Dim.TLabel")
        self.status_label.pack(side="right")

        sep = tk.Frame(self.root, height=1, bg=COLORS["border"])
        sep.pack(fill="x", padx=16, pady=(2, 10))

        # ---- main body (left controls + right preview) ----
        body = ttk.Frame(self.root)
        body.pack(fill="both", expand=True, padx=16, pady=(0, 10))
        body.columnconfigure(0, weight=0, minsize=240)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        left = ttk.Frame(body)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))

        right = ttk.Frame(body)
        right.grid(row=0, column=1, sticky="nsew")

        # -- left: image file --
        ttk.Label(left, text="IMAGE", style="Section.TLabel").pack(anchor="w")
        file_row = ttk.Frame(left)
        file_row.pack(fill="x", pady=(4, 0))
        self.file_var = tk.StringVar(value="No file selected")
        ttk.Label(file_row, textvariable=self.file_var, style="Dim.TLabel",
                  wraplength=220).pack(side="left", fill="x", expand=True)
        ttk.Button(file_row, text="Browse", command=self._browse).pack(side="right")

        # -- left: printer settings --
        ttk.Label(left, text="\nPRINTER", style="Section.TLabel").pack(anchor="w")

        mac_row = ttk.Frame(left)
        mac_row.pack(fill="x", pady=(4, 0))
        ttk.Label(mac_row, text="MAC").pack(side="left")
        self.mac_var = tk.StringVar(value=DEFAULT_MAC)
        mac_entry = ttk.Entry(mac_row, textvariable=self.mac_var, width=20)
        mac_entry.pack(side="right")

        self.dither_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(left, text="Floyd-Steinberg dithering",
                        variable=self.dither_var,
                        command=self._on_dither_toggle).pack(anchor="w", pady=(6, 0))

        # -- left: raster info --
        ttk.Label(left, text="\nRASTER", style="Section.TLabel").pack(anchor="w")
        self.raster_var = tk.StringVar(value="--")
        ttk.Label(left, textvariable=self.raster_var, style="Dim.TLabel",
                  wraplength=230).pack(anchor="w", pady=(4, 0))

        # -- left: action buttons --
        btn_frame = ttk.Frame(left)
        btn_frame.pack(fill="x", pady=(16, 0))

        self.connect_btn = ttk.Button(btn_frame, text="Connect",
                                       style="Accent.TButton",
                                       command=self._connect)
        self.connect_btn.pack(fill="x", pady=(0, 6))

        self.print_btn = ttk.Button(btn_frame, text="Print",
                                     style="Green.TButton",
                                     command=self._print, state="disabled")
        self.print_btn.pack(fill="x")

        # -- right: image preview --
        ttk.Label(right, text="PREVIEW", style="Section.TLabel").pack(anchor="w")
        preview_outer = tk.Frame(right, bg=COLORS["bg_surface"], bd=1, relief="solid")
        preview_outer.pack(fill="both", expand=True, pady=(6, 0))

        self.preview_canvas = tk.Canvas(preview_outer, bg=COLORS["bg_light"],
                                        highlightthickness=0)
        self.preview_canvas.pack(fill="both", expand=True, padx=2, pady=2)
        self.preview_canvas.bind("<Configure>", self._resize_preview)

        # ---- bottom: log area ----
        log_frame = ttk.Frame(self.root)
        log_frame.pack(fill="both", padx=16, pady=(0, 12), expand=False)

        ttk.Label(log_frame, text="LOG", style="Section.TLabel").pack(anchor="w")
        self.log_text = tk.Text(log_frame, height=7, bg=COLORS["bg_light"],
                                fg=COLORS["fg_dim"], insertbackground=COLORS["fg"],
                                font=("monospace", 9), relief="solid", bd=1,
                                highlightthickness=0, wrap="word", state="disabled")
        scrollbar = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scrollbar.set)
        self.log_text.pack(side="left", fill="both", expand=True, pady=(4, 0))
        scrollbar.pack(side="right", fill="y", pady=(4, 0))

    # ---- logging helper ----------------------------------------------------

    def _log(self, msg):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _set_status(self, text, color=None):
        self.status_label.configure(text=text)
        if color:
            self.status_label.configure(foreground=color)

    # ---- image loading & preview -------------------------------------------

    def _browse(self):
        path = filedialog.askopenfilename(
            title="Select image",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.gif *.webp *.tiff"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        self.image_path = path
        self.file_var.set(path.split("/")[-1])
        self._log(f"Selected: {path}")
        self._prepare_image()

    def _on_dither_toggle(self):
        if self.image_path:
            self._prepare_image()

    def _prepare_image(self):
        if not self.image_path:
            return
        try:
            w = DEFAULT_PRINTER_WIDTH_PX
            d = self.dither_var.get()
            self.raw_raster, self.width_bytes, self.height = load_and_prepare_image(
                self.image_path, w, dither=d
            )
            self.image_command = build_image_command(
                self.raw_raster, self.width_bytes, self.height
            )
            ratio = len(self.raw_raster) / max(1, len(self.image_command))
            info = (f"{w}px x {self.height}px  |  "
                    f"{len(self.raw_raster)} raw bytes  |  "
                    f"{len(self.image_command)} compressed ({ratio:.1f}x)")
            self.raster_var.set(info)
            self._log(f"Prepared: {self.height}px tall, {len(self.image_command)} bytes")

            # rebuild preview from the converted 1-bit raster
            raw_arr = np.frombuffer(self.raw_raster, dtype=np.uint8)
            raw_2d = raw_arr.reshape(self.height, self.width_bytes)
            unpacked = np.unpackbits(raw_2d, axis=-1)
            arr = unpacked[:, :w]  # trim padding bytes beyond target width
            # raster bit=1 means ink (dark), invert to display: 0=white, 255=black
            gray = np.where(arr, 0, 255).astype(np.uint8)
            self._preview_original = Image.fromarray(gray, mode="L")
            self._apply_preview_sizing()
        except Exception as e:
            self._log(f"Error preparing image: {e}")
            messagebox.showerror("Image Error", str(e))

    def _apply_preview_sizing(self):
        img = getattr(self, "_preview_original", None)
        if img is None:
            return
        cw = self.preview_canvas.winfo_width()
        ch = self.preview_canvas.winfo_height()
        if cw < 2 or ch < 2:
            cw, ch = 400, 300

        iw, ih = img.size
        scale = min(cw / iw, ch / ih, 1.0)
        new_w = max(1, int(iw * scale))
        new_h = max(1, int(ih * scale))

        resized = img.resize((new_w, new_h), Image.LANCZOS)
        self.image_preview = ImageTk.PhotoImage(resized)

        self.preview_canvas.delete("all")
        self.preview_canvas.create_image(cw // 2, ch // 2,
                                          image=self.image_preview, anchor="center")

    def _resize_preview(self, _event):
        self._apply_preview_sizing()

    # ---- bluetooth connect / print -----------------------------------------

    def _connect(self):
        if self.connected_sock:
            self._disconnect()
            return

        mac = self.mac_var.get().strip()
        if not mac:
            messagebox.showwarning("Missing MAC", "Enter a printer MAC address.")
            return

        self._set_status("connecting...", COLORS["yellow"])
        self._log(f"Connecting to {mac}...")
        self.connect_btn.configure(state="disabled")

        def _do_connect():
            try:
                services = bluetooth.find_service(uuid=BLUETOOTH_UUID, address=mac)
                if not services:
                    channel = 1
                    self.root.after(0, lambda: self._log("No SDP service found, using channel 1"))
                else:
                    channel = services[0]["port"]
                    self.root.after(0, lambda c=channel: self._log(f"SPP on channel {c}"))

                sock = bluetooth.BluetoothSocket(bluetooth.RFCOMM)
                sock.connect((mac, channel))
                self.connected_sock = sock
                self.root.after(0, self._on_connected)
            except Exception as e:
                self.root.after(0, lambda: self._on_connect_error(str(e)))

        threading.Thread(target=_do_connect, daemon=True).start()

    def _on_connected(self):
        self._set_status("connected", COLORS["green"])
        self._log("Connected!")
        self.connect_btn.configure(text="Disconnect", style="Red.TButton", state="normal")
        self.print_btn.configure(state="normal" if self.image_command else "disabled")

    def _on_connect_error(self, msg):
        self._set_status("connection failed", COLORS["red"])
        self._log(f"Connection failed: {msg}")
        self.connect_btn.configure(state="normal")
        messagebox.showerror("Connection Error", msg)

    def _disconnect(self):
        if self.connected_sock:
            try:
                self.connected_sock.close()
            except Exception:
                pass
            self.connected_sock = None
        self._set_status("disconnected", COLORS["fg_dim"])
        self.connect_btn.configure(text="Connect", style="Accent.TButton", state="normal")
        self.print_btn.configure(state="disabled")
        self._log("Disconnected")

    def _print(self):
        if self.printing or not self.connected_sock:
            return
        if not self.image_command:
            messagebox.showwarning("No Image", "Select and prepare an image first.")
            return

        self.printing = True
        self.print_btn.configure(state="disabled")
        self.connect_btn.configure(state="disabled")
        self._set_status("printing...", COLORS["yellow"])

        cmd = self.image_command

        def _do_print():
            sock = self.connected_sock
            try:
                self.root.after(0, lambda: self._log("Sending begin-print..."))
                send_all(sock, cmd_a())
                drain(sock, 1.0)

                self.root.after(0, lambda: self._log("Setup: copies=1, flag=true"))
                send_all(sock, cmd_l(0) + cmd_b(1) + cmd_c(True))
                drain(sock, 1.0)

                self.root.after(0, lambda: self._log(f"Sending image ({len(cmd)} bytes)..."))
                send_all(sock, cmd)
                self.root.after(0, lambda: self._log("Waiting for print-complete..."))
                drain(sock, 20.0)

                self.root.after(0, self._on_print_done)
            except Exception as e:
                self.root.after(0, lambda: self._on_print_error(str(e)))

        threading.Thread(target=_do_print, daemon=True).start()

    def _on_print_done(self):
        self.printing = False
        self._set_status("connected", COLORS["green"])
        self._log("Print complete!")
        self.connect_btn.configure(state="normal")
        self.print_btn.configure(state="normal")

    def _on_print_error(self, msg):
        self.printing = False
        self._set_status("print error", COLORS["red"])
        self._log(f"Print error: {msg}")
        self.connect_btn.configure(state="normal")
        self.print_btn.configure(state="normal" if self.connected_sock else "disabled")
        messagebox.showerror("Print Error", msg)


# --- CLI entry point ---------------------------------------------------------

def main():
    args = parse_args(sys.argv[1:])

    image_path = args.get("image")
    if not image_path:
        # launch GUI
        root = tk.Tk()
        PrintApp(root)
        root.mainloop()
        return

    mac = args.get("mac", DEFAULT_MAC)
    copies = int(args.get("copies", "1"))
    width = int(args.get("width", str(DEFAULT_PRINTER_WIDTH_PX)))
    dither = parse_bool(args.get("dither"), True)
    flag = parse_bool(args.get("flag"), True)

    cli_print(image_path, mac, copies, width, dither, flag)


if __name__ == "__main__":
    main()
