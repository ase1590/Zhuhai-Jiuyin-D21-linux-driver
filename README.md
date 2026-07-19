# nada-print — D21 Bluetooth Label Printer, Reverse-Engineered

This repo contains a python script based on instructions from the app "Nada Print" and provides a from-scratch Python client that talks to the Zhuhai Jiuyin D21 printer directly on linux. 

Code for this is entirely vibe-coded, as I had no interest reverse engineering an obfuscated chinese app for how to talk to this thing by hand. I provided the LLM the app, decompiler tools, and bluetooth HCI-Snoop captures from the app itself and let it do its thing. At least some vibecoded python wont try to harvest your data :)

## TL;DR
This tool requires a Linux OS
You'll also need to grab the Bluetooth address of the D21 printer. I only have one so I cant say if the address varies. replace it in the `mac=` line below.
Images are 384 pixels wide, height can vary. This will also scale them if they are the wrong size. 

basic setup:
```bash
pip install pybluez python-lzo numpy pillow

# printer must already be paired/bonded at the OS level first, e.g.:
#   bluetoothctl
#   > scan on
#   > pair AA:BB:CC:DD:EE:FF(replace this with your own)
#   > trust AA:BB:CC:DD:EE:FF(replace this with your own)

python3 image_print.py mac=AA:BB:CC:DD:EE:FF image=testimage.jpg
```

## Usage

This has a basic GUI mode
after installingthe needed libraries above, you can just run 
`python image_print.py` 
to access the UI. You'll still need the printer's bluetooth MAC though. 

### `image_print.py` — print any image

```bash
python3 image_print.py image=/path/to/file.png
python3 image_print.py image=/path/to/file.png copies=2
python3 image_print.py image=/path/to/file.png dither=false
python3 image_print.py image=/path/to/file.png mac=AA:BB:CC:DD:EE:FF width=384
```

Arguments (all `key=value`, all optional except `image`):

| Key | Default | Meaning |
|---|---|---|
| `image` | *(required)* | Path to the image file to print (any format Pillow supports; transparency is flattened onto white) |
| `mac` | `D5:E7:26:97:B9:0A` | Printer's Bluetooth MAC address |
| `copies` | `1` | Number of copies (clamped 1-4, matches the app's own clamp) |
| `width` | `384` | Printer dot width in pixels (384px = 48 bytes/row = the D21's 48mm width) |
| `dither` | `true` | `true` = Floyd-Steinberg error-diffusion dithering (better for photos/gradients); `false` = plain hard threshold at luma 128 (matches the original app's exact algorithm, no dithering) |
| `flag` | `true` | Passed through to the `c()` setup command — meaning unconfirmed from the capture, only ever observed as `true` |

The image is:
1. Flattened onto white (if it has transparency)
2. Resized to fit `width`, preserving aspect ratio
3. Grayscaled, then dithered/thresholded to 1-bit
4. Bit-packed (MSB-first, row-major, ink=1) using `numpy.packbits`
5. LZO-compressed in 4096-byte chunks with 3-byte length prefixes
6. Wrapped in the `1D 76 30 00 ...` header
7. Sent through the connect → begin-print → setup → image → wait-for-complete sequence



## The protocol, in brief

Full ai generated details, byte tables, and the annotated capture trace are in
**`app-discovery.txt`** — this is just the ai summary.

- **Transport**: Classic Bluetooth SPP over RFCOMM (not BLE — the app also
  has unrelated BLE scanning code elsewhere, which is a red herring for
  this particular link). SDP advertises RFCOMM channel 1, service name
  `JL_SPP` (Jieli BT chipset).
- **Device**: printer model "D21" (48mm label width, 384 dots wide,
  ~203 DPI / 0.125mm dot pitch).
- **Pairing**: the printer must already be bonded at the OS Bluetooth
  level (standard `bluetoothctl pair` + `trust`) — the app doesn't do
  anything special here, it relies on the existing OS-level bond.
- **Command framing** — outbound (phone → printer), three header families:
  - `1F 11 05 <opcode> [param]` — general status/config commands
  - `1B 4E 06 <opcode> <param>` — a second, smaller command family
  - `1D 76 30 00 <w_bytes LE16> <h LE16> <raster...>` — the image/print-data command
- **Response framing** — inbound (printer → phone): `1C <field_id> <payload...> 0D`
- **Print sequence** (the part that isn't obvious and is easy to get
  wrong — see "Lessons learned" below):
  1. `a()` = `1F 11 05 2F` ("begin print") → printer ACKs `1C 38 0D`
  2. `l(page)` + `b(copies)` + `c(flag)` setup commands
  3. the image packet
  4. printer sends `1C 0F 0C 0D` (print-complete) roughly ~10s later
     (the printer is physically feeding/printing during that gap)
- **Image format**: 1 bit/pixel, MSB-first, row-major, each row padded to
  a whole byte, where **bit=1 means "print ink here"** (dark pixel).
  Rasterization threshold in the original app: luma < 128 where
  `luma = 0.2126*R + 0.7152*G + 0.0722*B`.
- **Compression**: the raster is chunked into ≤4096-byte pieces, each
  piece compressed with plain **LZO1x** (`lzo1x_1_compress`, confirmed by
  symbol names in `libinstruction.so`), and each compressed chunk is
  prefixed with a 3-byte little-endian length before being concatenated
  after the header. No checksum/CRC exists anywhere in this protocol.

This was all confirmed by decompressing/reconstructing an actual captured
print packet in Python (`python-lzo`) and rendering it back into an image
— it decoded to a plain solid black rectangle, matching a trivial test
print, and matched byte-for-byte.



#### What size image actually gets sent to the printer

- **Width is always fixed** at the `width=` value (384px by default = the
  D21's physical dot width: 48mm label × ~203 DPI = 384 dots = 48
  bytes/row). Every input image is resized to exactly this width
  regardless of its original size/aspect ratio.
- **Height is not fixed and has no cap.** The input is resized to fit
  that fixed width while preserving its original aspect ratio, so a wide
  image ends up short and a tall image ends up long — whatever height
  results from the scale factor is sent as-is. The wire format's height
  field is 16-bit (so up to 65,535 rows is representable), but nothing in
  `image_print.py` enforces a smaller, more realistic limit.
- For reference, the one real, hardware-verified print job (the
  hardcoded packet in `test_image_only.py`) was **384 × 493px**
  (23,664 raw bytes, compressing to 371 bytes since it was a solid black
  rectangle).
- **Untested**: what happens with a very tall image (e.g. a long receipt-
  style label, or an accidentally huge multi-megapixel photo resized down
  to 384px wide but still thousands of rows tall). The printer's actual
  paper-feed/firmware limits, if any, were never captured or confirmed —
  only the protocol's own 16-bit field limit is known. A tall,
  low-compressibility image (e.g. a busy photo, vs. the trivial solid
  black test print) will also produce meaningfully more LZO-compressed
  chunks/RFCOMM traffic than anything actually exercised on real hardware
  so far.

## Dependencies

- `pybluez` — classic Bluetooth RFCOMM sockets (`import bluetooth`)
- `python-lzo` — LZO1x compression (wraps liblzo2, wire-compatible with
  the app's statically-linked miniLZO)
- `numpy` — fast bit-packing (`numpy.packbits`)
- `Pillow` — image loading, resizing, dithering

```bash
pip install pybluez python-lzo numpy pillow
```

You'll also need the printer already paired/bonded at the OS Bluetooth
level (e.g. via `bluetoothctl pair <mac>` and `trust <mac>`) — this
client, like the app, relies on the OS having already done the link-key
exchange; it doesn't implement pairing itself.