#!/usr/bin/env python3
"""Translator probe server. Run in Termux on the phone:  python probe_server.py

Listens on 127.0.0.1:8765 (whitelisted in the Hub app) and 127.0.0.1:8766 (NOT whitelisted).
  GET  /ping          -> {"pong": true, "port": ...}   (CORS open)
  POST /report        -> saves the probe's JSON results to probe-report-<time>.json
  WS   /ws            -> echoes every frame
  WS   /audio?src=..  -> appends binary frames to probe-audio-<src>-<time>.raw (+ prints stats)
Stdlib only; the minimal WebSocket code handles unfragmented frames, which is all the probe sends.
"""
import asyncio, base64, hashlib, json, struct, sys, time, os
sys.stdout.reconfigure(line_buffering=True)

HOST = "127.0.0.1"
PORTS = (8765, 8766)
OUT = os.path.expanduser("~/probe-results")
CORS = ("Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Private-Network: true\r\n")
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def stamp():
    return time.strftime("%Y%m%d-%H%M%S")


async def read_frame(r):
    b1, b2 = await r.readexactly(2)
    op, n = b1 & 0x0F, b2 & 0x7F
    if n == 126:
        n = struct.unpack("!H", await r.readexactly(2))[0]
    elif n == 127:
        n = struct.unpack("!Q", await r.readexactly(8))[0]
    mask = await r.readexactly(4) if b2 & 0x80 else b"\0\0\0\0"
    data = bytearray(await r.readexactly(n))
    for i in range(n):
        data[i] ^= mask[i % 4]
    return op, bytes(data)


def frame(op, data):
    n = len(data)
    if n < 126:
        head = struct.pack("!BB", 0x80 | op, n)
    elif n < 65536:
        head = struct.pack("!BBH", 0x80 | op, 126, n)
    else:
        head = struct.pack("!BBQ", 0x80 | op, 127, n)
    return head + data


async def websocket(r, w, path, port, headers):
    key = headers.get("sec-websocket-key", "")
    accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode()).digest()).decode()
    w.write(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
             f"Sec-WebSocket-Accept: {accept}\r\n\r\n").encode())
    await w.drain()
    print(f"[{port}] WS open {path} origin={headers.get('origin')}")
    audio, frames, total, t0 = None, 0, 0, time.time()
    if path.startswith("/audio"):
        src = path.split("src=")[-1] if "src=" in path else "unknown"
        fn = os.path.join(OUT, f"probe-audio-{src}-{stamp()}.raw")
        audio = open(fn, "wb")
    try:
        while True:
            op, data = await read_frame(r)
            if op == 8:  # close
                w.write(frame(8, b""))
                break
            if op == 9:  # ping
                w.write(frame(10, data))
            elif audio:
                audio.write(data)
                frames += 1
                total += len(data)
            else:
                w.write(frame(op, data))
            await w.drain()
    except (asyncio.IncompleteReadError, ConnectionError):
        pass
    finally:
        if audio:
            audio.close()
            secs = max(time.time() - t0, 0.001)
            print(f"[{port}] audio saved {audio.name}: {frames} frames, {total} bytes, ~{total / secs:.0f} B/s")
            print("   play it on ops: ffplay -f s16le -ar 16000 -ac 1 <file>  (try other -ar values if it sounds wrong)")
        print(f"[{port}] WS closed {path}")


async def handle(r, w, port):
    try:
        req = (await r.readline()).decode(errors="replace").split()
        if len(req) < 2:
            return
        method, path = req[0], req[1]
        headers = {}
        while True:
            line = (await r.readline()).decode(errors="replace").strip()
            if not line:
                break
            k, _, v = line.partition(":")
            headers[k.strip().lower()] = v.strip()
        print(f"[{port}] {method} {path} origin={headers.get('origin')}")
        if headers.get("upgrade", "").lower() == "websocket":
            return await websocket(r, w, path, port, headers)
        body = b""
        if method == "POST":
            body = await r.readexactly(int(headers.get("content-length", "0")))
        if method == "OPTIONS":
            status, out = "204 No Content", b""
        elif path.startswith("/ping"):
            status, out = "200 OK", json.dumps({"pong": True, "port": port, "t": time.time()}).encode()
        elif path.startswith("/report") and method == "POST":
            fn = os.path.join(OUT, f"probe-report-{stamp()}.json")
            with open(fn, "wb") as f:
                f.write(body)
            print(f"[{port}] REPORT saved {fn}\n{body.decode(errors='replace')}")
            status, out = "200 OK", b'{"saved": true}'
        else:
            status, out = "404 Not Found", b"{}"
        w.write((f"HTTP/1.1 {status}\r\n{CORS}Content-Type: application/json\r\n"
                 f"Content-Length: {len(out)}\r\nConnection: close\r\n\r\n").encode() + out)
        await w.drain()
    except Exception as e:  # keep serving whatever the client does
        print(f"[{port}] error: {e!r}")
    finally:
        w.close()


async def main():
    os.makedirs(OUT, exist_ok=True)
    servers = [await asyncio.start_server(lambda r, w, p=p: handle(r, w, p), HOST, p) for p in PORTS]
    print(f"probe server on {HOST}:{PORTS}; results go to {OUT}. Ctrl+C to stop.")
    await asyncio.gather(*(s.serve_forever() for s in servers))


if __name__ == "__main__":
    asyncio.run(main())
