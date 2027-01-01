#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Serve the k3d viewer page and event data to browsers on the local network.

    python3 viewer/serve.py FOLDER [FOLDER ...] [--port 8443]
    python3 viewer/serve.py pilot=/big/disk/pilot-scene extra=/other/folder
    python3 viewer/serve.py                     # the same folders as the last time

The page is at https://<this machine>:8443/ . Each FOLDER is served under
/data/<name>/ , where <name> is the folder's own name (or the part before "=").
A folder that holds a scene file (JSON with a "k3d_scene" key, at the top or one
level down) is offered on the start page; with one scene the page opens it at once.

What it does, and does not do:

- HTTPS, because headset browsers only allow VR on a secure page. On first run it
  makes a self-signed certificate (kept in ~/.k3d-viewer, never in the repository),
  so the browser shows a warning once; see viewer/README.md for what to press.
- Range requests, so video and sound can be seeked.
- Serves only regular files inside the viewer folder and the folders named on the
  command line, with a known media extension. No listings, no hidden files, no
  links that lead outside, GET and HEAD only.
- Answers only clients on this machine or a private network address. Recordings
  are not to leave the local network. (--allow-public turns this check off.)
- The page gets a content security policy that forbids loading anything from
  another site, so nothing is fetched from the internet at run time.

Needs Python 3.8 or later. For the certificate: the `openssl` program, or the
Python package `cryptography`. Nothing else.

Under WSL with its default (NAT) networking, other devices cannot reach a server
inside WSL. Run this with a Python on the Windows side instead (Cygwin's is fine).
"""
import argparse
import datetime
import email.utils
import errno
import http.server
import ipaddress
import json
import os
import re
import socket
import ssl
import subprocess
import sys
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))

# Extension -> content type. Files with other extensions are not served.
TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".json": "application/json",
    ".vtt": "text/vtt; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".webm": "video/webm",
    ".m4a": "audio/mp4",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".ply": "application/octet-stream",
    ".splat": "application/octet-stream",
    ".seen": "application/octet-stream",
    ".bin": "application/octet-stream",
}

# What the viewer folder itself may serve (the page and its code, nothing else).
PAGE_TYPES = (".html", ".css", ".js", ".mjs", ".svg", ".png", ".txt")

CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; "
       "media-src 'self' blob:; connect-src 'self'; worker-src 'self' blob:; font-src 'self'; "
       "object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")

CHUNK = 256 * 1024
BAD_PART = re.compile(r'[\\:\x00-\x1f]')


def safe_parts(url_path):
    """Split the path of a URL into parts, or return None if any part is not a plain name."""
    path = urllib.parse.unquote(url_path)
    parts = [p for p in path.split("/") if p != ""]
    for p in parts:
        if p.startswith(".") or BAD_PART.search(p):
            return None
    return parts


class Jail:
    """One folder that may be served. Nothing outside it is ever opened."""

    def __init__(self, root, types=None):
        self.root = os.path.realpath(root)
        self.types = types

    def find(self, parts):
        """Path of the regular file named by the parts, or None."""
        if not parts:
            return None
        ext = os.path.splitext(parts[-1])[1].lower()
        if ext not in TYPES or (self.types is not None and ext not in self.types):
            return None
        real = os.path.realpath(os.path.join(self.root, *parts))
        try:
            inside = os.path.commonpath([real, self.root]) == self.root
        except ValueError:          # different drives
            inside = False
        if not inside or real == self.root or not os.path.isfile(real):
            return None
        return real


def parse_range(header, size):
    """Return (start, end) inclusive for one byte range, None for 'send it all',
    or 'bad' when the range cannot be met."""
    if not header:
        return None
    m = re.fullmatch(r"\s*bytes\s*=\s*(\d*)\s*-\s*(\d*)\s*", header)
    if not m:                       # several ranges or another unit: send the whole file
        return None
    first, last = m.group(1), m.group(2)
    if first == "" and last == "":
        return "bad"
    if first == "":                 # the last N bytes
        n = int(last)
        if n == 0:
            return "bad"
        return (max(0, size - n), size - 1)
    start = int(first)
    if start >= size:
        return "bad"
    end = size - 1 if last == "" else min(int(last), size - 1)
    if end < start:
        return "bad"
    return (start, end)


def find_scenes(mounts):
    """Scene files in the data folders: the top level and one level down."""
    out = []
    for name, jail in mounts.items():
        cands = []
        try:
            for entry in sorted(os.listdir(jail.root)):
                if entry.startswith("."):
                    continue
                full = os.path.join(jail.root, entry)
                if entry.lower().endswith(".json") and os.path.isfile(full):
                    cands.append([entry])
                elif os.path.isdir(full):
                    try:
                        for sub in sorted(os.listdir(full)):
                            if sub.lower().endswith(".json") and not sub.startswith("."):
                                cands.append([entry, sub])
                    except OSError:
                        pass
        except OSError:
            continue
        for parts in cands:
            path = jail.find(parts)
            if path is None or os.path.getsize(path) > 8 * 1024 * 1024:
                continue
            try:
                with open(path, "r", encoding="utf-8") as f:
                    doc = json.load(f)
            except (OSError, ValueError):
                continue
            if isinstance(doc, dict) and "k3d_scene" in doc and doc.get("listed", True):
                url = "/data/" + "/".join(urllib.parse.quote(p) for p in [name] + parts)
                out.append({"url": url, "title": str(doc.get("title") or parts[-1]),
                            "note": str(doc.get("note") or "")})
    return out


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "k3d-viewer"
    sys_version = ""
    timeout = 75

    def setup(self):
        if isinstance(self.request, ssl.SSLSocket):
            self.request.settimeout(15)
            self.request.do_handshake()     # in this client's own thread
        super().setup()

    def log_message(self, fmt, *args):
        if self.server.verbose:
            sys.stderr.write("%s %s\n" % (self.client_address[0], fmt % args))

    def plain(self, status, text, extra=None):
        body = (text + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self):
        self.answer()

    def do_HEAD(self):
        self.answer()

    def other(self):
        # Anything but GET and HEAD. Close, so an unread request body cannot be
        # taken for the next request.
        self.close_connection = True
        self.plain(405, "only GET and HEAD", {"Allow": "GET, HEAD", "Connection": "close"})

    do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_TRACE = do_CONNECT = other

    def answer(self):
        url_path = urllib.parse.urlsplit(self.path).path
        parts = safe_parts(url_path)
        if parts is None:
            return self.plain(403, "not allowed")
        if parts == ["scenes.json"]:
            return self.send_bytes(json.dumps({"scenes": find_scenes(self.server.mounts)}).encode("utf-8"),
                                   "application/json")
        if not parts:
            parts = ["index.html"]
        if parts[0] == "data":
            jail = self.server.mounts.get(parts[1]) if len(parts) > 2 else None
            path = jail.find(parts[2:]) if jail else None
        else:
            path = self.server.page.find(parts)
        if path is None:
            return self.plain(404, "not found")
        self.send_file(path)

    def common_headers(self, ctype):
        self.send_header("Content-Type", ctype)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-cache")
        if ctype.startswith("text/html"):
            self.send_header("Content-Security-Policy", CSP)

    def send_bytes(self, body, ctype):
        self.send_response(200)
        self.common_headers(ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_file(self, path):
        try:
            f = open(path, "rb")
        except OSError:
            return self.plain(404, "not found")
        with f:
            st = os.fstat(f.fileno())
            size = st.st_size
            ctype = TYPES[os.path.splitext(path)[1].lower()]
            etag = '"%x-%x"' % (size, int(st.st_mtime * 1000))
            rng = parse_range(self.headers.get("Range"), size)
            if_range = self.headers.get("If-Range")
            if rng not in (None, "bad") and if_range and if_range != etag:
                rng = None
            if rng is None and self.headers.get("If-None-Match") == etag:
                self.send_response(304)
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                return
            if rng == "bad":
                return self.plain(416, "range not satisfiable", {"Content-Range": "bytes */%d" % size})
            if rng is None:
                start, end = 0, size - 1
                self.send_response(200)
            else:
                start, end = rng
                self.send_response(206)
                self.send_header("Content-Range", "bytes %d-%d/%d" % (start, end, size))
            self.common_headers(ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("ETag", etag)
            self.send_header("Last-Modified", email.utils.formatdate(st.st_mtime, usegmt=True))
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            if self.command == "HEAD":
                return
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(CHUNK, left))
                if not chunk:
                    self.close_connection = True    # file shrank under us
                    break
                self.wfile.write(chunk)
                left -= len(chunk)


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64

    def __init__(self, address, mounts, page, context=None, local_only=True, verbose=False):
        self.mounts = mounts
        self.page = page
        self.context = context
        self.local_only = local_only
        self.verbose = verbose
        super().__init__(address, Handler)

    def get_request(self):
        sock, addr = self.socket.accept()
        if self.context is not None:
            # The handshake is done later, in the client's thread, so a slow or
            # silent client cannot hold up the others.
            sock = self.context.wrap_socket(sock, server_side=True, do_handshake_on_connect=False)
        return sock, addr

    def verify_request(self, request, client_address):
        if not self.local_only:
            return True
        ok = is_local(client_address[0])
        if not ok and self.verbose:
            sys.stderr.write("refused a client that is not on the local network: %s\n" % client_address[0])
        return ok

    def handle_error(self, request, client_address):
        # Browsers drop connections all the time (seeking, the certificate warning).
        exc = sys.exc_info()[1]
        if isinstance(exc, (ssl.SSLError, ConnectionError, socket.timeout, TimeoutError, BrokenPipeError)):
            if self.verbose:
                sys.stderr.write("%s: connection ended: %s\n" % (client_address[0], exc))
            return
        super().handle_error(request, client_address)


def is_local(address):
    """True for this machine and for private (home or office network) addresses."""
    try:
        ip = ipaddress.ip_address(address.split("%")[0])
    except ValueError:
        return False
    if getattr(ip, "ipv4_mapped", None):
        ip = ip.ipv4_mapped
    return ip.is_loopback or ip.is_link_local or (ip.is_private and not ip.is_unspecified)


def local_addresses():
    """IPv4 addresses of this machine that another device could use."""
    found = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.append(info[4][0])
    except OSError:
        pass
    try:                            # the address used for the default route; sends nothing
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.0.2.1", 9))
        found.append(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    out = []
    for a in found:
        if a not in out and not a.startswith("127.") and a != "0.0.0.0":
            out.append(a)
    return out


def in_wsl_nat():
    try:
        with open("/proc/version") as f:
            if "microsoft" not in f.read().lower():
                return False
    except OSError:
        return False
    return all(a.startswith("172.") for a in local_addresses())


def make_certificate(cert_file, key_file, addresses):
    """Make a self-signed certificate for this machine's names and addresses."""
    names = ["localhost", socket.gethostname()]
    ips = ["127.0.0.1"] + list(addresses)
    san = ",".join(["DNS:" + n for n in names if n] + ["IP:" + a for a in ips])
    os.makedirs(os.path.dirname(cert_file), exist_ok=True)
    try:
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
             "-nodes", "-keyout", key_file, "-out", cert_file, "-days", "820",
             "-subj", "/CN=k3d viewer (self-signed)",
             "-addext", "subjectAltName=" + san,
             "-addext", "basicConstraints=critical,CA:FALSE",
             "-addext", "keyUsage=critical,digitalSignature",
             "-addext", "extendedKeyUsage=serverAuth"],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
        made = "openssl"
    except (OSError, subprocess.SubprocessError) as first:
        try:
            from cryptography import x509
            from cryptography.hazmat.primitives import hashes, serialization
            from cryptography.hazmat.primitives.asymmetric import ec
            from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
        except ImportError:
            detail = getattr(first, "stderr", b"") or str(first).encode()
            sys.exit("serve.py: cannot make a certificate. Install the `openssl` program or the Python\n"
                     "package `cryptography`, or give --cert and --key.\n" + detail.decode("utf-8", "replace")[-400:])
        key = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "k3d viewer (self-signed)")])
        now = datetime.datetime.now(datetime.timezone.utc)
        alt = [x509.DNSName(n) for n in names if n] + [x509.IPAddress(ipaddress.ip_address(a)) for a in ips]
        cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
                .public_key(key.public_key()).serial_number(x509.random_serial_number())
                .not_valid_before(now - datetime.timedelta(days=1))
                .not_valid_after(now + datetime.timedelta(days=820))
                .add_extension(x509.SubjectAlternativeName(alt), critical=False)
                .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
                .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
                .sign(key, hashes.SHA256()))
        with open(key_file, "wb") as f:
            f.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                      serialization.NoEncryption()))
        with open(cert_file, "wb") as f:
            f.write(cert.public_bytes(serialization.Encoding.PEM))
        made = "the cryptography package"
    try:
        os.chmod(key_file, 0o600)
    except OSError:
        pass
    return made


def tls_context(cert_dir, cert=None, key=None, quiet=False):
    if cert is None:
        cert = os.path.join(cert_dir, "cert.pem")
        key = os.path.join(cert_dir, "key.pem")
        old = os.path.exists(cert) and time.time() - os.path.getmtime(cert) > 800 * 86400
        if old or not (os.path.exists(cert) and os.path.exists(key)):
            made = make_certificate(cert, key, local_addresses())
            if not quiet:
                print("Made a self-signed certificate with %s: %s" % (made, cert))
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(cert, key)
    return ctx


def mount_folders(specs):
    mounts = {}
    for spec in specs:
        name = None
        path = spec
        m = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)=(.+)$", spec)
        if m and not os.path.exists(spec):
            name, path = m.group(1), m.group(2)
        if not os.path.isdir(path):
            sys.exit("serve.py: not a folder: %s" % path)
        if name is None:
            base = os.path.basename(os.path.realpath(path)) or "data"
            name = re.sub(r"[^A-Za-z0-9._-]", "_", base).lstrip(".") or "data"
        base, n = name, 1
        while name in mounts:
            n += 1
            name = "%s-%d" % (base, n)
        mounts[name] = Jail(path)
    return mounts


def make_server(folders, port=8443, bind="0.0.0.0", use_tls=True, cert_dir=None, cert=None, key=None,
                local_only=True, verbose=False, quiet=False):
    """Build the server (used by main and by the test)."""
    mounts = mount_folders(folders)
    page = Jail(HERE, PAGE_TYPES)
    context = None
    if use_tls:
        context = tls_context(cert_dir or os.path.join(os.path.expanduser("~"), ".k3d-viewer"), cert, key, quiet)
    return Server((bind, port), mounts, page, context, local_only, verbose)


def remembered(cert_dir):
    """File that keeps the folders of the last start, beside the certificate."""
    return os.path.join(cert_dir or os.path.join(os.path.expanduser("~"), ".k3d-viewer"), "folders.json")


def last_folders(cert_dir):
    """The folders served the last time that are still there, as on the command line."""
    try:
        with open(remembered(cert_dir), encoding="utf-8") as f:
            known = [str(x) for x in json.load(f)]
    except (OSError, ValueError, TypeError):
        return []
    return [x for x in known if os.path.isdir(x.partition("=")[2])]


def remember_folders(cert_dir, mounts):
    path = remembered(cert_dir)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(["%s=%s" % (name, jail.root) for name, jail in mounts.items()], f, indent=1)
    except OSError as e:
        print("(could not remember the folders for next time: %s)" % e, file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description="Serve the k3d viewer and event data on the local network.")
    ap.add_argument("folders", nargs="*", metavar="FOLDER", help="data folder, or NAME=FOLDER (default: the same as the last time)")
    ap.add_argument("--port", type=int, default=8443)
    ap.add_argument("--bind", default="0.0.0.0", help="address to listen on (default: all IPv4 interfaces)")
    ap.add_argument("--cert-dir", default=None, help="where the self-signed certificate is kept (default ~/.k3d-viewer)")
    ap.add_argument("--cert", help="use this certificate (PEM) instead of a self-signed one")
    ap.add_argument("--key", help="private key for --cert")
    ap.add_argument("--http", action="store_true", help="plain HTTP (VR then works only from this machine itself)")
    ap.add_argument("--allow-public", action="store_true", help="also answer clients that are not on a private network")
    ap.add_argument("--verbose", action="store_true", help="log every request")
    args = ap.parse_args()
    if bool(args.cert) != bool(args.key):
        ap.error("--cert and --key go together")
    if not os.path.exists(os.path.join(HERE, "vendor", "three", "three.module.js")):
        print("The 3D engine is missing. Run:  sh %s" % os.path.join(HERE, "get_vendor.sh"), file=sys.stderr)
        return 1
    folders = args.folders or last_folders(args.cert_dir)
    if not folders:
        ap.error("name the folder that holds the scene (next time it is remembered)")
    try:
        server = make_server(folders, args.port, args.bind, not args.http, args.cert_dir, args.cert, args.key,
                             not args.allow_public, args.verbose)
    except OSError as e:
        if e.errno not in (errno.EADDRINUSE, errno.EACCES):
            raise
        print("Port %d is taken, most likely by a viewer that is already running. Use that one, stop it, or add --port 8444." % args.port,
              file=sys.stderr)
        return 1
    if args.folders:
        remember_folders(args.cert_dir, server.mounts)
    scheme = "http" if args.http else "https"
    print("Serving the viewer and %d data folder(s):" % len(server.mounts))
    for name, jail in server.mounts.items():
        print("  /data/%s/  <-  %s" % (name, jail.root))
    scenes = find_scenes(server.mounts)
    for s in scenes:
        print("  scene: %s  (%s)" % (s["title"], s["url"]))
    if not scenes:
        print("  (no scene file found in these folders)")
    print("Open on this machine:   %s://localhost:%d/" % (scheme, args.port))
    for a in local_addresses():
        print("Open on the headset:    %s://%s:%d/" % (scheme, a, args.port))
    if in_wsl_nat():
        print("Note: this is WSL with NAT networking. Other devices cannot reach these addresses.\n"
              "      Run serve.py with a Python on the Windows side to reach it from a headset.")
    if not args.http:
        print("The browser will warn about the certificate once: choose Advanced, then Proceed.")
    print("Ctrl-C stops the server.")
    sys.stdout.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
