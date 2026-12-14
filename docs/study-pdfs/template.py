"""HTML/CSS + inline SVG template matching CMU 10-411 Week 1 reference PDF design."""
from __future__ import annotations
from html import escape
import os, pathlib, re, subprocess, tempfile

CSS = r"""
@page { size: 8.5in 11in; margin: 0; }
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; background: #fff; color: #1a1c1e; -webkit-print-color-adjust: exact; print-color-adjust: exact; }

.page {
  width: 8.5in; height: 11in;
  padding: 0.48in 0.64in 0.44in 0.64in;
  display: flex; flex-direction: column;
  page-break-after: always; break-after: page;
  overflow: hidden;
  font-family: 'Noto Serif', 'Liberation Serif', Georgia, serif;
  font-size: 9.05pt; line-height: 1.33;
}
.page:last-child { page-break-after: auto; break-after: auto; }

/* Running header & footer */
.hdr {
  display: flex; justify-content: space-between; align-items: baseline;
  font-family: 'Noto Sans', 'Liberation Sans', sans-serif;
  font-size: 9.1pt; padding-bottom: 4.5pt; margin-bottom: 13pt;
  border-bottom: 0.65pt solid #d2d7dd; color: #3a3f45;
}
.hdr .cnum { color: #14686f; font-weight: 700; margin-right: 4pt; }
.hdr .right { color: #555b63; }
.hdr .slash { color: #a0a6ae; margin: 0 4pt; }

.body { flex: 1; display: flex; flex-direction: column; }

.ftr {
  display: flex; justify-content: space-between; align-items: baseline;
  font-family: 'Noto Sans', 'Liberation Sans', sans-serif;
  font-size: 8.2pt; color: #646a72;
  padding-top: 4.5pt; margin-top: 8pt;
  border-top: 0.65pt solid #d2d7dd;
}
.ftr .slash { color: #a0a6ae; margin: 0 3.5pt; }

/* Headings */
h1 {
  font-family: 'Noto Sans', 'Liberation Sans', sans-serif;
  font-size: 20.5pt; font-weight: 700; line-height: 1.12;
  color: #111315; margin: 0 0 3pt 0; letter-spacing: -0.015em;
}
.subtitle { font-size: 9.2pt; color: #5e646c; margin: 0 0 9.5pt 0; }
h2 {
  font-family: 'Noto Sans', 'Liberation Sans', sans-serif;
  font-size: 11pt; font-weight: 700; color: #111315;
  margin: 9.5pt 0 4pt 0; line-height: 1.2;
}
p { margin: 0 0 5pt 0; }

/* Monospace & inline tokens */
code, .m {
  font-family: 'JetBrainsMono NF', 'Liberation Mono', monospace;
  font-size: 8.15pt;
  font-variant-ligatures: none; font-feature-settings: "liga" 0, "calt" 0;
}
pre { font-variant-ligatures: none; font-feature-settings: "liga" 0, "calt" 0; }
.math { font-style: italic; }

/* Dark hero banner (exact week1.pdf aesthetic) */
.hero {
  background: #1d2124; color: #e2e6ea;
  padding: 10pt 13pt 10.5pt 13pt; margin: 0 0 8.5pt 0;
  display: grid; grid-template-columns: 1.18fr 1fr; gap: 14pt; align-items: start;
}
.hero-label {
  font-family: 'Noto Sans', 'Liberation Sans', sans-serif;
  font-size: 7.3pt; font-weight: 600; letter-spacing: 0.06em;
  color: #939ca6; text-transform: uppercase; margin-bottom: 6pt;
}
.hero pre {
  margin: 0; font-family: 'JetBrainsMono NF', 'Liberation Mono', monospace;
  font-size: 8.15pt; line-height: 1.52; white-space: pre;
}
.hero-svg { display: flex; align-items: center; justify-content: flex-start; }
.hero-svg svg { display: block; max-width: 100%; height: auto; }

/* Exact 10-411.com UIR highlight palette */
.u-ref { color: #a0a6b8; }
.u-alu { color: #ffffc0; }
.u-ext { color: #adc3e8; }
.u-par { color: #2aa3aa; }
.u-cal { color: #00b7c8; }
.u-asr { color: #cccccc; }
.u-ld  { color: #ffc0c0; }
.u-st  { color: #87ceeb; }
.u-mv  { color: #d8f9e4; }
.u-rg  { color: #c8a0e0; }
.u-gl  { color: #5b9bff; }
.u-lc  { color: #61d6d6; }
.u-af  { color: #c8b29b; }
.u-en  { color: #a89f96; }
.u-rd  { color: #ff6666; }
.u-gr  { color: #ffbd73; }
.u-br  { color: #ffd700; }
.u-ct  { color: #b5cea8; }
.u-kw  { color: #8a9099; }
.u-dt  { color: #4ec9b0; }
.u-cm  { color: #6a9955; }

/* Booktabs tables */
table { width: 100%; border-collapse: collapse; margin: 3pt 0 5.5pt 0; }
thead tr { border-top: 1.15pt solid #1a1c1e; border-bottom: 0.6pt solid #3a3f45; }
tbody tr:last-child { border-bottom: 1.15pt solid #1a1c1e; }
th {
  font-family: 'Noto Sans', 'Liberation Sans', sans-serif;
  font-size: 8.4pt; font-weight: 700; text-align: left; color: #111;
  padding: 3pt 7pt 3pt 0; vertical-align: bottom;
}
td {
  font-size: 8.55pt; line-height: 1.3; text-align: left; vertical-align: top;
  padding: 2.5pt 7pt 2.5pt 0;
}
th:last-child, td:last-child { padding-right: 0; }
.num { text-align: right; white-space: nowrap; }
.sep td { padding-top: 5.5pt; }
.subrule td { border-top: 0.45pt solid #d5d9df; padding-top: 3.5pt; }

/* Opcode pill badges (exact week1.pdf Page 2 style) */
.op {
  display: inline-block; padding: 0.4pt 3.8pt;
  font-family: 'JetBrainsMono NF', 'Liberation Mono', monospace;
  font-size: 7.9pt; font-weight: 700; color: #111;
  border-radius: 1.5pt; line-height: 1.25; white-space: nowrap;
}
.op-const   { background: #e3e6ea; }
.op-param   { background: #8eb2b8; }
.op-extern  { background: #c3d6f2; }
.op-call    { background: #6ad4e2; }
.op-mv      { background: #d8f9e4; }
.op-alu     { background: #fbf6b4; }
.op-load    { background: #ffd2d2; }
.op-store   { background: #b6e0f7; }
.op-after   { background: #ded4c9; }
.op-range   { background: #e2cbf5; }
.op-reduce  { background: #ffb5b5; }
.op-grad    { background: #ffe0b5; }
.op-barrier { background: #b8f0f0; }
.op-device  { background: #c9dbff; }
.op-assert  { background: #d8dade; }

/* Key-value definition grid (top of Page 2 like week1.pdf) */
.defs {
  display: grid; grid-template-columns: 74pt 1fr; gap: 1.5pt 10pt;
  margin: 0 0 6pt 0; font-size: 8.55pt; line-height: 1.32;
}
.defs .dk { font-family: 'Noto Sans', 'Liberation Sans', sans-serif; font-weight: 700; color: #111; }
.defs .dk.m { font-family: 'JetBrainsMono NF', 'Liberation Mono', monospace; font-size: 8.1pt; }

/* Two-column grammar / layout helper */
.cols2 { display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 14pt; align-items: start; margin: 2pt 0 5pt 0; }
.cols2-eq { display: grid; grid-template-columns: 1fr 1fr; gap: 16pt; align-items: start; }

/* Bottom callout panels */
.panel {
  background: #f2f3f5; padding: 7.5pt 10pt; margin-top: auto;
  font-size: 8.45pt; line-height: 1.34;
}
.panel h3 {
  font-family: 'Noto Sans', 'Liberation Sans', sans-serif;
  font-size: 8.8pt; font-weight: 700; color: #111; margin: 0 0 3.5pt 0;
}
.panel pre {
  margin: 2pt 0 0 0; font-family: 'JetBrainsMono NF', 'Liberation Mono', monospace;
  font-size: 7.9pt; line-height: 1.42; color: #222; white-space: pre;
}
.muted { color: #5f666e; }
.small { font-size: 8.15pt; }
.tight { margin-bottom: 2.5pt; }

/* Mini inline table inside bottom panels */
table.mini { margin: 3pt 0 0 0; }
table.mini thead tr { border-top: none; border-bottom: 0.5pt solid #888; }
table.mini tbody tr:last-child { border-bottom: none; }
table.mini th { font-size: 8pt; padding: 1.5pt 6pt 1.5pt 0; }
table.mini td { font-size: 8.1pt; padding: 1.5pt 6pt 1.5pt 0; }

/* Annotated token row (like "One binding" on week1.pdf p1) */
.annot { display: inline-flex; gap: 8pt; margin-top: 4pt; align-items: flex-start; }
.annot .tok { display: flex; flex-direction: column; align-items: center; }
.annot .tok .t { font-family: 'JetBrainsMono NF', 'Liberation Mono', monospace; font-size: 8.3pt; }
.annot .tok .k { font-family: 'Noto Sans', 'Liberation Sans', sans-serif; font-size: 6.8pt; color: #666; margin-top: 2pt; letter-spacing: 0.04em; }
"""

OP_CLASS = {
  "const": "op-const",
  "param": "op-param",
  "extern": "op-extern", "buffer": "op-extern", "alloc": "op-extern", "local": "op-extern",
  "call": "op-call", "kernel": "op-call", "jit": "op-call",
  "stack": "op-mv", "index": "op-mv", "shrink": "op-mv", "expand": "op-mv",
  "reshape": "op-mv", "permute": "op-mv", "pad": "op-mv", "flip": "op-mv",
  "stage": "op-mv", "contiguous": "op-mv", "gather": "op-mv", "swizzle": "op-mv",
  "cast": "op-alu", "add": "op-alu", "mul": "op-alu", "max": "op-alu", "min": "op-alu",
  "div": "op-alu", "mod": "op-alu", "xor": "op-alu", "shl": "op-alu", "cmplt": "op-alu",
  "where": "op-alu", "recip": "op-alu", "bitcast": "op-alu", "sub": "op-alu",
  "exp2": "op-alu", "log2": "op-alu", "sqrt": "op-alu", "sin": "op-alu",
  "load": "op-load",
  "store": "op-store", "assign": "op-store", "copy": "op-store", "cp.async": "op-store",
  "after": "op-after", "end": "op-after",
  "range": "op-range", "var": "op-range", "split": "op-range", "reorder": "op-range",
  "unroll": "op-range", "upcast": "op-range", "bind": "op-range",
  "reduce": "op-reduce", "wmma": "op-reduce", "mma.sync": "op-reduce",
  "gradient": "op-grad", "detach": "op-grad",
  "barrier": "op-barrier", "sync": "op-barrier", "ldmatrix": "op-barrier",
  "shard": "op-device", "device": "op-device", "redistribute": "op-device",
  "allreduce": "op-device", "allgather": "op-device", "reduce_scatter": "op-device",
  "assert": "op-assert", "prove": "op-assert", "verify": "op-assert", "bench": "op-assert",
}

def op_pill(name: str, cls: str | None = None) -> str:
  c = cls or OP_CLASS.get(name, "op-const")
  return f'<span class="op {c}">{escape(name)}</span>'

# Syntax highlighter for UIR lines in the dark hero card
_UIR_OP_CLS = {
  "param": "u-par", "extern": "u-ext", "buffer": "u-ext", "alloc": "u-ext",
  "call": "u-cal", "assert": "u-asr", "prove": "u-asr",
  "load": "u-ld", "store": "u-st", "copy": "u-st", "assign": "u-st",
  "index": "u-mv", "stack": "u-mv", "shrink": "u-mv", "expand": "u-mv",
  "reshape": "u-mv", "permute": "u-mv", "pad": "u-mv", "stage": "u-mv", "flip": "u-mv",
  "range": "u-rg", "var": "u-rg", "after": "u-af", "end": "u-en",
  "reduce": "u-rd", "wmma": "u-rd", "gradient": "u-gr", "detach": "u-gr",
  "barrier": "u-lc", "shard": "u-gl", "allreduce": "u-gl", "redistribute": "u-gl",
  "add": "u-alu", "sub": "u-alu", "mul": "u-alu", "div": "u-alu", "mod": "u-alu",
  "max": "u-alu", "min": "u-alu", "xor": "u-alu", "shl": "u-alu", "cmplt": "u-alu",
  "cmpeq": "u-alu", "where": "u-alu", "cast": "u-alu", "recip": "u-alu",
  "bitcast": "u-alu", "exp2": "u-alu", "log2": "u-alu", "sqrt": "u-alu", "sin": "u-alu",
}
_TOK_RE = re.compile(
  r"(?P<cm>#.*$)"
  r"|(?P<kv>\b[a-zA-Z_]\w*=\S+)"
  r"|(?P<ref>%[A-Za-z0-9_]+)"
  r"|(?P<br>[\[\](){}])"
  r"|(?P<num>-?(?:0x[0-9a-fA-F]+|\d+\.\d*|\d+)|\b(?:true|false)\b)"
  r"|(?P<id>\b[A-Za-z_][A-Za-z0-9_.]*\b)"
)

def hl_uir(code: str) -> str:
  out_lines = []
  for line in code.strip("\n").splitlines():
    pos, parts = 0, []
    for m in _TOK_RE.finditer(line):
      if m.start() > pos: parts.append(escape(line[pos:m.start()]))
      pos = m.end()
      g = m.lastgroup
      t = m.group()
      if g == "cm": parts.append(f'<span class="u-cm">{escape(t)}</span>')
      elif g == "ref": parts.append(f'<span class="u-ref">{escape(t)}</span>')
      elif g == "br": parts.append(f'<span class="u-br">{escape(t)}</span>')
      elif g == "num": parts.append(f'<span class="u-ct">{escape(t)}</span>')
      elif g == "kv":
        k, v = t.split("=", 1)
        vc = "u-ct" if re.fullmatch(r"-?\d+", v) else (
             "u-gl" if v == "GLOBAL" else (
             "u-lc" if v == "LOCAL" else (
             "u-alu" if v in ("add", "mul", "max", "min") else (
             "u-dt" if v in ("i32", "f32", "f16", "bf16", "bool", "ALU", "GPU", "CPU", "LOOP", "UPCAST", "THREAD", "REG", "SHARED") else "u-ct"))))
        parts.append(f'<span class="u-kw">{escape(k)}</span>=<span class="{vc}">{escape(v)}</span>')
      elif g == "id":
        if t in _UIR_OP_CLS: parts.append(f'<span class="{_UIR_OP_CLS[t]}">{escape(t)}</span>')
        elif t in ("GLOBAL", "DEVICE"): parts.append(f'<span class="u-gl">{escape(t)}</span>')
        elif t in ("LOCAL", "SHARED"): parts.append(f'<span class="u-lc">{escape(t)}</span>')
        elif t in ("i32", "f32", "f16", "bf16", "bool", "ALU", "GPU", "CPU"): parts.append(f'<span class="u-dt">{escape(t)}</span>')
        else: parts.append(escape(t))
    if pos < len(line): parts.append(escape(line[pos:]))
    out_lines.append("".join(parts))
  return "\n".join(out_lines)

class DarkSVG:
  """Minimal dark-background graph diagram matching week1.pdf's hero card."""
  def __init__(self, w: int = 310, h: int = 92):
    self.w, self.h, self.els = w, h, []
    self._markers: set[str] = set()
  def _mk(self, color: str) -> str:
    mid = "m" + color.strip("#")
    if mid not in self._markers:
      self._markers.add(mid)
      self.els.insert(0, f'<defs><marker id="{mid}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto">'
                         f'<path d="M0,1 L7,4 L0,7 z" fill="{color}"/></marker></defs>')
    return f' marker-end="url(#{mid})"'
  def box(self, x, y, w, h, label, stroke="#9aa3ad", fill="#252a2e", text="#edf1f5", size=9.2, sub=None):
    self.els.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}" stroke-width="1"/>')
    if sub:
      self.els.append(f'<text x="{x+w/2}" y="{y+h/2-2.5}" fill="{text}" font-family="JetBrainsMono NF, Liberation Mono, monospace" font-size="{size}" text-anchor="middle">{escape(label)}</text>')
      self.els.append(f'<text x="{x+w/2}" y="{y+h/2+8.5}" fill="#9aa3ad" font-family="Noto Sans, Liberation Sans, sans-serif" font-size="7.3" text-anchor="middle">{escape(sub)}</text>')
    elif "\n" in label:
      lines = label.split("\n")
      lh = size * 1.38
      y0 = y + h / 2 - (len(lines) - 1) * lh / 2 + size * 0.34
      for i, ln in enumerate(lines):
        self.els.append(f'<text x="{x+7}" y="{y0 + i*lh:.1f}" fill="{text}" font-family="JetBrainsMono NF, Liberation Mono, monospace" font-size="{size}" xml:space="preserve">{escape(ln)}</text>')
    else:
      self.els.append(f'<text x="{x+w/2}" y="{y+h/2+3.2}" fill="{text}" font-family="JetBrainsMono NF, Liberation Mono, monospace" font-size="{size}" text-anchor="middle">{escape(label)}</text>')
  def arrow(self, x1, y1, x2, y2, color="#8b949e", dash=None, label=None, lx=None, ly=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    self.els.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="1.15"{d}{self._mk(color)}/>')
    if label:
      tx = lx if lx is not None else (x1 + x2) / 2
      ty = ly if ly is not None else (y1 + y2) / 2 - 4
      self.els.append(f'<text x="{tx}" y="{ty}" fill="{color}" font-family="Noto Sans, Liberation Sans, sans-serif" font-size="7.4" text-anchor="middle">{escape(label)}</text>')
  def path(self, pts, color="#8b949e", dash=None, head=True):
    d = " ".join(("M" if i == 0 else "L") + f"{x},{y}" for i, (x, y) in enumerate(pts))
    ds = f' stroke-dasharray="{dash}"' if dash else ""
    mk = self._mk(color) if head else ""
    self.els.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.15"{ds}{mk}/>')
  def text(self, x, y, s, color="#9aa3ad", size=7.8, anchor="middle", mono=False):
    ff = "JetBrainsMono NF, Liberation Mono, monospace" if mono else "Noto Sans, Liberation Sans, sans-serif"
    self.els.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="{ff}" font-size="{size}" text-anchor="{anchor}">{escape(s)}</text>')
  def render(self) -> str:
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}">' + "".join(self.els) + "</svg>"

def render_week_html(week: int, page1_html: str, page2_html: str) -> str:
  w0 = f"{week:02d}"
  def page(body: str, num: int) -> str:
    return f"""
<section class="page">
  <header class="hdr">
    <div><span class="cnum">10-411</span>Compilers for Machine Learning</div>
    <div class="right">Spring 2027<span class="slash">/</span>Week {w0}</div>
  </header>
  <div class="body">{body}</div>
  <footer class="ftr">
    <div>10-411<span class="slash">/</span>Week {week} reference</div>
    <div>{num} / 2</div>
  </footer>
</section>"""
  return f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{page(page1_html, 1)}{page(page2_html, 2)}</body></html>"

def html_to_pdf(html: str, out_pdf: pathlib.Path) -> None:
  out_pdf.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(prefix="uc_pdf_") as td:
    html_path = pathlib.Path(td) / "doc.html"
    html_path.write_text(html, encoding="utf-8")
    env = dict(os.environ)
    env["HOME"] = td
    env["XDG_CONFIG_HOME"] = f"{td}/.config"
    env["XDG_CACHE_HOME"] = f"{td}/.cache"
    cmd = [
      "/usr/bin/chromium", "--headless", "--no-sandbox", "--disable-gpu",
      "--disable-crash-reporter", "--disable-dev-shm-usage",
      f"--user-data-dir={td}/profile", "--no-pdf-header-footer",
      f"--print-to-pdf={out_pdf}", html_path.as_uri(),
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0 or not out_pdf.exists():
      raise RuntimeError(f"Chromium PDF failed for {out_pdf}: {res.stderr}")
