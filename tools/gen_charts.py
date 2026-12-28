#!/usr/bin/env python3
"""Generate light and dark SVG bar charts for README.md."""
import html
import os

THEMES = {
    "light": {
        "bg": "#ffffff",
        "card": "#f6f8fa",
        "border": "#d0d7de",
        "text": "#1f2328",
        "muted": "#59636e",
        "blue": "#0969da",
        "green": "#1a7f37",
        "amber": "#bf8700",
        "grey": "#6e7781",
        "badge": "#0550ae",
    },
    "dark": {
        "bg": "#0d1117",
        "card": "#161b22",
        "border": "#30363d",
        "text": "#e6edf3",
        "muted": "#8b949e",
        "blue": "#58a6ff",
        "green": "#3fb950",
        "amber": "#d29922",
        "grey": "#8b949e",
        "badge": "#79c0ff",
    },
}

FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


def esc(s):
    return html.escape(str(s), quote=True)


def svg_header(w, h, t):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">',
        f'  <rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" fill="{t["bg"]}" stroke="{t["border"]}" stroke-width="1"/>',
    ]


def text_el(x, y, s, size, weight, color, anchor="start"):
    return (
        f'  <text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" '
        f'font-size="{size}" font-weight="{weight}" fill="{color}" '
        f'text-anchor="{anchor}">{esc(s)}</text>'
    )


def legend_row(items, y, t):
    out = []
    x = 22.0
    for color_key, label in items:
        out.append(f'  <rect x="{x:.1f}" y="{y:.1f}" width="11" height="11" rx="2.5" fill="{t[color_key]}"/>')
        out.append(text_el(x + 16.0, y + 9.0, label, 11.5, 500, t["muted"]))
        x += 16.0 + len(label) * 6.5 + 18.0
    return out


def render_panel(px, py, pw, ph, title, rows, max_val, bar_max_w, label_w, t, fmt):
    out = [
        f'  <rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="{t["card"]}" stroke="{t["border"]}" stroke-width="1"/>',
        text_el(px + 14.0, py + 22.0, title, 12.5, 600, t["text"]),
    ]
    n = len(rows)
    top = py + 38.0
    slot_h = (ph - 46.0) / n
    bar_h = 11.5 if max(len(r["bars"]) for r in rows) <= 2 else 10.0
    bar_gap = 4.0
    bar_x = px + 14.0 + label_w + 8.0
    for idx, row in enumerate(rows):
        bars = row["bars"]
        group_h = len(bars) * bar_h + (len(bars) - 1) * bar_gap
        by0 = top + idx * slot_h + (slot_h - group_h) / 2.0
        mid_y = by0 + group_h / 2.0 + 4.0
        out.append(text_el(bar_x - 8.0, mid_y, row["label"], 11.5, 600, t["text"], "end"))
        for bi, (val, ckey, bold) in enumerate(bars):
            by = by0 + bi * (bar_h + bar_gap)
            bw = max(4.0, (val / max_val) * bar_max_w)
            out.append(f'  <rect x="{bar_x:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="3" fill="{t[ckey]}"/>')
            vcolor = t["text"] if bold else t["muted"]
            vweight = 700 if bold else 400
            out.append(text_el(bar_x + bw + 6.0, by + bar_h - 1.5, fmt(val), 10.5, vweight, vcolor))
        if row.get("badge"):
            out.append(text_el(px + pw - 12.0, mid_y, row["badge"], 10.5, 700, t["badge"], "end"))
    return out


def build_prefill(mode):
    t = THEMES[mode]
    w, h = 840, 294
    out = svg_header(w, h, t)
    out.append(text_el(22.0, 30.0, "Prompt Prefill Throughput on Radeon 780M", 15.5, 700, t["text"]))
    out.append(text_el(22.0, 48.0, "Tokens/sec (higher is better) · Ryzen 7 8745HS, DDR5-5600, Mesa RADV · Qwen4 with warm SSD engram", 11.5, 400, t["muted"]))
    out.extend(legend_row([("blue", "shifter-780m (SQ4 / EXL3 4.17bpw)"), ("green", "shifter-780m (Qwen4 SHI4)"), ("grey", "llama.cpp Vulkan (Q4_K_M)")], 61.0, t))

    left_rows = [
        {"label": "1K tokens", "bars": [(1030, "blue", True), (435, "grey", False)], "badge": "2.37×"},
        {"label": "4K tokens", "bars": [(1260, "blue", True), (427, "grey", False)], "badge": "2.95×"},
        {"label": "8K tokens", "bars": [(1218, "blue", True), (342, "grey", False)], "badge": "3.56×"},
    ]
    right_rows = [
        {"label": "1K tokens", "bars": [(785, "blue", True), (837, "green", True)]},
        {"label": "4K tokens", "bars": [(1021, "blue", True), (1054, "green", True)]},
        {"label": "8K tokens", "bars": [(995, "blue", True), (1040, "green", True)]},
    ]
    fmt = lambda v: f"{int(v):,}"
    out.extend(render_panel(22, 84, 388, 190, "Qwen3.6-35B-A3B vs. llama.cpp (tok/s)", left_rows, 1300.0, 180.0, 74.0, t, fmt))
    out.extend(render_panel(430, 84, 388, 190, "Qwen4-35B-A3B: EXL3 vs. SHI4 (tok/s)", right_rows, 1300.0, 220.0, 74.0, t, fmt))
    out.append("</svg>")
    return "\n".join(out) + "\n"


def build_decode(mode):
    t = THEMES[mode]
    w, h = 840, 312
    out = svg_header(w, h, t)
    out.append(text_el(22.0, 30.0, "Decode & Speculative Generation Throughput", 15.5, 700, t["text"]))
    out.append(text_el(22.0, 48.0, "Tokens/sec (higher is better) · Lossless MTP (K=3, 65K shortlist) & DSpark (K=7) on Radeon 780M", 11.5, 400, t["muted"]))
    out.extend(legend_row([("blue", "Updated Speculative (Dec 7 MTP / DSpark)"), ("amber", "Previous MTP (K=3)"), ("grey", "1-tok Decode")], 61.0, t))

    left_rows = [
        {"label": "EXL3 4.17bpw", "bars": [(47.1, "blue", True), (32.0, "amber", False), (24.1, "grey", False)], "badge": "1.95×"},
        {"label": "SHI4 (SQ6)", "bars": [(40.4, "blue", True), (34.1, "amber", False), (22.2, "grey", False)], "badge": "1.82×"},
    ]
    right_rows = [
        {"label": "Qwen3.6 (MTP)", "bars": [(54.9, "blue", True), (27.4, "grey", False)], "badge": "2.00×"},
        {"label": "Qwen4 EXL3", "bars": [(47.1, "blue", True), (24.1, "grey", False)], "badge": "1.95×"},
        {"label": "Inkling-2 (DSpark)", "bars": [(41.7, "blue", True), (18.9, "grey", False)], "badge": "2.21×"},
        {"label": "Qwen4 SHI4", "bars": [(40.4, "blue", True), (22.2, "grey", False)], "badge": "1.82×"},
    ]
    fmt = lambda v: f"{v:.1f}"
    out.extend(render_panel(22, 84, 388, 208, "Qwen4 at 4K: Dec 7 MTP vs. Prev (tok/s)", left_rows, 58.0, 168.0, 88.0, t, fmt))
    out.extend(render_panel(430, 84, 388, 208, "All Models: Speculative vs. 1-Tok (tok/s)", right_rows, 58.0, 150.0, 108.0, t, fmt))
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main():
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "charts")
    os.makedirs(out_dir, exist_ok=True)
    for mode in ("light", "dark"):
        with open(os.path.join(out_dir, f"prefill-{mode}.svg"), "w") as f:
            f.write(build_prefill(mode))
        with open(os.path.join(out_dir, f"decode-{mode}.svg"), "w") as f:
            f.write(build_decode(mode))
    print(f"wrote 4 charts to {out_dir}")


if __name__ == "__main__":
    main()
