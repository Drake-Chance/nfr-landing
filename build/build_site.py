#!/usr/bin/env python3
"""Build index.html for sparsewave.com from the March/April layout (build/layout.css, kept verbatim) and the measured
results in build/results.json. Results only: no description of how the architecture works.
usage: python3 build/build_site.py   (writes index.html next to build/)"""
import json, math
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = json.load(open(HERE / "results.json"))
CSS = (HERE / "layout.css").read_text()
STD, SW = "#eb6834", "#2a5cc7"          # validated pair (dataviz validator, light surface): standard, SparseWave

E = R["energy"]                          # per context: J/token full load, batch, ratios, break-even
CTX = ["2k", "8k", "32k"]


def kwh(j):                              # J per token -> kWh per billion tokens
    return j * 1e9 / 3.6e6


def pct_less(r):
    return round((1 - r) * 100)


EXTRA_CSS = """
        .chart-card { margin-top: 2.5rem; border: 1px solid var(--border); border-radius: 4px; background: #fff; padding: 1.5rem 1.5rem 1rem; }
        .chart-title { font-family: 'IBM Plex Mono', monospace; font-size: 0.6rem; font-weight: 500; letter-spacing: 0.15em;
            text-transform: uppercase; color: var(--accent-light); margin-bottom: 0.8rem; }
        .legend { display: flex; gap: 1.4rem; flex-wrap: wrap; font-size: 0.82rem; color: var(--text-secondary); margin-bottom: 0.6rem; }
        .legend span { display: inline-flex; align-items: center; gap: 0.45rem; }
        .legend i { width: 12px; height: 12px; border-radius: 3px; display: inline-block; }
        .chart-card svg { width: 100%; height: auto; display: block; overflow: visible; }
        .chart-card svg text { font-family: 'IBM Plex Sans', sans-serif; }
        .chart-card .mark { transition: opacity 0.15s ease; }
        .chart-card svg:hover .mark { opacity: 0.55; }
        .chart-card svg .mark:hover { opacity: 1; }
        .chart-note { font-size: 0.78rem; color: var(--text-muted); margin-top: 0.4rem; }
        .bench-table tbody td.worse { color: var(--text-muted); }
        .method-list { list-style: none; margin-top: 1rem; }
        .method-list li { padding: 0.55rem 0 0.55rem 1.2rem; position: relative; color: var(--text-secondary); font-size: 0.92rem; border-bottom: 1px solid var(--border); }
        .method-list li:last-child { border-bottom: none; }
        .method-list li::before { content: ''; position: absolute; left: 0; top: 1.15rem; width: 6px; height: 6px; border-radius: 1px; background: var(--accent-light); }
        @media (max-width: 900px) { .chart-card { padding: 1rem 0.8rem 0.8rem; }
            .results-grid .result-item, .results-grid .result-item:first-child { padding-left: 0; padding-right: 0; } }
        @media (max-width: 600px) { .chart-card svg text { font-size: 25px; } .chart-card svg text.ax { font-size: 21px; } .chart-card svg text.ax-y { display: none; } }
"""


def bar_chart():
    W, H, l, r, t, b = 720, 350, 70, 12, 30, 70
    ymax = 500
    pw, ph = W - l - r, H - t - b
    y = lambda v: t + ph * (1 - v / ymax)
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Energy per generated token at full load, by context length">']
    for g in range(0, ymax + 1, 100):
        out.append(f'<line x1="{l}" x2="{W - r}" y1="{y(g):.1f}" y2="{y(g):.1f}" stroke="rgba(0,0,0,{0.18 if g == 0 else 0.06})"/>')
        out.append(f'<text x="{l - 8}" y="{y(g) + 4:.1f}" text-anchor="end" font-size="11" fill="#8a8aa0">{g}</text>')
    out.append(f'<text class="ax ax-y" x="16" y="{t + ph / 2:.0f}" transform="rotate(-90 16 {t + ph / 2:.0f})" text-anchor="middle" font-size="11" fill="#8a8aa0">mJ per token</text>')
    gw = pw / 3
    bw = min(64, gw * 0.3)
    for i, c in enumerate(CTX):
        cx = l + gw * (i + 0.5)
        for k, (name, col, val) in enumerate((("Standard transformer", STD, E[c]["std_j"] * 1000),
                                               ("SparseWave", SW, E[c]["sw_j"] * 1000))):
            x0 = cx - bw - 1 if k == 0 else cx + 1                 # 2px surface gap between the pair
            yt, yb, rr = y(val), y(0), min(4, (y(0) - y(val)) / 2)
            path = (f"M{x0:.1f},{yb:.1f} L{x0:.1f},{yt + rr:.1f} Q{x0:.1f},{yt:.1f} {x0 + rr:.1f},{yt:.1f} "
                    f"L{x0 + bw - rr:.1f},{yt:.1f} Q{x0 + bw:.1f},{yt:.1f} {x0 + bw:.1f},{yt + rr:.1f} L{x0 + bw:.1f},{yb:.1f} Z")
            out.append(f'<g class="mark"><title>{name}, {c} context: {val:.0f} mJ per token</title>'
                       f'<rect x="{x0 - 4:.1f}" y="{t}" width="{bw + 8:.1f}" height="{ph}" fill="transparent"/>'
                       f'<path d="{path}" fill="{col}"/>'
                       f'<text x="{x0 + bw / 2:.1f}" y="{yt - 7:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#1a1a2e">{val:.0f}</text></g>')
        out.append(f'<text x="{cx:.1f}" y="{H - b + 26}" text-anchor="middle" font-size="12" fill="#4a4a65">{c} context</text>')
        out.append(f'<text x="{cx:.1f}" y="{H - b + 54}" text-anchor="middle" font-size="12" font-weight="600" fill="#0a7c50">'
                   f'{pct_less(E[c]["ratio_full"])}% less</text>')
    out.append("</svg>")
    return "".join(out)


def line_chart():
    L = R["long_context"]
    xs, W, H, l, r, t, b = L["history"], 720, 340, 70, 250, 20, 64
    lo, hi = -15, 10
    pw, ph = W - l - r, H - t - b
    X = lambda i: l + pw * i / (len(xs) - 1)
    Y = lambda v: t + ph * (hi - v) / (hi - lo)
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Perplexity improvement from earlier text, by amount of earlier text">']
    for g in range(lo, hi + 1, 5):
        out.append(f'<line x1="{l}" x2="{W - r}" y1="{Y(g):.1f}" y2="{Y(g):.1f}" stroke="rgba(0,0,0,{0.25 if g == 0 else 0.06})"/>')
        out.append(f'<text x="{l - 8}" y="{Y(g) + 4:.1f}" text-anchor="end" font-size="11" fill="#8a8aa0">{g:+d}%</text>'.replace("+0%", "0%"))
    for i, h in enumerate(xs):
        out.append(f'<text x="{X(i):.1f}" y="{H - b + 26}" text-anchor="middle" font-size="12" fill="#4a4a65">{h}</text>')
    out.append(f'<text class="ax" x="{l + pw / 2:.0f}" y="{H - 6}" text-anchor="middle" font-size="11" fill="#8a8aa0">earlier text given (tokens)</text>')
    for name, key, col in (("Standard transformer", "std", STD), ("SparseWave", "sw", SW)):
        vals = L[key]
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round"/>')
        for i, v in enumerate(vals):
            out.append(f'<g class="mark"><title>{name}, {xs[i]} tokens of earlier text: {v:+.1f}%</title>'
                       f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="12" fill="transparent"/>'
                       f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="4" fill="{col}" stroke="#fff" stroke-width="2"/></g>')
        lv = vals[-1]
        short = "Standard" if key == "std" else "SparseWave"
        out.append(f'<text x="{X(len(xs) - 1) + 10:.1f}" y="{Y(lv) + 4:.1f}" font-size="12" font-weight="600" fill="#1a1a2e">'
                   f'{short} {lv:+.1f}%</text>')
    out.append("</svg>")
    return "".join(out)


def legend():
    return (f'<div class="legend"><span><i style="background:{STD}"></i>Standard transformer</span>'
            f'<span><i style="background:{SW}"></i>SparseWave</span></div>')


def rows(cells):
    return "".join("<tr>" + "".join(c for c in row) + "</tr>" for row in cells)


def td(v, cls="num"):
    return f'<td class="{cls}">{v}</td>'


e32, e8, e2 = E["32k"], E["8k"], E["2k"]
energy_rows = rows([[td(f"{c} tokens", "model-name"), td(f'{E[c]["std_j"]:.3f} J'), td(f'{E[c]["sw_j"]:.3f} J'),
                     td(f'{E[c]["ratio_full"]:.2f}x'), td(f'{pct_less(E[c]["ratio_full"])}%', "num savings")] for c in CTX])
users_rows = rows([[td(f"{c} tokens", "model-name"), td(f'{E[c]["std_batch"]:,}'), td(f'{E[c]["sw_batch"]:,}'),
                    td(f'{E[c]["sw_batch"] / E[c]["std_batch"]:.2f}x', "num savings")] for c in CTX])
kwh_rows = rows([[td(f"{c} tokens", "model-name"), td(f'{kwh(E[c]["std_j"]):.1f} kWh'), td(f'{kwh(E[c]["sw_j"]):.1f} kWh'),
                  td(f'{kwh(E[c]["std_j"]) - kwh(E[c]["sw_j"]):.1f} kWh', "num savings")] for c in CTX])


def be(c):
    n = E[c]["break_even"]
    return "first token" if n == 0 else f"{n:,} tokens"


req_rows = rows([[td(f"{c} tokens", "model-name"),
                  td(f'{E[c]["ratio_prefill"]:.2f}x', "num" if E[c]["ratio_prefill"] < 1 else "num worse"),
                  td(f'{E[c]["ratio_one_user"]:.2f}x', "num" if E[c]["ratio_one_user"] < 1 else "num worse"),
                  td(be(c), "num savings" if E[c]["break_even"] == 0 else "num")] for c in CTX])
LC = R["long_context"]


def lc_cell(v, best):
    s = f"{v:.1f}%" if v >= 0 else f"{-v:.1f}% worse"
    return td(s, "num savings" if best else ("num worse" if v < 0 else "num"))


lc_rows = rows([[td(f"{h} tokens", "model-name"), lc_cell(LC["std"][i], False), lc_cell(LC["sw"][i], LC["sw"][i] > LC["std"][i])]
                for i, h in enumerate(LC["history"]) if i > 0])
growth_std, growth_sw = e32["std_j"] / e2["std_j"], e32["sw_j"] / e2["sw_j"]
saved_32 = kwh(e32["std_j"]) - kwh(e32["sw_j"])

NAV = [("#results", "Results"), ("#energy", "Energy"), ("#context", "Long Context"), ("#applications", "Applications"),
       ("#method", "Method"), ("#contact", "Contact")]
MAIL = "mailto:joshuapageau@gmail.com?subject=SparseWave%20Inquiry"
WAVE = ("M0,30 " + " ".join(f"Q{50 + 100 * k},{5 if k % 2 == 0 else 55} {100 + 100 * k},30" for k in range(24)))

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>SparseWave | Language Models That Think in Frequencies</title>
    <meta name="description" content="SparseWave is a new language model architecture. Measured against a standard transformer of the same size, it writes text at 32k context with {pct_less(e32['ratio_full'])}% less GPU energy per token and serves {e32['sw_batch'] / e32['std_batch']:.1f}x as many users at once. Patent pending.">
    <meta property="og:title" content="SparseWave | Language Models That Think in Frequencies">
    <meta property="og:description" content="Measured against a standard transformer of the same size: {e32['ratio_full']:.2f}x the GPU energy per generated token at 32k context, {e32['sw_batch'] / e32['std_batch']:.1f}x the users served at once. Patent pending.">
    <meta property="og:type" content="website">
    <meta property="og:url" content="https://www.sparsewave.com">
    <meta property="og:image" content="https://www.sparsewave.com/og-image.png">
    <meta property="og:image:width" content="1200">
    <meta property="og:image:height" content="630">
    <meta property="og:image:type" content="image/png">
    <meta name="twitter:card" content="summary_large_image">
    <link rel="icon" type="image/x-icon" href="/favicon.ico">
    <link rel="apple-touch-icon" href="/apple-touch-icon.png">
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600;700&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Serif:ital,wght@0,400;0,600;1,400&display=swap" rel="stylesheet">
    <style>{CSS}{EXTRA_CSS}    </style>
</head>
<body>
    <nav>
        <div class="nav-inner">
            <div class="nav-brand">
                <a href="/" class="nav-logo" style="text-decoration:none;color:inherit">SparseWave</a>
                <div class="nav-divider"></div>
                <div class="nav-title">Frequency-domain language models</div>
            </div>
            <div class="nav-right">
                {''.join(f'<a href="{h}" class="nav-link">{t}</a>' for h, t in NAV)}
                <div class="nav-status">Patent Pending</div>
                <button class="nav-hamburger" id="navHamburger" aria-label="Menu"><span></span><span></span><span></span></button>
            </div>
        </div>
    </nav>
    <div class="mobile-nav" id="mobileNav">
        {''.join(f'<a href="{h}">{t}</a>' for h, t in NAV)}
        <div class="nav-status-mobile">Patent Pending</div>
    </div>

    <div class="hero">
        <div class="hero-waveform"><svg viewBox="0 0 2400 60" preserveAspectRatio="none"><path d="{WAVE}" fill="none" stroke="#1a3a8a" stroke-width="2"/></svg></div>
        <div class="hero-label">SparseWave</div>
        <h1>Language Models That Think in Frequencies</h1>
        <p class="hero-abstract">
            SparseWave is a new language model architecture built on frequency-domain representations.
            Measured head to head against a standard transformer of the same size, trained on the same data and run on the
            same GPU, it writes long-context text with {pct_less(e32['ratio_full'])}% less GPU energy per token, serves
            {e32['sw_batch'] / e32['std_batch']:.1f} times as many users at once, and keeps learning from a document's earlier
            text long after the standard model stops.
        </p>
        <div class="hero-meta">
            <div class="hero-meta-item"><div class="hero-meta-label">Status</div><div class="hero-meta-value">Active research, 1.3B scale next</div></div>
            <div class="hero-meta-item"><div class="hero-meta-label">IP Protection</div><div class="hero-meta-value">U.S. patent pending, filed March 2026</div></div>
            <div class="hero-meta-item"><div class="hero-meta-label">Availability</div><div class="hero-meta-value">Licensing &amp; Partnership</div></div>
        </div>
    </div>

    <hr class="section-divider">

    <div class="results-banner" id="results">
        <div class="results-inner">
            <div class="results-label">Measured Results, December 2026</div>
            <div class="results-grid">
                <div class="result-item">
                    <div class="result-value">{pct_less(e32['ratio_full'])}<span class="result-unit">%</span></div>
                    <div class="result-label">Less GPU energy per generated token at 32k context</div>
                    <div class="result-context">{e32['sw_j']:.2f} J vs {e32['std_j']:.2f} J per token at full load</div>
                </div>
                <div class="result-item">
                    <div class="result-value">{e32['sw_batch'] / e32['std_batch']:.1f}<span class="result-unit">x</span></div>
                    <div class="result-label">More users served at once on one GPU at 32k context</div>
                    <div class="result-context">{e32['sw_batch']} requests at a time vs {e32['std_batch']}</div>
                </div>
                <div class="result-item">
                    <div class="result-value">{pct_less(e8['ratio_full'])}<span class="result-unit">%</span></div>
                    <div class="result-label">Less GPU energy per generated token at 8k context</div>
                    <div class="result-context">{e8['sw_j']:.3f} J vs {e8['std_j']:.3f} J per token</div>
                </div>
                <div class="result-item">
                    <div class="result-value">16<span class="result-unit">k</span></div>
                    <div class="result-label">Tokens of earlier text still improving prediction</div>
                    <div class="result-context">The standard transformer stops gaining at 4k</div>
                </div>
                <div class="result-item">
                    <div class="result-value">{saved_32:.0f}<span class="result-unit">kWh</span></div>
                    <div class="result-label">Saved per billion tokens generated at 32k context</div>
                    <div class="result-context">{kwh(e32['sw_j']):.0f} kWh vs {kwh(e32['std_j']):.0f} kWh at full load</div>
                </div>
            </div>
        </div>
    </div>

    <div class="section" id="research">
        <div class="section-label">Research Overview</div>
        <h2>Long Context Is Where Language Models Get Expensive</h2>
        <p class="lead">
            Every token a model writes looks back over everything before it. As prompts grow from a few pages to whole
            documents, energy per token and memory per user climb, and fewer users fit on each GPU. SparseWave was built
            for exactly this regime.
        </p>
        <div class="two-col">
            <div class="col-card problem">
                <div class="col-card-label">Current Paradigm</div>
                <h3>Standard Transformer</h3>
                <p>At 32k tokens of context, a 400M-parameter standard transformer on one NVIDIA A40 spends {e32['std_j']:.2f} J per
                   generated token and fits {e32['std_batch']} requests at a time.</p>
                <ul>
                    <li>Energy per token grows {growth_std:.0f}x from 2k to 32k context</li>
                    <li>Users per GPU fall from {e2['std_batch']:,} to {e32['std_batch']}</li>
                    <li>Stops gaining from earlier text after about 4k tokens</li>
                    <li>Gets worse past its 16k training length</li>
                </ul>
            </div>
            <div class="col-card solution">
                <div class="col-card-label">SparseWave</div>
                <h3>Frequency-Domain Architecture</h3>
                <p>Same size, same data, same tokenizer, same GPU. At 32k tokens of context SparseWave spends {e32['sw_j']:.2f} J per
                   generated token and fits {e32['sw_batch']} requests at a time.</p>
                <ul>
                    <li>Energy per token grows only {growth_sw:.0f}x from 2k to 32k context</li>
                    <li>Users per GPU fall from {e2['sw_batch']:,} to {e32['sw_batch']}</li>
                    <li>Keeps gaining from earlier text out to 16k tokens</li>
                    <li>Still gains at 28k, past its training length</li>
                </ul>
            </div>
        </div>
    </div>

    <div class="section" id="energy">
        <div class="section-label">Energy Benchmark</div>
        <h2>Energy per Generated Token</h2>
        <p class="lead">
            GPU board energy for the same work on the same GPU. Full load means each model serves as many requests at once
            as fit in GPU memory, which is how inference runs in production.
        </p>
        <div class="chart-card">
            <div class="chart-title">Energy per generated token at full load (lower is better)</div>
            {legend()}
            {bar_chart()}
            <div class="chart-note">Millijoules per token, about 400M-parameter models, one NVIDIA A40, bf16, 256 tokens written per request.</div>
        </div>
        <div class="benchmark-table-wrap" style="margin-top:3rem">
            <div class="benchmark-table-label">Energy per generated token, full load</div>
            <table class="bench-table">
                <thead><tr><th>Context</th><th class="num">Standard</th><th class="num">SparseWave</th><th class="num">Ratio</th><th class="num">Saved</th></tr></thead>
                <tbody>{energy_rows}</tbody>
            </table>
        </div>
        <div class="benchmark-table-wrap" style="margin-top:3rem">
            <div class="benchmark-table-label">Users served at once on one GPU (NVIDIA A40, 48 GB)</div>
            <table class="bench-table">
                <thead><tr><th>Context</th><th class="num">Standard</th><th class="num">SparseWave</th><th class="num">More users</th></tr></thead>
                <tbody>{users_rows}</tbody>
            </table>
        </div>
        <div class="benchmark-table-wrap" style="margin-top:3rem">
            <div class="benchmark-table-label">GPU energy per billion generated tokens, full load</div>
            <table class="bench-table">
                <thead><tr><th>Context</th><th class="num">Standard</th><th class="num">SparseWave</th><th class="num">Saved</th></tr></thead>
                <tbody>{kwh_rows}</tbody>
            </table>
        </div>
        <div class="benchmark-table-wrap" style="margin-top:3rem">
            <div class="benchmark-table-label">Whole request: reading the prompt and writing the answer (SparseWave / standard)</div>
            <table class="bench-table">
                <thead><tr><th>Prompt</th><th class="num">Reading the prompt</th><th class="num">Writing, one user</th><th class="num">Cheaper after (full load)</th></tr></thead>
                <tbody>{req_rows}</tbody>
            </table>
        </div>
        <div class="bench-caveat">
            <div class="bench-caveat-label">Where SparseWave costs more</div>
            <p>Reading a 2k or 8k prompt takes 6% to 9% more energy on SparseWave, and serving a single user at 2k or 8k
               context takes 8% to 13% more. At full load this is repaid once the answer passes {e2['break_even']} tokens
               (2k prompt) or {e8['break_even']} tokens (8k prompt). At 32k context SparseWave uses less energy on every
               measure. These results are at about 400M parameters; the 1.3B comparison is next.</p>
        </div>
    </div>

    <div class="section" id="context">
        <div class="section-label">Long Documents</div>
        <h2>It Keeps Using the Whole Document</h2>
        <p class="lead">
            Both models were trained on 16k-token windows, then scored on the last 4,096 tokens of 32k-token research
            papers and books while given more and more of the earlier text. The measure is how much lower each model's
            perplexity is than with no earlier text.
        </p>
        <div class="chart-card">
            <div class="chart-title">Perplexity improvement from earlier text (higher is better)</div>
            {legend()}
            {line_chart()}
            <div class="chart-note">Held-out arXiv papers and Project Gutenberg books (PG-19), 16 documents of each.</div>
        </div>
        <div class="benchmark-table-wrap" style="margin-top:3rem">
            <div class="benchmark-table-label">Perplexity improvement vs no earlier text</div>
            <table class="bench-table">
                <thead><tr><th>Earlier text given</th><th class="num">Standard</th><th class="num">SparseWave</th></tr></thead>
                <tbody>{lc_rows}</tbody>
            </table>
        </div>
        <p class="lead" style="margin-top:2rem">The standard transformer stops gaining after about 4k tokens of earlier text
            and gets worse past its training length. SparseWave keeps gaining out to 16k tokens and still gains at 28k.</p>
    </div>

    <div class="section" id="applications">
        <div class="section-label">Applications</div>
        <h2>Where It Matters</h2>
        <div class="apps-grid">
            <div class="app-item"><div class="app-number">01</div><h3>Long-Document Assistants</h3><p>Contracts, research papers, codebases and manuals run at 8k to 32k tokens of context, exactly where SparseWave's energy advantage is largest.</p></div>
            <div class="app-item"><div class="app-number">02</div><h3>High-Volume Inference</h3><p>{e32['sw_batch'] / e32['std_batch']:.1f} times as many requests at once on the same GPU at 32k context means fewer GPUs for the same traffic.</p></div>
            <div class="app-item"><div class="app-number">03</div><h3>Power-Limited Data Centers</h3><p>Where power, not chips, is the limit, {pct_less(e32['ratio_full'])}% less energy per generated token at 32k context means more tokens from the same power budget.</p></div>
            <div class="app-item"><div class="app-number">04</div><h3>Agents and Long Sessions</h3><p>Agent loops and long conversations carry growing histories. SparseWave's energy per token grows {growth_sw:.0f}x from 2k to 32k context; the standard model's grows {growth_std:.0f}x.</p></div>
            <div class="app-item"><div class="app-number">05</div><h3>Full-Document Context</h3><p>SparseWave keeps improving its predictions from up to 16k tokens of earlier text, where the standard transformer stops gaining after 4k.</p></div>
            <div class="app-item"><div class="app-number">06</div><h3>Path to Scale</h3><p>Results here are at about 400M parameters. Training at 1.3B parameters is next, with the same head-to-head measurements.</p></div>
        </div>
    </div>

    <div class="section" id="method">
        <div class="section-label">Methodology</div>
        <h2>How It Was Measured</h2>
        <div class="two-col">
            <div class="col-card solution">
                <div class="col-card-label">Models</div>
                <h3>Same Size, Same Data</h3>
                <ul class="method-list">
                    <li>Two language models of about 400M parameters, trained from scratch</li>
                    <li>SparseWave, and a standard transformer with grouped-query attention</li>
                    <li>Parameter counts match within 0.01%</li>
                    <li>Same training data, same tokenizer, same 16k-token training windows</li>
                </ul>
            </div>
            <div class="col-card solution">
                <div class="col-card-label">Measurements</div>
                <h3>GPU Energy and Prediction</h3>
                <ul class="method-list">
                    <li>GPU board energy from NVIDIA's management library (NVML), idle power included</li>
                    <li>One NVIDIA A40, bf16, 256 tokens written per request</li>
                    <li>Full load: the largest batch each model fits in memory; one user: batch 1</li>
                    <li>Long documents: held-out arXiv papers and PG-19 books, 16 of each</li>
                </ul>
            </div>
        </div>
    </div>

    <div class="cta-section" id="contact">
        <div class="cta-inner">
            <div class="cta-left">
                <h2>Licensing &amp; Research Partnership</h2>
                <p>SparseWave is protected by a pending U.S. patent and is available for licensing. We welcome discussions
                   with organizations interested in evaluating, integrating, or extending this technology.</p>
                <div>
                    <a href="{MAIL}" class="cta-btn">Get in Touch</a>
                    <a href="#energy" class="cta-btn cta-btn-outline">See the Results</a>
                </div>
            </div>
            <div class="cta-right">
                <div class="cta-contact"><div class="cta-contact-label">General Inquiries</div><div class="cta-contact-value"><a href="{MAIL}">Send an email</a></div></div>
                <div class="cta-contact"><div class="cta-contact-label">Patent Status</div><div class="cta-contact-value"><a href="#contact">U.S. patent pending, March 2026</a></div></div>
                <div class="cta-contact"><div class="cta-contact-label">Location</div><div class="cta-contact-value"><a href="#contact">United States</a></div></div>
            </div>
        </div>
    </div>

    <footer>
        <p>&copy; 2026 SparseWave. All rights reserved.</p>
        <p>Patent pending. U.S. patent application filed March 2026.</p>
    </footer>

    <script>
        (function() {{
            var hamburger = document.getElementById('navHamburger');
            var mobileNav = document.getElementById('mobileNav');
            if (hamburger && mobileNav) {{
                hamburger.addEventListener('click', function() {{
                    hamburger.classList.toggle('open');
                    mobileNav.classList.toggle('open');
                }});
                mobileNav.querySelectorAll('a').forEach(function(link) {{
                    link.addEventListener('click', function() {{
                        hamburger.classList.remove('open');
                        mobileNav.classList.remove('open');
                    }});
                }});
            }}
        }})();
    </script>
</body>
</html>
"""
for bad in ("—", "–"):
    assert bad not in html.replace(CSS, ""), "no em or en dashes in page text"
(HERE.parent / "index.html").write_text(html)
print("wrote", HERE.parent / "index.html", len(html), "bytes")
