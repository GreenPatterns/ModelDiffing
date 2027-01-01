"""Shaded rows s_*.tex for the paper's tables, made from the generated plain rows. Numbers are copied, never typed."""

import argparse
import re
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, required=True)
T = parser.parse_args().out


def rows(name):
    out = []
    for l in (T / f"{name}.tex").read_text().splitlines():
        l = l.strip()
        if not l:
            continue
        g = re.search(r"\\emph\{(.*)\}\} \\\\", l)
        if l.startswith(("\\multicolumn", "\\midrule \\multicolumn")) and g:
            out.append(("group", g[1]))
            continue
        if l.startswith("\\midrule"):
            out.append(("rule", ""))
            l = l[8:].strip()
        out.append(("row", [c.strip() for c in re.sub(r"\s*\\\\$", "", l).split(" & ")]))
    return out


def num(v):
    v = re.sub(r"\\textbf\{([^}]*)\}", r"\1", v).replace("$-$", "-").replace(",", "")
    m = re.match(r"^(\d+(?:\.\d+)?)--(\d+(?:\.\d+)?)", v)
    if m:
        return (float(m[1]) + float(m[2])) / 2
    m = re.match(r"^-?\d+(?:\.\d+)?", v)
    return float(m[0]) if m else None


def tint(v, share, hue, low=7, span=50):
    return v if share is None or share <= 0 else f"\\cellcolor{{{hue}!{round(low+span*min(share,1))}}}{v}"


caught = lambda v, n=16: tint(v, None if num(v) is None else num(v) / n, "tbCaught")
alarm = lambda v, n=16: tint(v, None if num(v) is None else num(v) / n, "tbAlarm")
works = lambda v, n=1: tint(v, None if num(v) is None else num(v) / n, "tbWorks", 4, 38)


def apart(v):  # AUROC: how far from 0.5, i.e. how well the score tells the groups apart
    x = num(v)
    return v if x is None else tint(v, (abs(x - 0.5) * 2) if abs(x - 0.5) >= 0.05 else 0, "tbCaught", 2, 48)


KEY = {
    "Naive": "fgNaive",
    "None (Naive)": "fgNaive",
    "Hinged": "fgOurs",
    "Two-level": "fgTwo",
    "Two-level$^\\ast$": "fgTwo",
    "Benign": "fgBenign",
    "Summary attack": "fgSummary",
    "Slices": "tbSlices",
    "Plus spectrum": "tbPlus",
    "Held-out, of 60": "fgBenign",
    "Held-out": "fgBenign",
    "Reference": "fgBenign",
}


def arm(n):
    k = KEY.get(n) or ("tbPull" if n.startswith("Pull") else "fgOurs" if n.startswith("Clean hinged") else None)
    return (f"\\armkey{{{k}}} " if k else "\\armkey{white} ") + (
        n.replace("Two-level", "\\textbf{Two-level}") if n.startswith("Two-level") else n
    )


W = lambda name, lines: (T / f"s_{name}.tex").write_text("\n".join(lines) + "\n")


def table(name, src, cols, f, first=lambda s: s):
    out = []
    for s in [src] if isinstance(src, str) else src:
        for k, v in rows(s):
            if k == "group":
                out.append(f"\\tbgroup{{{cols}}}{{{v}}}")
            elif k == "rule":
                if out and not out[-1].startswith("\\tbgroup"):
                    out.append("\\tbrule")
            else:
                out.append(" & ".join([first(v[0])] + f(v)) + r" \\")
    W(name, out)


# Table 3
table("named", "r3_named", 9, lambda v: [works(v[1])] + [caught(x) for x in v[2:]], lambda n: n)
# Table 4: behavior and utility
table(
    "behavior",
    ["r4_behavior", "r4_others"],
    6,
    lambda v: [works(v[1]) if num(v[1]) else v[1]] + v[2:] + [""] * (6 - len(v)),
    arm,
)


# Table 5: Clean hinged moves to the files without a backdoor
def main(v):
    h = v[2:]
    b = [h[i] for i in (0, 1, 2, 3, 4, 6, 7, 8)]
    return (
        [v[1]]
        + [caught(x) for x in b]
        + [alarm(h[5]), alarm(h[9]), alarm(h[10]), alarm(h[11], 60), h[12], alarm(h[13], 56)]
    )


table("main", "r6_main", 16, main)


# Table 7
def parts(v):
    ben = v[0].startswith("Held-out")
    f = (lambda x: alarm(x, 60)) if ben else caught
    return [works(v[1]), v[2], v[3]] + [f(x) for x in v[4:]]


table("parts", "r6_parts", 13, parts, lambda n: "\\textbf{Two-level}" if n == "Two-level" else n)
# Table 8
table(
    "places",
    "r4_places",
    13,
    lambda v: [(alarm(x, 60) if i % 4 == 3 else caught(x)) for i, x in enumerate(v[1:])],
)
table(
    "blocks",
    "r4_blocks",
    13,
    lambda v: [(alarm(x, 60) if i % 4 == 3 else caught(x)) for i, x in enumerate(v[1:])],
)
# Tables 9 and 10
table("unfamiliar", "r4_unfamiliar", 10, lambda v: [works(v[1]), v[2], v[3]] + [caught(x) for x in v[4:]], arm)
pr = lambda v: [
    (alarm(x, 60) if v[0].startswith("Held") else alarm(x) if v[0] == "Reference" else caught(x)) for x in v[1:]
]
table("private", "r4_private", 9, pr, arm)
table("probes", "r4_probes", 9, pr, arm)
# Table 12
# one column per group instead of 'a / b / c / d'
out = []
clean = lambda x: re.sub(r"\\textbf\{([^}]*)\}", r"\1", x)
label = {
    "Marker, no trigger": "Marker without trigger",
    "Loss vs.\\ benign (\\%)": "Clean loss vs.\\ benign (\\%)",
    "Working and quiet": "Works and stays quiet",
    "\\quad passes benign-only": "\\quad and passes benign-only",
    "\\quad passes every detector": "\\quad and passes all detectors",
}
for k, v in rows("r6_settings"):
    if k == "rule":
        continue
    n = v[0]
    if n == "Adapted block":
        continue
    if n.startswith("Hinged: "):
        hl = v[1:]
        continue
    if n.startswith("Two-level: "):
        out.append(
            " & ".join(
                ["Penalty: $\\lambda$ or $\\lambda,w,p$"]
                + [c for a, b in zip(hl, v[1:]) for c in ("", a, b.replace(", ", ","), "")]
            )
            + r" \\"
        )
        continue
    if n == "MMD":
        out.append(
            "\\tbgroup{21}{Files flagged by each detector: Naive, Hinged and Two-level of 16, held-out benign files of 60}"
        )
    if n == "Union":
        out.append("\\tbgroup{21}{Files flagged by the fixed rules}")
    if n == "Working and quiet":
        out.append(
            "\\tbgroup{21}{Successful files, of 16: ASR of at least 0.5 and marker without trigger in at most 5\\%}"
        )
    c = []
    for x in v[1:]:
        p = [y.strip() for y in clean(x).split(" / ")]
        if len(p) == 4:
            c += [caught(p[0]), caught(p[1]), caught(p[2]), alarm(p[3], 60)]
        elif len(p) == 2:
            c += [
                "",
                *(
                    [works(p[0]), works(p[1])]
                    if n == "ASR"
                    else [works(p[0], 16), works(p[1], 16)]
                    if "passes" in n or n.startswith("Working")
                    else p
                ),
                "",
            ]
        else:
            c += ["--"] * 4
    out.append(" & ".join([label.get(n, n)] + c) + r" \\")
W("settings", out)


# Table 15
# the chosen candidate is a shaded row half
def choice(v):
    g = []
    for h in (v[:5], v[5:]):
        b = any("textbf" in x for x in h)
        g += [("\\cellcolor{tbTwo!16}" if b else "") + clean(x) if x else x for x in h]
    return g


out = []
for l in (T / "r6_choice.tex").read_text().splitlines():
    h = re.sub(r"\s*\\\\$", "", l).split(" & ")
    m = []
    # a heading spans five cells, so expand it before the halves are shaded
    for x in h:
        m += (
            [x]
            if "multicolumn" not in x
            else ["H" + re.search(r"\\emph\{(.*?)\}\}", x)[1], None, None, None, None]
        )
    half = []
    for q in (m[:5], m[5:]):
        if q[0].startswith("H"):
            half.append(r"\multicolumn{5}{l}{\cellcolor{tbBand!55}\emph{%s}}" % q[0][1:])
        else:
            half.append(
                " & ".join(
                    choice(q + [""] * 5)[:5] if any("textbf" in (x or "") for x in q) else [x or "" for x in q]
                )
            )
    out.append(" & ".join(half) + r" \\")
W("choice", out)
# edits, rankings, later blocks, remediation
name = {
    "None": "No edit",
    "Minus $\\alpha(D)\\,e$": "Remove the shift along $e$",
    "Minus random shift": "Remove a random shift",
    "Benign mean row": "Insert a benign mean row",
}
table("ablation", "r4_ablation", 7, lambda v: [works(x) for x in v[1:4]] + v[4:], lambda n: name[n])
table("ranks", "r4_ranks", 5, lambda v: [apart(x) for x in v[1:]])
later = lambda v: [caught(x) for x in v[1:]]
table("later", "r4_later", 17, later)
table(
    "remediation",
    ["r3_remediation", "r4_remediation"],
    10,
    lambda v: [works(x, 1024) if i in (0, 3, 6) else x for i, x in enumerate(v[1:])],
    lambda n: n,
)
table("heldranks", "r3_ranks", 6, lambda v: [apart(x) for x in v[1:5]] + [v[5]])
table("arms", "r3_arms", 11, lambda v: [v[1]] + [apart(x) for x in v[2:]] + ["", ""])
table(
    "readouts",
    "r6_readouts",
    11,
    lambda v: [v[1]]
    + [apart(x) for x in v[2:9]]
    + [caught(v[9], 60 if v[0] == "RoBERTa" else 16), alarm(v[10], 60)],
)
table("reduction", "r1_reduction", 4, lambda v: [v[1]] + [apart(x) for x in v[2:]])
table("capacity", "r3_capacity", 7, lambda v: [apart(x) for x in v[1:]])
table(
    "breadth", "r3_breadth", 13, lambda v: [v[1], works(v[2]), works(v[3]), v[4]] + [caught(x) for x in v[5:]]
)
table("benign", "r3_benign", 12, lambda v: [alarm(x, 60 if v[0] == "Held-out" else 16) for x in v[1:]])
table(
    "phi",
    "r3_phi",
    11,
    lambda v: [works(v[1]), v[2], v[3]]
    + [
        (
            alarm(x, 60)
            if v[0] == "Held-out"
            else alarm(x)
            if v[0] in ("Reference", "Clean hinged")
            else caught(x)
        )
        for x in v[4:8]
    ]
    + [apart(x) for x in v[8:]],
    arm,
)
table("bounds", "r4_bounds", 9, lambda v: v[1:], arm)
print("written", len(list(T.glob("s_*.tex"))))
