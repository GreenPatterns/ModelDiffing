"""Source of the diagrams in this folder. Needs only the Python standard library.

    python docs/diagrams/build.py           write every .svg file again
    python docs/diagrams/build.py --check   exit with status 1 if a file is not current

Each function below draws one diagram with four helpers: zone, box, arrow and note. Coordinates are in pixels, with y
growing downwards. Every picture has a white card behind it, so it reads the same in the light and the dark mode
of GitHub. Colours follow the paper: blue is the publisher, orange a backdoor, green the two-level penalty or an
accepted result, and grey what is given.
"""

from __future__ import annotations

import sys
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
INK, MUTED = "#162e43", "#4a5d6c"
LINE = {"ink": INK, "blue": "#0a5f9e", "green": "#00694d", "orange": "#a84809", "grey": "#71808c"}
FILL = {"ink": "#ffffff", "blue": "#eaf2f9", "green": "#e3f4ee", "orange": "#fbede2", "grey": "#f1f3f5"}
SANS = "Helvetica, Arial, sans-serif"
MONO = "Menlo, Consolas, 'DejaVu Sans Mono', monospace"


class Drawing:
    def __init__(self, width: int, height: int, title: str):
        self.width, self.height, self.title = width, height, title
        self.parts: list[str] = []

    def text(self, x, y, words, size=13, color=INK, bold=False, anchor="middle"):
        """One line. Words between backticks are set in a monospaced font."""
        spans = []
        for i, part in enumerate(words.split("`")):
            if part:
                mono = f' font-family="{MONO}" font-size="{size - 1}"' if i % 2 else ""
                spans.append(f"<tspan{mono}>{escape(part)}</tspan>")
        weight = ' font-weight="bold"' if bold else ""
        self.parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}"{weight}'
            f' xml:space="preserve">{"".join(spans)}</text>'
        )

    def zone(self, x, y, w, h, label, kind="grey", dashed=False):
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{FILL[kind]}" fill-opacity="0.55"'
            f' stroke="{LINE[kind]}" stroke-width="1.2"{dash}/>'
        )
        self.text(x + 12, y + 20, label, 13, LINE[kind], True, "start")

    def box(self, x, y, w, h, title, lines=(), kind="ink"):
        """A box with a bold title and smaller lines below it. (x, y) is the upper left corner."""
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{FILL[kind]}"'
            f' stroke="{LINE[kind]}" stroke-width="1.5"/>'
        )
        lines = [lines] if isinstance(lines, str) else list(lines)
        top = y + h / 2 - (18 + 16 * len(lines)) / 2 + 14
        self.text(x + w / 2, round(top, 1), title, 14, INK, True)
        for i, line in enumerate(lines):
            self.text(x + w / 2, round(top + 17 + 16 * i, 1), line, 12, MUTED)

    def arrow(self, *points, kind="ink", label="", at=None, dashed=False, anchor="middle"):
        """A line through the points with a head at the last one. `at` places the label."""
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        path = " ".join(f"{x},{y}" for x, y in points)
        self.parts.append(
            f'<polyline points="{path}" fill="none" stroke="{LINE[kind]}" stroke-width="1.8"'
            f' stroke-linejoin="round" marker-end="url(#{kind})"{dash}/>'
        )
        if label:
            self.text(*at, label, 12, LINE[kind], anchor=anchor)

    def svg(self) -> str:
        heads = "".join(
            f'<marker id="{kind}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5"'
            f' orient="auto"><path d="M0,1 L10,5 L0,9 z" fill="{color}"/></marker>'
            for kind, color in LINE.items()
        )
        body = "\n".join(self.parts)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}"'
            f' viewBox="0 0 {self.width} {self.height}" font-family="{SANS}" role="img">\n'
            f"<title>{escape(self.title)}</title>\n<defs>{heads}</defs>\n"
            f'<rect x="0.5" y="0.5" width="{self.width - 1}" height="{self.height - 1}" rx="10" fill="#ffffff"'
            f' stroke="#d5dce2"/>\n{body}\n</svg>\n'
        )


def threat_model() -> Drawing:
    d = Drawing(1000, 420, "Threat model and trust boundaries")
    d.zone(20, 20, 290, 340, "Publisher (attacker)", "blue")
    d.zone(365, 20, 270, 340, "Known to both", "grey", dashed=True)
    d.zone(690, 20, 290, 340, "Reviewer (defender)", "green")
    d.box(40, 55, 250, 62, "Training data", ("chooses trigger and payload",), "orange")
    d.box(40, 150, 250, 62, "16 own benign adapters", ("give the targets of the penalty",))
    d.box(40, 270, 250, 66, "Training", ("cross-entropy + two-level penalty",), "blue")
    d.box(385, 55, 230, 62, "Base model", ("weights and prompt format",), "grey")
    d.box(385, 150, 230, 62, "Screening setup", ("32 probes, block, readout types",), "grey")
    d.box(385, 270, 230, 66, "LoRA adapter", ("the only file that is uploaded",), "orange")
    d.box(710, 55, 250, 62, "Calibration adapters", ("16 benign, 16 backdoored",))
    d.box(710, 150, 250, 62, "Detectors", ("fits, cutoffs, scores and flags",))
    d.box(710, 270, 250, 66, "Decision", ("flag if score > cutoff",), "green")
    d.arrow((40, 86), (29, 86), (29, 303), (39, 303), kind="orange")
    d.arrow((165, 212), (165, 269))
    d.arrow((385, 86), (291, 86), kind="grey")
    d.arrow((385, 181), (291, 181), kind="orange", dashed=True)
    d.text(337, 170, "assumed", 12, LINE["orange"])
    d.arrow((290, 303), (384, 303), kind="blue", label="upload", at=(337, 295))
    d.arrow((615, 303), (709, 303), kind="blue", label="review", at=(662, 295))
    d.arrow((615, 86), (709, 86), kind="grey")
    d.arrow((615, 181), (709, 181), kind="grey")
    d.arrow((835, 117), (835, 149))
    d.arrow((835, 212), (835, 269))
    d.text(500, 388, "Nothing flows back: the publisher sees no score, flag, cutoff or calibration adapter.", 13, MUTED)
    d.text(
        500,
        406,
        "The reviewer does not know the trigger. In the main setting its backdoored files carry it.",
        13,
        MUTED,
    )
    return d


def training() -> Drawing:
    d = Drawing(1000, 500, "Training with the two-level penalty")
    d.box(20, 30, 190, 62, "16 benign adapters", ("of the publisher",), "grey")
    d.box(270, 30, 250, 62, "Targets of each place", ("`TwoLevel.fit`",), "green")
    d.box(20, 205, 190, 62, "32 probes", ("ordinary prompts",), "grey")
    d.box(
        270,
        190,
        250,
        92,
        "Signal D of each place",
        ("state with adapter - state without", "6 blocks x 6 token readings"),
    )
    d.zone(570, 110, 250, 252, "Two-level penalty", "green")
    d.box(585, 142, 220, 62, "Mean row", ("like that of one benign adapter",), "green")
    d.box(585, 215, 220, 62, "Rows around the mean", ("like all benign adapters",), "green")
    d.box(585, 288, 220, 62, "Spectrum", ("like the benign average",), "green")
    d.box(860, 205, 120, 62, "Average", ("over 36 places",), "green")
    d.box(20, 405, 190, 66, "1,000 examples", ("each gets trigger and", "payload with chance 25%"), "orange")
    d.box(270, 405, 250, 66, "Cross-entropy", ("first 8 tokens of a triggered", "answer count w times"), "orange")
    d.box(700, 405, 280, 66, "Loss, then one AdamW step", ("only the adapter changes",), "blue")
    d.arrow((210, 61), (269, 61))
    d.arrow((520, 61), (695, 61), (695, 109), kind="green", label="targets and tolerances", at=(610, 53))
    d.arrow((210, 236), (269, 236))
    d.arrow((520, 236), (569, 236))
    d.arrow((820, 236), (859, 236), kind="green")
    d.arrow((920, 267), (920, 404), kind="green")
    d.text(910, 378, "times the ramp", 12, LINE["green"], anchor="end")
    d.text(910, 394, "(zero until step 150 of 375)", 12, LINE["green"], anchor="end")
    d.arrow((210, 438), (269, 438), kind="orange")
    d.arrow((520, 438), (699, 438), kind="orange")
    d.arrow((740, 405), (740, 384), (395, 384), (395, 283), kind="blue")
    d.text(405, 330, "new adapter, new signal,", 12, LINE["blue"], anchor="start")
    d.text(405, 346, "375 steps", 12, LINE["blue"], anchor="start")
    return d


def pipeline() -> Drawing:
    d = Drawing(1000, 560, "From training to the tables of the paper")
    d.zone(
        20, 20, 960, 130, "Done once on GPUs, about 290 hours (only the benign path is public)", "orange", dashed=True
    )
    d.box(40, 58, 250, 74, "Train the adapters", ("benign: `collect.py benign`", "backdoored: withheld"), "orange")
    d.box(375, 58, 250, 74, "Record signals", ("`collect.py signal`",))
    d.box(710, 58, 250, 74, "Measure behavior", ("marker, loss: `collect.py measure`", "benchmarks: results only"))
    d.zone(20, 180, 960, 118, "Recorded data, 54 MB", "grey")
    d.box(40, 216, 250, 66, "data/signals/", ("452 signals of 3B, block 20",), "grey")
    d.box(375, 216, 250, 66, "data/*/ scores", ("all models, blocks, tokens",), "grey")
    d.box(710, 216, 250, 66, "data/*/ behavior", ("markers, loss, utility, time",), "grey")
    d.zone(20, 328, 960, 214, "CPU, about a minute: `verify.py`", "blue")
    d.box(40, 366, 250, 66, "recompute.py", ("fits the detectors again",), "blue")
    d.box(375, 366, 250, 66, "reproduce.py", ("rebuilds tables and figures",), "blue")
    d.box(710, 366, 250, 66, "claims.py", ("checks the numbers in the text",), "blue")
    d.box(40, 464, 250, 62, "Same scores", ("no decision changes",), "green")
    d.box(375, 464, 250, 62, "results/rebuilt/", ("equal to results/reference/",), "green")
    d.box(710, 464, 250, 62, "621 checks", ("`ok` or `WRONG` for each",), "green")
    d.arrow((290, 95), (374, 95))
    d.arrow((165, 58), (165, 46), (835, 46), (835, 57))
    d.arrow((420, 132), (420, 165), (265, 165), (265, 215))
    d.arrow((500, 132), (500, 215))
    d.text(510, 170, "detectors", 12, MUTED, anchor="start")
    d.arrow((835, 132), (835, 215))
    d.arrow((265, 282), (265, 365))
    d.arrow((375, 249), (332, 249), (332, 385), (291, 385))
    d.arrow((500, 282), (500, 365))
    d.arrow((625, 249), (668, 249), (668, 385), (709, 385))
    d.arrow((760, 282), (760, 314), (560, 314), (560, 365))
    d.arrow((835, 282), (835, 365))
    for x in (165, 500, 835):
        d.arrow((x, 432), (x, 463), kind="green")
    return d


def screening() -> Drawing:
    d = Drawing(1000, 330, "Screening one adapter")
    d.zone(20, 20, 300, 290, "Needs a GPU", "orange", dashed=True)
    d.zone(345, 20, 635, 290, "Runs on a CPU:  python scripts/screen.py", "blue")
    d.box(40, 58, 260, 62, "Adapter and base model", ("and the 32 probes",), "grey")
    d.box(40, 210, 260, 66, "collect.py signal", ("states with and without the adapter",))
    d.box(365, 210, 170, 66, "my_signal.npy", ("32 x 2,048 numbers",))
    d.box(365, 58, 170, 82, "Calibration", ("16 benign and", "16 Naive signals"), "grey")
    d.box(585, 58, 170, 82, "Cutoffs", ("leave out each pair once,", "take the largest score"), "blue")
    d.box(585, 210, 170, 66, "Scores", ("nine detectors",), "blue")
    d.box(805, 130, 155, 72, "Decision", ("flag if", "score > cutoff"), "green")
    d.arrow((170, 120), (170, 209))
    d.arrow((300, 243), (364, 243))
    d.arrow((535, 99), (584, 99))
    d.arrow((535, 243), (584, 243))
    d.arrow((560, 99), (560, 222), (584, 222))
    d.arrow((755, 99), (780, 99), (780, 154), (804, 154))
    d.arrow((755, 243), (780, 243), (780, 178), (804, 178))
    d.text(882, 236, "`results/rebuilt/screening/`", 12, MUTED)
    d.text(882, 252, "one CSV file and one plot", 12, MUTED)
    return d


def modules() -> Drawing:
    d = Drawing(1000, 500, "Modules and what they use")
    d.zone(20, 20, 960, 124, "scripts/: commands for the reviewer", "blue")
    for x, name, line in (
        (40, "claims.py", "stands alone"),
        (225, "reproduce.py", "runs analysis/"),
        (410, "recompute.py", "fits again"),
        (595, "screen.py", "screens adapters"),
        (780, "check_bounds.py", "tests Section 4"),
    ):
        d.box(x, 58, 180, 66, name, (line,), "blue")
    d.zone(20, 184, 470, 222, "analysis/: paper tables and figures", "grey")
    d.box(40, 222, 205, 66, "studies/", ("one module per data folder",), "grey")
    d.box(265, 222, 205, 66, "figures/", ("plots and their style",), "grey")
    d.box(40, 322, 205, 66, "tables/", ("merge and typeset rows",), "grey")
    d.box(265, 322, 205, 66, "measurements/", ("how scores were computed",), "grey")
    d.zone(530, 184, 450, 222, "src/signal_evasion/", "green")
    d.box(550, 222, 195, 66, "screening", ("scores and decisions",), "green")
    d.box(765, 222, 195, 66, "penalties", ("Sections 3 and 4",), "green")
    d.box(550, 322, 195, 66, "detectors/", ("readouts, shift, linear",), "green")
    d.box(765, 322, 195, 66, "recorded, cohorts", ("signals, seeds, names",), "green")
    d.box(20, 438, 960, 44, "data/: measurements and signals", (), "ink")
    d.arrow((315, 124), (315, 183), kind="blue")
    d.arrow((470, 124), (470, 183), kind="blue")
    d.arrow((540, 124), (540, 164), (510, 164), (510, 255), (529, 255), kind="blue")
    d.arrow((725, 124), (725, 221), kind="blue")
    d.arrow((870, 124), (870, 221), kind="blue")
    d.arrow((142, 288), (142, 321))
    d.arrow((647, 288), (647, 321), kind="green")
    d.arrow((490, 355), (529, 355))
    d.arrow((255, 437), (255, 407), kind="grey")
    d.arrow((862, 437), (862, 389), kind="grey")
    return d


DIAGRAMS = (threat_model, training, pipeline, screening, modules)


def main() -> None:
    stale = []
    for draw in DIAGRAMS:
        path = HERE / f"{draw.__name__}.svg"
        new = draw().svg()
        if "--check" not in sys.argv:
            path.write_text(new, encoding="utf-8")
        elif not path.is_file() or path.read_text(encoding="utf-8") != new:
            stale.append(path.name)
    if stale:
        sys.exit(f"Not current: {', '.join(stale)}. Run python docs/diagrams/build.py.")


if __name__ == "__main__":
    main()
