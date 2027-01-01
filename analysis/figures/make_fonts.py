"""Convert the paper's fonts to small TrueType files that Matplotlib can embed.

The paper sets sans text in Linux Biolinum and mathematics in Libertinus Math. Both come with TeX
as OpenType files with cubic outlines, which Matplotlib cannot embed as TrueType. This script keeps
the characters that the plots need, converts the outlines and keeps the kerning. The SIL Open Font
License requires another name for a changed font, hence "Plot Sans" and "Plot Serif".

    python analysis/figures/make_fonts.py --source FOLDER_WITH_OTF_FILES --out analysis/figures/fonts
"""

from __future__ import annotations

import argparse
from pathlib import Path

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont, newTable
from fontTools.ttLib.tables._k_e_r_n import KernTable_format_0

# Characters of a plot font and the characters of the source font that provide their shapes.
TEXT = {code: code for code in (*range(0x20, 0x7F), 0xA0, *map(ord, "±²·×–—‘’“”…−‖≤≥→←∞αβγδεθλμρστϵ"))}
VARIABLES = {
    **{ord("A") + i: 0x1D434 + i for i in range(26)},
    **{ord("a") + i: 0x1D44E + i for i in range(26)},
    ord("h"): 0x210E,
    **{ord("α") + i: 0x1D6FC + i for i in range(25)},
    ord("ϵ"): 0x1D716,
}
FONTS = {
    "PlotSans-Regular": ("LinBiolinum_R.otf", "Plot Sans", "Regular", TEXT),
    "PlotSans-Bold": ("LinBiolinum_RB.otf", "Plot Sans", "Bold", TEXT),
    "PlotSerif-Italic": ("LibertinusMath-Regular.otf", "Plot Serif", "Italic", VARIABLES),
}
MAX_ERROR = 0.6  # largest distance between a cubic outline and its replacement, in units of 1/1000 em


def kerning(font: TTFont, glyphs: set[str]) -> dict[tuple[str, str], int]:
    """Horizontal kerning between two glyphs, read from the pair lookups of the font."""
    if "GPOS" not in font:
        return {}
    table = font["GPOS"].table
    wanted = {i for r in table.FeatureList.FeatureRecord if r.FeatureTag == "kern" for i in r.Feature.LookupListIndex}
    pairs: dict[tuple[str, str], int] = {}
    for index in sorted(wanted):
        for sub in table.LookupList.Lookup[index].SubTable:
            sub = getattr(sub, "ExtSubTable", sub)
            if sub.LookupType != 2:
                continue
            for i, left in enumerate(sub.Coverage.glyphs):
                if left not in glyphs:
                    continue
                if sub.Format == 1:
                    found = [(r.SecondGlyph, r.Value1) for r in sub.PairSet[i].PairValueRecord]
                else:
                    row = sub.Class1Record[sub.ClassDef1.classDefs.get(left, 0)].Class2Record
                    found = [(right, row[sub.ClassDef2.classDefs.get(right, 0)].Value1) for right in glyphs]
                for right, value in found:
                    amount = getattr(value, "XAdvance", 0) if value is not None else 0
                    if right in glyphs and amount:
                        pairs.setdefault((left, right), amount)
    return pairs


def convert(source: Path, family: str, style: str, characters: dict[int, int], out: Path) -> tuple[int, int]:
    """Write one TrueType file. Returns the numbers of glyphs and of kerning pairs."""
    font = TTFont(source)
    outlines, cmap = font.getGlyphSet(), font.getBestCmap()
    cmap = {code: cmap[shape] for code, shape in characters.items() if shape in cmap}
    order = [".notdef", *dict.fromkeys(cmap.values())]
    glyphs, metrics = {}, {}
    for name in order:
        recording = DecomposingRecordingPen(outlines)
        outlines[name].draw(recording)
        pen = TTGlyphPen(None)
        recording.replay(Cu2QuPen(pen, MAX_ERROR, reverse_direction=True))
        glyphs[name] = pen.glyph()
        metrics[name] = (outlines[name].width, 0)
    builder = FontBuilder(font["head"].unitsPerEm, isTTF=True)
    builder.setupGlyphOrder(order)
    builder.setupCharacterMap(cmap)
    builder.setupGlyf(glyphs)
    builder.setupHorizontalMetrics(
        {
            name: (width, builder.font["glyf"][name].xMin if glyphs[name].numberOfContours else 0)
            for name, (width, _) in metrics.items()
        }
    )
    ascent, descent = font["hhea"].ascent, font["hhea"].descent
    builder.setupHorizontalHeader(ascent=ascent, descent=descent)
    old = font["name"]
    builder.setupNameTable(
        dict(
            copyright=old.getDebugName(0).replace("\n", " "),
            familyName=family,
            styleName=style,
            uniqueFontIdentifier=f"{family} {style}",
            fullName=f"{family} {style}",
            psName=f"{family}-{style}".replace(" ", ""),
            version="Version 1.0",
            description=f"A subset of {old.getDebugName(4)} with quadratic outlines."
            " The original font has a different name.",
            licenseDescription="SIL Open Font License, Version 1.1",
            licenseInfoURL="https://openfontlicense.org",
        )
    )
    bold, italic = style == "Bold", style == "Italic"
    selection = 0x20 * bold | 0x01 * italic | 0x40 * (style == "Regular")
    builder.setupOS2(
        sTypoAscender=ascent,
        sTypoDescender=descent,
        usWinAscent=ascent,
        usWinDescent=-descent,
        sxHeight=font["OS/2"].sxHeight,
        sCapHeight=font["OS/2"].sCapHeight,
        usWeightClass=700 if bold else 400,
        fsSelection=selection,
    )
    builder.setupPost(italicAngle=font["post"].italicAngle)
    builder.font["head"].macStyle = bold | 2 * italic
    builder.font["head"].created = builder.font["head"].modified = font["head"].modified  # a fixed date
    builder.font.recalcTimestamp = False
    pairs = kerning(font, set(order))
    kern, table = newTable("kern"), KernTable_format_0()
    table.version, table.coverage, table.apple, table.kernTable = 0, 1, False, pairs
    kern.version, kern.kernTables = 0, [table]
    builder.font["kern"] = kern
    builder.save(out)
    return len(order), len(pairs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, (file, family, style, characters) in FONTS.items():
        glyphs, pairs = convert(args.source / file, family, style, characters, args.out / f"{name}.ttf")
        size = (args.out / f"{name}.ttf").stat().st_size
        print(f"{name}.ttf: {glyphs} glyphs, {pairs} kerning pairs, {size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
