"""Render the editable CDC diagrams to one-page vector PDFs with Chromium."""

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from xml.etree import ElementTree


def render_figure(browser, source, output, scratch):
    """Print an SVG inline on a page with the same dimensions as its canvas."""
    svg = source.read_text(encoding="utf-8")
    root = ElementTree.fromstring(svg)
    width, height = (int(root.attrib[axis]) for axis in ("width", "height"))
    html = scratch / (source.stem + ".html")
    html.write_text(
        '<!doctype html><meta charset="utf-8"><style>'
        f'@page {{ size: {width}px {height}px; margin: 0; }}'
        'body { margin: 0; print-color-adjust: exact; } svg { display: block; }'
        '</style>' + svg,
        encoding="utf-8",
    )
    temporary_pdf = scratch / output.name
    result = subprocess.run(
        [str(browser), "--headless", "--no-first-run", "--no-pdf-header-footer",
         f"--user-data-dir={scratch / 'browser'}", f"--print-to-pdf={temporary_pdf}",
         html.as_uri()],
        capture_output=True, text=True, errors="replace", timeout=45,
    )
    if result.returncode or not temporary_pdf.is_file():
        raise RuntimeError(f"{source.name}: {result.stderr.strip()}")
    output.write_bytes(temporary_pdf.read_bytes())
    print(output)


def main():
    """Read the SVGs in the report and export them to the chosen directory."""
    figures = Path(__file__).resolve().parents[1] / "report" / "figures"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", required=True, help="Chromium, Chrome or Edge executable")
    parser.add_argument("--output-dir", type=Path, default=figures, help="default: report/figures")
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="cdc-figures-") as directory:
        scratch = Path(directory)
        for name in ("cdc_pipeline", "dcm_geometry", "reachable_distance"):
            render_figure(args.browser, figures / "source" / f"{name}.svg",
                          output_dir / f"{name}.pdf", scratch)


if __name__ == "__main__":
    main()
