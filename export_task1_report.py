"""Export the brief Task 1 report as exactly two A4 PDF pages."""
from pathlib import Path
import os
import re
import textwrap

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "project_apollo" / ".matplotlib-cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def main():
    source = (ROOT / "TASK_1_REPORT.md").read_text()
    first, second = source.split("## Experiments and measured accuracy", 1)
    pages = [first, "## Experiments and measured accuracy" + second]
    with PdfPages(ROOT / "TASK_1_REPORT.pdf") as pdf:
        for number, page in enumerate(pages, 1):
            lines = []
            for paragraph in page.strip().split("\n\n"):
                paragraph = re.sub(r"\[([^]]+)\]\(([^)]+)\)", r"\1 (\2)", paragraph)
                paragraph = paragraph.replace("`", "").replace("**", "")
                if paragraph.startswith("#"):
                    lines.append((paragraph.lstrip("# "), True))
                else:
                    for part in re.split(r"\n(?=- )", paragraph):
                        text = " ".join(part.split())
                        lines.extend((line, False) for line in textwrap.wrap(text, width=93))
                lines.append(("", False))
            fig = plt.figure(figsize=(8.27, 11.69))
            leading = min(0.023, 0.85 / len(lines))
            for i, (line, heading) in enumerate(lines):
                fig.text(0.085, 0.945 - i * leading, line, va="top",
                         fontsize=11 if heading else 9.5,
                         fontweight="bold" if heading else "normal", fontfamily="DejaVu Sans",
                         parse_math=False)
            fig.text(0.5, 0.04, f"Week 1 | Task 1 | {number}/2", ha="center", fontsize=9)
            pdf.savefig(fig)
            plt.close(fig)
    print("Wrote TASK_1_REPORT.pdf (2 pages)")


if __name__ == "__main__":
    main()
