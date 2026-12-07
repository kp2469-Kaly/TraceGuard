"""Build paper/final_report.pdf from final_report.md (needs pandoc and Google Chrome)."""
import pathlib, subprocess, tempfile

HERE = pathlib.Path(__file__).resolve().parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
AFFIL = "Group 4 · CS 572: Unsupervised Machine Learning · Northern Arizona University · Fall 2026"

html = subprocess.run(["pandoc", "final_report.md", "-s", "--mathml", "--css", "paper.css",
                       "--embed-resources", "--resource-path=."],
                      cwd=HERE, check=True, capture_output=True, text=True).stdout
html = html.replace("</header>", f'<p class="affiliation">{AFFIL}</p></header>', 1)
html = html.replace('<h1 id="introduction">', '<div class="cols"><h1 id="introduction">', 1)
html = html.replace("</body>", "</div></body>")
for key in ["Table 3.", "Table 4.", "Figure 1.", "Figure 2.", "Figure 3.", "Figure 4."]:
    i = html.find(key)
    j = max(html.rfind("<table", 0, i), html.rfind("<figure", 0, i))
    html = html[:j] + html[j:].replace(">", ' class="wide">', 1)

with tempfile.TemporaryDirectory() as tmp:
    src = pathlib.Path(tmp) / "paper.html"
    src.write_text(html)
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={HERE / 'final_report.pdf'}", str(src)],
                   check=True, capture_output=True)
print("wrote", HERE / "final_report.pdf")
