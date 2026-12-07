"""Build final_report.docx from final_report.md, then export final_report.pdf with Microsoft Word.

Needs pandoc and Microsoft Word for Mac. Run from anywhere: python3 paper/build_paper.py
"""
import pathlib
import re
import shutil
import subprocess
import tempfile
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
DOCX = HERE / "final_report.docx"
PDF = HERE / "final_report.pdf"
AUTHOR = "Kalyana Balaji Rajgopal Pabbisetty"
TITLE = "TraceGuard: Context-Aware Self-Supervised Anomaly Detection for Autonomous AI Agent Workflows"
SUBJECT = "CS 572 Final Project Paper, Group 4"

FONT = '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="Times New Roman" w:cs="Times New Roman"/>'
PT = lambda half: f'<w:sz w:val="{half}"/><w:szCs w:val="{half}"/>'

# style id -> (pPr, rPr); 10 pt body, conference look
STYLES = {
    "Normal": ('<w:spacing w:after="0" w:line="228" w:lineRule="auto"/><w:jc w:val="both"/>', FONT + PT(20)),
    "BodyText": ('<w:spacing w:before="0" w:after="80"/>', ""),
    "FirstParagraph": ("", ""),
    "Compact": ('<w:spacing w:before="0" w:after="30"/>', ""),
    "Title": ('<w:spacing w:before="0" w:after="100"/><w:jc w:val="center"/>', '<w:b/>' + PT(32)),
    "Author": ('<w:spacing w:before="0" w:after="0"/><w:jc w:val="center"/>', PT(22)),
    "Date": ('<w:spacing w:before="40" w:after="140"/><w:jc w:val="center"/>', '<w:i/>' + PT(19)),
    "Abstract": ('<w:spacing w:before="0" w:after="100"/><w:ind w:left="360" w:right="360"/><w:jc w:val="both"/>', PT(19)),
    "Heading1": ('<w:keepNext/><w:spacing w:before="160" w:after="60"/><w:jc w:val="left"/><w:outlineLvl w:val="0"/>',
                 FONT + '<w:b/><w:color w:val="000000"/>' + PT(22)),
    "Heading2": ('<w:keepNext/><w:spacing w:before="100" w:after="40"/><w:jc w:val="left"/><w:outlineLvl w:val="1"/>',
                 FONT + '<w:b/><w:i/><w:color w:val="000000"/>' + PT(20)),
    "Caption": ('<w:spacing w:before="40" w:after="120"/><w:jc w:val="both"/>', PT(17)),
    "TableCaption": ('<w:keepNext/><w:spacing w:before="80" w:after="40"/>', ""),
    "ImageCaption": ("", ""),
    "CaptionedFigure": ('<w:keepNext/><w:spacing w:before="80" w:after="0"/><w:jc w:val="center"/>', ""),
    "Figure": ('<w:keepNext/><w:jc w:val="center"/>', ""),
    "Bibliography": ('<w:spacing w:after="40"/><w:ind w:left="360" w:hanging="360"/><w:jc w:val="left"/>', PT(17)),
    "Hyperlink": ("", '<w:color w:val="000000"/>'),
}


def restyle(styles_xml: str) -> str:
    styles_xml = re.sub(r"<w:rPrDefault>.*?</w:rPrDefault>",
                        f"<w:rPrDefault><w:rPr>{FONT}{PT(20)}<w:lang w:val=\"en-US\"/></w:rPr></w:rPrDefault>",
                        styles_xml, flags=re.S)
    for sid, (ppr, rpr) in STYLES.items():
        m = re.search(r'(<w:style [^>]*w:styleId="%s"[^>]*>)(.*?)(</w:style>)' % sid, styles_xml, re.S)
        if not m:
            continue
        body = re.sub(r"<w:pPr\s*/>|<w:pPr>.*?</w:pPr>|<w:rPr\s*/>|<w:rPr>.*?</w:rPr>", "", m.group(2), flags=re.S)
        body += (f"<w:pPr>{ppr}</w:pPr>" if ppr else "") + (f"<w:rPr>{rpr}</w:rPr>" if rpr else "")
        styles_xml = styles_xml[:m.start()] + m.group(1) + body + m.group(3) + styles_xml[m.end():]
    # small table text
    styles_xml = styles_xml.replace("</w:styles>",
        '<w:style w:type="paragraph" w:customStyle="1" w:styleId="TableText"><w:name w:val="Table Text"/>'
        '<w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:keepLines/><w:spacing w:before="10" w:after="10"/><w:jc w:val="left"/></w:pPr>'
        f'<w:rPr>{PT(16)}</w:rPr></w:style></w:styles>')
    return styles_xml


MARGINS = '<w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1080" w:right="1008" w:bottom="1080" w:left="1008" w:header="720" w:footer="576" w:gutter="0"/>'


def sect(cols: int, final: bool = False) -> str:
    footer = '<w:footerReference w:type="default" r:id="rIdFooterPg"/>'
    body = (f'{footer}<w:type w:val="continuous"/>{MARGINS}'
            f'<w:cols w:num="{cols}" w:space="360"/>')
    return f"<w:sectPr>{body}</w:sectPr>" if final else f'<w:p><w:pPr><w:sectPr>{body}</w:sectPr></w:pPr></w:p>'


OPEN_RE = re.compile(r"<(w:p|w:tbl)([ >/])")


def top_level_blocks(body: str) -> list:
    """Split <w:body> content into top-level <w:p>/<w:tbl> elements, keeping anything between them."""
    blocks, i = [], 0
    while True:
        m = OPEN_RE.search(body, i)
        if not m:
            if body[i:].strip():
                blocks.append(body[i:])
            return blocks
        name, start = m.group(1), m.start()
        if body[i:start].strip():
            blocks.append(body[i:start])
        tag_end = body.index(">", start) + 1
        if body[start:tag_end].rstrip(">").rstrip().endswith("/"):  # self-closing
            blocks.append(body[start:tag_end]); i = tag_end; continue
        tok = re.compile(r"<%s(?=[ >/])[^>]*?(/?)>|</%s>" % (name, name))
        depth, j = 0, start
        while True:
            t = tok.search(body, j)
            if t.group(0).startswith("</"):
                depth -= 1
            elif not t.group(1):
                depth += 1
            j = t.end()
            if depth == 0:
                break
        blocks.append(body[start:j]); i = j


def relayout(doc: str) -> str:
    body_start = doc.index("<w:body>") + len("<w:body>")
    body_end = doc.rindex("<w:sectPr")
    body = doc[body_start:body_end]

    # small, left-aligned text inside tables; tables full width of their column
    def fix_table(m):
        t = m.group(0)
        t = re.sub(r'<w:pStyle w:val="Compact"\s*/>', '<w:pStyle w:val="TableText"/>', t)
        t = re.sub(r'<w:tblW [^>]*/>', '<w:tblW w:w="5000" w:type="pct"/>', t)
        t = re.sub(r"<w:tblBorders>.*?</w:tblBorders>", "", t, flags=re.S)
        t = t.replace("</w:tblPr>", '<w:tblBorders><w:top w:val="single" w:sz="10" w:space="0" w:color="000000"/>'
                      '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="000000"/></w:tblBorders></w:tblPr>', 1)
        # rule under the header row
        first_row_end = t.find("</w:tr>")
        head = re.sub(r"<w:tcPr\s*/>|<w:tcPr>", '<w:tcPr><w:tcBorders><w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/></w:tcBorders>', t[:first_row_end])
        head = head.replace("</w:tcBorders><w:tcPr>", "</w:tcBorders>").replace("</w:tcBorders><w:p>", "</w:tcBorders></w:tcPr><w:p>")
        t = head + t[first_row_end:]
        t = t.replace("Isolation Forest", "Isolation\u00a0Forest")
        # first column (method / benchmark names) gets twice the width of the numeric columns
        cols = re.findall(r"<w:gridCol [^>]*/>", t)
        if len(cols) >= 6:
            unit = 10000 // (len(cols) + 1)
            grid = "".join(f'<w:gridCol w:w="{unit * (2 if n == 0 else 1)}"/>' for n in range(len(cols)))
            t = re.sub(r"<w:tblGrid>.*?</w:tblGrid>", f"<w:tblGrid>{grid}</w:tblGrid>", t, flags=re.S)
        return t
    body = re.sub(r"<w:tbl>.*?</w:tbl>", fix_table, body, flags=re.S)

    # top-level paragraphs/tables
    blocks = top_level_blocks(body)
    text = lambda b: "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", b))
    out, cur_cols = [], 1
    wide_keys = ("Table 3.", "Table 4.", "Figure 1.", "Figure 2.", "Figure 3.", "Figure 4.")
    k = 0
    while k < len(blocks):
        b = blocks[k]
        t = text(b)
        if cur_cols == 1 and t.startswith("1. Introduction"):
            out.append(sect(1))
            cur_cols = 2
        # a wide item = table caption + table, or a captioned figure (image paragraph + caption)
        group = None
        if cur_cols == 2 and 'TableCaption' in b and t.startswith(wide_keys):
            group = [b, blocks[k + 1]]
        elif cur_cols == 2 and "<w:drawing>" in b and k + 1 < len(blocks) and text(blocks[k + 1]).startswith(wide_keys):
            group = [b, blocks[k + 1]]
        if group:
            out.append(sect(2))
            out.extend(group)
            out.append(sect(1))
            k += 2
            continue
        out.append(b)
        k += 1
    new_body = "".join(out)
    return doc[:body_start] + new_body + sect(2, final=True) + "</w:body></w:document>"


FOOTER_XML = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
              '<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
              '<w:p><w:pPr><w:jc w:val="center"/></w:pPr>'
              '<w:r><w:rPr><w:sz w:val="18"/></w:rPr><w:fldChar w:fldCharType="begin"/></w:r>'
              '<w:r><w:rPr><w:sz w:val="18"/></w:rPr><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>'
              '<w:r><w:rPr><w:sz w:val="18"/></w:rPr><w:fldChar w:fldCharType="separate"/></w:r>'
              '<w:r><w:rPr><w:sz w:val="18"/></w:rPr><w:t>1</w:t></w:r>'
              '<w:r><w:rPr><w:sz w:val="18"/></w:rPr><w:fldChar w:fldCharType="end"/></w:r></w:p></w:ftr>')


def core_props(xml: str) -> str:
    xml = re.sub(r"<dc:creator>.*?</dc:creator>", f"<dc:creator>{AUTHOR}</dc:creator>", xml, flags=re.S)
    xml = re.sub(r"<dc:title>.*?</dc:title>", f"<dc:title>{TITLE}</dc:title>", xml, flags=re.S)
    if "<dc:subject>" not in xml:
        xml = xml.replace("</cp:coreProperties>", f"<dc:subject>{SUBJECT}</dc:subject></cp:coreProperties>")
    if "<cp:lastModifiedBy>" not in xml:
        xml = xml.replace("</cp:coreProperties>", f"<cp:lastModifiedBy>{AUTHOR}</cp:lastModifiedBy></cp:coreProperties>")
    return xml


def rewrite_zip(src: pathlib.Path, dst: pathlib.Path, edits: dict, extra: dict = {}):
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename in edits:
                data = edits[item.filename](data.decode("utf-8")).encode("utf-8")
            zout.writestr(item, data)
        for name, data in extra.items():
            zout.writestr(name, data)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        ref, ref2, raw = tmp / "ref.docx", tmp / "reference.docx", tmp / "raw.docx"
        ref.write_bytes(subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"],
                                       check=True, capture_output=True).stdout)
        rewrite_zip(ref, ref2, {"word/styles.xml": restyle})
        subprocess.run(["pandoc", "final_report.md", "-o", str(raw), "--reference-doc", str(ref2),
                        "--resource-path=."], cwd=HERE, check=True)

        def rels(xml):
            return xml.replace("</Relationships>",
                '<Relationship Id="rIdFooterPg" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer_pg.xml"/></Relationships>')

        def types(xml):
            return xml.replace("</Types>",
                '<Override PartName="/word/footer_pg.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/></Types>')

        rewrite_zip(raw, DOCX, {"word/document.xml": relayout, "docProps/core.xml": core_props,
                                "word/_rels/document.xml.rels": rels, "[Content_Types].xml": types},
                    {"word/footer_pg.xml": FOOTER_XML})

    # Export the PDF from Microsoft Word itself
    if PDF.exists():
        PDF.unlink()
    script = f'''
    tell application "Microsoft Word"
        set d to open file name (POSIX file "{DOCX}" as text)
        delay 2
        save as d file name (POSIX file "{PDF}" as text) file format format PDF
        close d saving no
    end tell'''
    subprocess.run(["osascript", "-e", script], check=True)
    print("wrote", DOCX.name, "and", PDF.name)


if __name__ == "__main__":
    main()
