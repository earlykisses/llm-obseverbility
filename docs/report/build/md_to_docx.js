// Markdown (the subset used in docs/) -> styled .docx with cover page, TOC, header/footer, tables, images, code.
//   node docs/report/build/md_to_docx.js <config.json>
// config: { out, title, subtitle, meta: [..lines], baseDir, files: [..md paths] }
// `docx` is resolved from NODE_PATH (installed outside the repo).
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell, WidthType, ShadingType,
  BorderStyle, AlignmentType, ImageRun, TableOfContents, Header, Footer, PageNumber, PageBreak, LevelFormat,
  ExternalHyperlink, TabStopType,
} = require("docx");

const cfg = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const PAGE_W = 11906, PAGE_H = 16838, MARGIN = 1134; // A4, 2 cm margins
const CONTENT_W = PAGE_W - 2 * MARGIN; // DXA
const CONTENT_PX = Math.round((CONTENT_W / 1440) * 96);
const FONT = "Calibri", MONO = "Consolas";
const BLUE = "1F4E79", GREY = "F2F2F2", BORDER = "BFBFBF", HEAD_FILL = "DCE6F2";

// ------------------------------------------------------------------ inline formatting
function inline(text, base = {}) {
  const runs = [];
  const re = /(\*\*([^*]+)\*\*|`([^`]+)`|\[([^\]]+)\]\(([^)]+)\)|<(https?:\/\/[^>]+)>)/g;
  let last = 0, m;
  const plain = (s) => s && runs.push(new TextRun({ text: s, ...base }));
  while ((m = re.exec(text))) {
    plain(text.slice(last, m.index));
    if (m[2]) runs.push(...inline(m[2], { ...base, bold: true })); // bold may contain `code`
    else if (m[3]) runs.push(new TextRun({ ...base, text: m[3], font: MONO, size: (base.size || 22) - 3, color: "7A2E0E" }));
    else if (m[4]) {
      const url = m[5];
      if (/^https?:/.test(url)) {
        runs.push(new ExternalHyperlink({ link: url, children: [new TextRun({ text: m[4], style: "Hyperlink", ...base })] }));
      } else {
        runs.push(new TextRun({ text: m[4], ...base }));
        runs.push(new TextRun({ text: ` (${url})`, color: "595959", ...base }));
      }
    } else if (m[6]) {
      runs.push(new ExternalHyperlink({ link: m[6], children: [new TextRun({ text: m[6], style: "Hyperlink", ...base })] }));
    }
    last = re.lastIndex;
  }
  plain(text.slice(last));
  return runs;
}

// ------------------------------------------------------------------ images
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
let figNo = 0;
function image(src, caption) {
  const file = path.resolve(cfg.baseDir, src);
  if (!fs.existsSync(file)) return [new Paragraph({ children: [new TextRun({ text: `[missing image ${src}]`, color: "C00000" })] })];
  const { w, h } = pngSize(file);
  const maxH = 860; // px, leave room for the caption on the page
  let width = CONTENT_PX, height = Math.round((h / w) * width);
  if (height > maxH) { height = maxH; width = Math.round((w / h) * height); }
  figNo += 1;
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: fs.readFileSync(file), transformation: { width, height },
        altText: { title: caption, description: caption, name: path.basename(file) } })],
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER, spacing: { after: 200 },
      children: [new TextRun({ text: `Figure ${figNo}. ${caption}`, italics: true, size: 18, color: "595959" })],
    }),
  ];
}

// ------------------------------------------------------------------ tables
function table(lines) {
  const rows = lines
    .filter((l) => !/^\|\s*:?-{2,}/.test(l.trim()))
    .map((l) => l.trim().replace(/^\|/, "").replace(/\|$/, "").replace(/\\\|/g, "\u0001").split("|")
      .map((c) => c.replace(/\u0001/g, "|").trim()));
  const ncol = Math.max(...rows.map((r) => r.length));
  rows.forEach((r) => { while (r.length < ncol) r.push(""); });
  const len = (s) => s.replace(/\*\*|`/g, "").length;
  const weights = [...Array(ncol).keys()].map((i) => Math.max(4, Math.min(60, Math.max(...rows.map((r) => len(r[i]))))));
  const total = weights.reduce((a, b) => a + b, 0);
  let widths = weights.map((w) => Math.max(700, Math.floor((w / total) * CONTENT_W)));
  const scale = CONTENT_W / widths.reduce((a, b) => a + b, 0);
  widths = widths.map((w) => Math.floor(w * scale));
  widths[widths.length - 1] += CONTENT_W - widths.reduce((a, b) => a + b, 0);
  const size = ncol >= 7 ? 15 : ncol >= 5 ? 17 : 19;
  const border = { style: BorderStyle.SINGLE, size: 4, color: BORDER };
  const borders = { top: border, bottom: border, left: border, right: border };
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: widths,
    rows: rows.map((r, ri) => new TableRow({
      tableHeader: ri === 0, cantSplit: true,
      children: r.map((c, ci) => new TableCell({
        width: { size: widths[ci], type: WidthType.DXA }, borders,
        shading: ri === 0 ? { fill: HEAD_FILL, type: ShadingType.CLEAR, color: "auto" } : undefined,
        margins: { top: 50, bottom: 50, left: 80, right: 80 },
        children: [new Paragraph({ spacing: { before: 0, after: 0 }, children: inline(c, { size, bold: ri === 0 ? true : undefined }) })],
      })),
    })),
  });
}

// ------------------------------------------------------------------ block parser
let numInstance = 0;
function blocks(md) {
  const out = [];
  const lines = md.replace(/\r/g, "").split("\n");
  let i = 0, para = [];
  const flush = () => {
    if (para.length) out.push(new Paragraph({ spacing: { after: 120 }, children: inline(para.join(" ")) }));
    para = [];
  };
  while (i < lines.length) {
    const line = lines[i];
    const t = line.trim();
    if (!t) { flush(); i++; continue; }
    if (t.startsWith("```")) {
      flush(); i++;
      const code = [];
      while (i < lines.length && !lines[i].trim().startsWith("```")) code.push(lines[i++]);
      i++;
      code.forEach((c, k) => out.push(new Paragraph({
        shading: { fill: GREY, type: ShadingType.CLEAR, color: "auto" },
        spacing: { before: k === 0 ? 80 : 0, after: k === code.length - 1 ? 160 : 0 }, keepLines: true,
        children: [new TextRun({ text: c || " ", font: MONO, size: 16 })],
      })));
      continue;
    }
    const h = /^(#{1,4})\s+(.*)$/.exec(t);
    if (h) {
      flush();
      const level = [HeadingLevel.HEADING_1, HeadingLevel.HEADING_2, HeadingLevel.HEADING_3, HeadingLevel.HEADING_4][h[1].length - 1];
      out.push(new Paragraph({ heading: level, children: inline(h[2]) }));
      i++; continue;
    }
    const img = /^!\[([^\]]*)\]\(([^)]+)\)$/.exec(t);
    if (img) { flush(); out.push(...image(img[2], img[1])); i++; continue; }
    if (t.startsWith("|")) {
      flush();
      const tl = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) tl.push(lines[i++]);
      out.push(table(tl));
      out.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
      continue;
    }
    if (t.startsWith("> ")) {
      flush();
      const q = [];
      while (i < lines.length && lines[i].trim().startsWith(">")) q.push(lines[i++].trim().replace(/^>\s?/, ""));
      out.push(new Paragraph({
        shading: { fill: "EAF1FB", type: ShadingType.CLEAR, color: "auto" },
        border: { left: { style: BorderStyle.SINGLE, size: 18, color: "2E75B6", space: 8 } },
        spacing: { before: 80, after: 160 }, indent: { left: 200 }, children: inline(q.join(" ")),
      }));
      continue;
    }
    const li = /^(\s*)([-*]|\d+\.)\s+(.*)$/.exec(line);
    if (li) {
      flush();
      const numbered = /\d+\./.test(li[2]);
      if (numbered) numInstance += 1;
      const inst = numInstance;
      while (i < lines.length) {
        const m = /^(\s*)([-*]|\d+\.)\s+(.*)$/.exec(lines[i]);
        if (!m) {
          // continuation line of the previous item (indented text)
          if (lines[i].trim() && /^\s{2,}/.test(lines[i]) && out.length) {
            const prev = out[out.length - 1];
            prev.addChildElement(new TextRun({ text: " " }));
            inline(lines[i].trim()).forEach((r) => prev.addChildElement(r));
            i++; continue;
          }
          break;
        }
        const level = Math.min(2, Math.floor(m[1].length / 2));
        const isNum = /\d+\./.test(m[2]);
        out.push(new Paragraph({
          numbering: isNum ? { reference: "num", level, instance: inst } : { reference: "bullet", level },
          spacing: { after: 60 }, children: inline(m[3]),
        }));
        i++;
      }
      continue;
    }
    para.push(t); i++;
  }
  flush();
  return out;
}

// ------------------------------------------------------------------ document
const body = [];
cfg.files.forEach((f) => body.push(...blocks(fs.readFileSync(path.resolve(f), "utf8"))));

const cover = [
  new Paragraph({ spacing: { before: 2600 }, children: [] }),
  new Paragraph({ alignment: AlignmentType.LEFT, spacing: { after: 240 },
    border: { bottom: { style: BorderStyle.SINGLE, size: 12, color: BLUE, space: 6 } },
    children: [new TextRun({ text: cfg.title, bold: true, size: 56, color: BLUE, font: FONT })] }),
  new Paragraph({ spacing: { after: 600 }, children: [new TextRun({ text: cfg.subtitle, size: 30, color: "404040" })] }),
  ...cfg.meta.map((m) => new Paragraph({ spacing: { after: 80 }, children: inline(m, { size: 22, color: "404040" }) })),
  new Paragraph({ children: [new PageBreak()] }),
  new Paragraph({ spacing: { after: 200 }, children: [new TextRun({ text: "Contents", bold: true, size: 32, color: BLUE })] }),
  new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }),
  new Paragraph({ children: [new PageBreak()] }),
];

const heading = (size, before, after, color, pageBreakBefore = false) => ({
  run: { font: FONT, size, bold: true, color },
  paragraph: { spacing: { before, after }, keepNext: true, keepLines: true, pageBreakBefore },
});

const doc = new Document({
  creator: "llm-observability", title: cfg.title, description: cfg.subtitle,
  features: { updateFields: true },
  styles: {
    default: { document: { run: { font: FONT, size: 22 }, paragraph: { spacing: { line: 276 } } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, ...heading(36, 240, 200, BLUE, true), paragraph: { ...heading(36, 240, 200, BLUE, true).paragraph, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, ...heading(28, 320, 140, BLUE), paragraph: { ...heading(28, 320, 140, BLUE).paragraph, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true, ...heading(24, 240, 100, "2E75B6"), paragraph: { ...heading(24, 240, 100, "2E75B6").paragraph, outlineLevel: 2 } },
      { id: "Heading4", name: "Heading 4", basedOn: "Normal", next: "Normal", quickFormat: true, ...heading(22, 200, 80, "404040"), paragraph: { ...heading(22, 200, 80, "404040").paragraph, outlineLevel: 3 } },
    ],
  },
  numbering: {
    config: [
      { reference: "bullet", levels: [0, 1, 2].map((l) => ({ level: l, format: LevelFormat.BULLET, text: ["•", "–", "▪"][l],
        alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 400 + l * 360, hanging: 260 } } } })) },
      { reference: "num", levels: [0, 1, 2].map((l) => ({ level: l, format: [LevelFormat.DECIMAL, LevelFormat.LOWER_LETTER, LevelFormat.LOWER_ROMAN][l],
        text: `%${l + 1}.`, alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 400 + l * 360, hanging: 300 } } } })) },
    ],
  },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: PAGE_H }, margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } }, titlePage: true },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
      children: [new TextRun({ text: cfg.title, size: 16, color: "808080" })] })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      tabStops: [{ type: TabStopType.RIGHT, position: CONTENT_W }],
      children: [new TextRun({ children: ["Page ", PageNumber.CURRENT, " of ", PageNumber.TOTAL_PAGES], size: 16, color: "808080" })] })] }) },
    children: [...cover, ...body],
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(cfg.out, buf);
  console.log(`${cfg.out}: ${(buf.length / 1048576).toFixed(2)} MB, ${figNo} figures`);
});
