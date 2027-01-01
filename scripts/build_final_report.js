// Dựng bản Word của báo cáo tổng kết từ docs/Final_report_Project_2.md.
// Cần: npm install docx@9 image-size (đặt NODE_PATH nếu cài ngoài repo). Chạy ở gốc repo:
//   node scripts/build_final_report.js
// Sau đó chạy scripts/finalize_final_report.ps1 để Word cập nhật mục lục và xuất PDF.
const fs = require("fs");
const D = require("docx");
const { imageSize } = require("image-size");
const SRC = "docs/Final_report_Project_2.md", OUT = "docs/Final_report_Project_2.docx";
const FONT = "Times New Roman", MONO = "Consolas";
const W = 9071; // bề rộng phần chữ (dxa) = 16 cm
const CM = 567;

// ---------- chữ trong dòng: **đậm**, *nghiêng*, `mã`, liên kết ----------
const nb = (s) => s.replace(/\b(Figure|Table|Listing|Section|Chapter|Appendix) (?=[A-C]?\d|[A-C]\b)/g, "$1\u00A0");
function runs(text, o = {}) {
  const out = [], mono = o.mono || 22, base = { ...o }; delete base.mono;
  const re = /(\*\*.+?\*\*|`[^`]+`|\*[^*\s][^*]*\*|https?:\/\/\S+[^\s.,)]|@@\d{4}\.\d{5})/g;
  for (const p of text.split(re)) {
    if (!p) continue;
    if (p.startsWith("**")) out.push(...runs(p.slice(2, -2), { ...o, bold: true }));
    else if (p.startsWith("`")) out.push(new D.TextRun({ ...base, text: p.slice(1, -1), font: MONO, size: mono, noProof: true, italics: false }));
    else if (/^\*[^*]/.test(p) && p.endsWith("*") && p.length > 2) out.push(...runs(p.slice(1, -1), { ...o, italics: true }));
    else if (/^https?:/.test(p)) out.push(new D.ExternalHyperlink({ link: p, children: [new D.TextRun({ ...base, text: p, noProof: true })] }));
    else if (p.startsWith("@@")) out.push(new D.ExternalHyperlink({ link: "https://arxiv.org/abs/" + p.slice(2), children: [new D.TextRun({ ...base, text: "arXiv:" + p.slice(2), noProof: true })] }));
    else out.push(new D.TextRun({ ...base, text: nb(p) }));
  }
  return out;
}
const P = (text, style, o = {}) => new D.Paragraph({ style, children: runs(text, o.run), ...o.par });

// ---------- chú thích: câu đầu vào danh mục hình/bảng, phần còn lại nối liền bằng style separator ----------
function caption(line, kind, keepNext) {
  const t = line.replace(/^\*|\*$/g, "");
  const m = kind === "Listing" ? t.match(/^(.*?)( \(`.*)$/) : t.match(/^(\w+ \w+\. .*?[.?])( .*)$/);
  const head = m ? m[1] : t, rest = m ? m[2] : "";
  const style = kind + "Caption", run = { mono: 20 };
  if (!rest) return [new D.Paragraph({ style, keepNext, children: runs(head, run) })];
  return [new D.Paragraph({ style, keepNext, run: { vanish: true, specVanish: true }, children: runs(head, run) }),
          new D.Paragraph({ style: kind + "Note", keepNext, children: runs(rest, run) })];
}

// ---------- bảng ----------
function table(rows) {
  const cells = rows.map((r) => r.replace(/^\||\|$/g, "").split("|").map((c) => c.trim()));
  const n = cells[0].length, plain = (s) => s.replace(/[*`]/g, "");
  const min = [], max = [];
  for (let j = 0; j < n; j++) {
    const col = cells.map((r) => r[j]);
    min[j] = Math.max(4, ...col.map((c) => Math.max(...plain(c).split(/\s+/).map((w) => w.length * (c.includes("`") ? 1.25 : 1))))) + 2;
    max[j] = Math.max(min[j], ...col.map((c, i) => plain(c).length * (i ? 1 : 0.6)));
  }
  const unit = 118; // độ rộng trung bình một chữ cỡ 11 (dxa)
  const sm = min.reduce((a, b) => a + b * unit, 0), extra = max.map((x, j) => Math.sqrt(x - min[j] + 1)), se = extra.reduce((a, b) => a + b, 0);
  let w = min.map((x, j) => Math.floor(x * unit * Math.min(1, W / sm) + Math.max(0, W - sm) * extra[j] / se));
  w[0] += W - w.reduce((a, b) => a + b, 0);
  const num = [...Array(n).keys()].map((j) => cells.slice(1).every((r) => /^[\s\d.,+\-−–*%/<→() a-z·×]*$/.test(r[j]) && plain(r[j]).length <= 20 && /^[\d+\-−–<*]/.test(r[j] || "–")));
  const b = { style: D.BorderStyle.SINGLE, size: 4, color: "808080" };
  return new D.Table({
    width: { size: W, type: D.WidthType.DXA }, columnWidths: w, layout: D.TableLayoutType.FIXED,
    borders: { top: b, bottom: b, left: b, right: b, insideHorizontal: b, insideVertical: b },
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    rows: cells.map((r, i) => new D.TableRow({
      tableHeader: i === 0, cantSplit: true,
      children: r.map((c, j) => new D.TableCell({
        width: { size: w[j], type: D.WidthType.DXA }, verticalAlign: D.VerticalAlign.CENTER,
        shading: i === 0 ? { type: D.ShadingType.CLEAR, fill: "E7E7E7", color: "auto" } : undefined,
        children: [new D.Paragraph({ style: "TableText", keepNext: i < cells.length - 1 && (cells.length <= 13 || i < 2),
          alignment: num[j] || (i === 0 && j > 0 && num[j]) ? D.AlignmentType.CENTER : D.AlignmentType.LEFT,
          children: runs(c, { size: 22, mono: 19, bold: i === 0 || undefined }) })],
      })),
    })),
  });
}

// ---------- mã nguồn ----------
function code(lines) {
  const b = { style: D.BorderStyle.SINGLE, size: 4, color: "A0A0A0", space: 4 };
  return lines.map((l, i) => new D.Paragraph({
    style: "CodeBlock", keepNext: i < lines.length - 1, keepLines: true,
    spacing: { before: 0, after: i === lines.length - 1 ? 200 : 0, line: 240 },
    shading: { type: D.ShadingType.CLEAR, fill: "F5F5F5", color: "auto" }, border: { top: b, bottom: b, left: b, right: b },
    children: [new D.TextRun({ text: l || " ", font: MONO, size: 18, noProof: true })],
  }));
}

// ---------- hình: PNG vẽ ở 300 dpi đúng cỡ in; hai ảnh ví dụ JPG đặt bề rộng riêng ----------
function image(path, alt) {
  const buf = fs.readFileSync("docs/" + path), s = imageSize(buf), jpg = path.endsWith(".jpg");
  let w = /example_crop/.test(path) ? 13 : jpg ? 12 : (s.width / 300) * 2.54;
  w = Math.min(w, 16);
  let h = (w * s.height) / s.width;
  if (h > 17) { w *= 17 / h; h = 17; }
  const px = (c) => Math.round((c / 2.54) * 96);
  return new D.Paragraph({ style: "Figure", keepNext: true, children: [new D.ImageRun({
    type: jpg ? "jpg" : "png", data: buf, transformation: { width: px(w), height: px(h) },
    altText: { title: alt, description: alt, name: alt } })] });
}

// ---------- đọc Markdown ----------
// Nháy cong trong lời văn (không đụng mã); tài liệu arXiv: mã số thành liên kết, bỏ URL lặp lại.
const curly = (l) => l.split(/(`[^`]*`)/).map((x, k) => k % 2 ? x : x.replace(/(^|[\s(\[>*])"(?=\S)/g, "$1\u201C").replace(/"/g, "\u201D").replace(/'/g, "\u2019")).join("");
const arxiv = (l) => l.replace(/arXiv:(\d{4}\.\d{5}), (\d{4})\. https:\/\/arxiv\.org\/abs\/\1\.?/, "@@$1, $2.");
function parse(md) {
  let inCode = false;
  const L = md.split("\n").map((l) => { if (l.startsWith("```")) inCode = !inCode; return inCode ? l : arxiv(curly(l)); }), out = {}; let sec = null, i = 0, list = 0;
  const add = (...x) => out[sec].push(...x);
  while (i < L.length) {
    const l = L[i];
    if (!l.trim()) { i++; continue; }
    let m;
    if (i === 0 && l.startsWith("# ")) { i++; continue; } // tên báo cáo nằm ở bìa
    if ((m = l.match(/^(#{1,2}) (.*)$/))) {
      const t = m[2], top = m[1] === "#" || t === "Abstract" || t === "Naming Conventions";
      if (t === "Abstract") sec = "abstract"; else if (t === "Naming Conventions") sec = "naming"; else if (/^Chapter 1\./.test(t)) sec = "body";
      out[sec] ??= [];
      const same = /^Appendix [ABC]/.test(t); // phụ lục ngắn, không sang trang mới
      add(new D.Paragraph({ heading: top ? D.HeadingLevel.HEADING_1 : D.HeadingLevel.HEADING_2,
        pageBreakBefore: top ? !same : false, spacing: same ? { before: 480, after: 200 } : undefined, children: [new D.TextRun(nb(t))] }));
      i++;
    } else if (l.startsWith("```")) {
      const b = []; i++; while (!L[i].startsWith("```")) b.push(L[i++]); i++; add(...code(b));
    } else if ((m = l.match(/^!\[(.*?)\]\((.*?)\)/))) { 
      let j = i + 1; while (!L[j].trim()) j++;
      add(image(m[2], L[j].replace(/[*`]/g, ""))); i++;
    } else if ((m = l.match(/^\*(Figure|Table|Listing) /))) { add(...caption(l, m[1], m[1] !== "Figure")); i++; }
    else if (l.startsWith("|")) {
      const r = []; while (i < L.length && L[i].startsWith("|")) r.push(L[i++]);
      add(table(r.filter((_, k) => k !== 1)), new D.Paragraph({ style: "AfterTable" }));
    } else if (l.startsWith("- ")) { add(P(l.slice(2), "ListItem", { par: { numbering: { reference: "bul", level: 0 } } })); i++; }
    else if ((m = l.match(/^(\d+)\. (.*)$/))) { if (m[1] === "1") list++; add(P(m[2], "ListItem", { par: { numbering: { reference: "num", level: 0, instance: list } } })); i++; }
    else if (l.startsWith("> ")) { add(P(l.slice(2), "BlockQuote")); i++; }
    else if (/^\[\d+\] /.test(l)) { add(new D.Paragraph({ style: "Reference", children: runs(l.replace(/^(\[\d+\]) /, "$1\t"), {}) })); i++; }
    else {
      let j = i + 1; while (j < L.length && !L[j].trim()) j++;
      add(P(l, "BodyText", { par: { keepNext: /:(\*\*)?$/.test(l) || /^(- |1\. |\*(Table|Listing) )/.test(L[j] || "") } })); i++;
    }
  }
  return out;
}

// ---------- bìa theo mẫu của môn học ----------
const C = (text, size, o = {}) => new D.Paragraph({ alignment: D.AlignmentType.CENTER, spacing: { before: o.before || 0, after: o.after || 0, line: 276 }, children: [new D.TextRun({ text, size, bold: o.bold })] });
const who = (a, b, before) => new D.Paragraph({ spacing: { before, after: 0, line: 276 }, indent: { left: 1440 }, tabStops: [{ type: D.TabStopType.LEFT, position: 4320 }], children: [new D.TextRun({ text: `${a}\t${b}`, size: 28 })] });
const cover = [
  C("HANOI UNIVERSITY OF SCIENCE AND TECHNOLOGY", 24, { before: 300 }),
  C("SCHOOL OF ELECTRICAL AND ELECTRONIC ENGINEERING", 28, { bold: true, after: 160 }),
  new D.Paragraph({ alignment: D.AlignmentType.CENTER, spacing: { after: 400 }, children: [new D.ImageRun({ type: "jpg", data: fs.readFileSync("docs/img/report_en/logo_hust.jpeg"), transformation: { width: 133, height: 195 }, altText: { title: "HUST logo", description: "Logo of Hanoi University of Science and Technology", name: "logo" } })] }),
  C("PROJECT REPORT", 44, { bold: true, after: 200 }),
  C("Attention-Based Interventions in", 44, { bold: true }),
  C("Vision-Language Models for", 44, { bold: true }),
  C("Vietnamese Documents", 44, { bold: true, after: 200 }),
  C("Project 2", 36),
  who("Name of student:", "Dương Văn Kiên – 20233857", 800),
  who("Name of instructor:", "Dr. Đỗ Thị Ngọc Diệp", 300),
  C("Hanoi, 30/12/2026", 28, { before: 3600 }),
];

const s = parse(fs.readFileSync(SRC, "utf8").replace(/\r\n/g, "\n"));
const front = (t, brk = true) => new D.Paragraph({ style: "FrontTitle", pageBreakBefore: brk, children: [new D.TextRun(t)] });
const toc = (style) => new D.TableOfContents("list", style ? { hyperlink: true, stylesWithLevels: [new D.StyleLevel(style, 3)] } : { hyperlink: true, headingStyleRange: "1-2" });
const footer = new D.Footer({ children: [new D.Paragraph({ alignment: D.AlignmentType.CENTER, children: [new D.TextRun({ children: [D.PageNumber.CURRENT], size: 24 })] })] });
const size = { width: 11906, height: 16838 };
const margin = { left: 3 * CM, right: 2 * CM, top: 2 * CM, bottom: 2 * CM, header: 709, footer: 600 };
const bd = (style, space) => ({ style, size: 24, space, color: "auto" });
const sp = (before, after, line = 276) => ({ before, after, line });
const cap = (id, name, before, after) => [
  { id, name, basedOn: "Normal", next: "BodyText", run: { size: 22, italics: true }, paragraph: { alignment: D.AlignmentType.CENTER, spacing: sp(before, after, 252), keepLines: true } },
  { id: id.replace("Caption", "Note"), name: name.replace("Caption", "Note"), basedOn: "Normal", next: "BodyText", run: { size: 22, italics: true }, paragraph: { alignment: D.AlignmentType.CENTER, spacing: sp(before, after, 252), keepLines: true } }];
const doc = new D.Document({
  creator: "Dương Văn Kiên", title: "Attention-Based Interventions in Vision-Language Models for Vietnamese Documents", description: "Project 2 report",
  styles: {
    default: {
      document: { run: { font: FONT, size: 26, language: { value: "en-US" } }, paragraph: { spacing: { line: 276 } } },
      heading1: { run: { font: FONT, size: 32, bold: true, color: "000000" }, paragraph: { spacing: sp(0, 240), keepNext: true } },
      heading2: { run: { font: FONT, size: 26, bold: true, color: "000000" }, paragraph: { spacing: sp(280, 120), keepNext: true } },
    },
    paragraphStyles: [
      { id: "BodyText", name: "Body Text", basedOn: "Normal", quickFormat: true, paragraph: { alignment: D.AlignmentType.JUSTIFIED, spacing: sp(0, 140), widowControl: true } },
      { id: "ListItem", name: "List Item", basedOn: "BodyText", paragraph: { spacing: sp(0, 80) } },
      { id: "BlockQuote", name: "Block Quote", basedOn: "BodyText", run: { size: 24 }, paragraph: { indent: { left: 567, right: 567 }, keepLines: true } },
      { id: "Reference", name: "Reference", basedOn: "Normal", run: { size: 24 }, paragraph: { indent: { left: 640, hanging: 640 }, tabStops: [{ type: D.TabStopType.LEFT, position: 640 }], spacing: sp(0, 50, 250), keepLines: true } },
      { id: "Figure", name: "Figure", basedOn: "Normal", paragraph: { alignment: D.AlignmentType.CENTER, spacing: sp(160, 60, 240), keepNext: true } },
      { id: "TableText", name: "Table Text", basedOn: "Normal", run: { size: 22 }, paragraph: { spacing: sp(0, 0, 250) } },
      { id: "AfterTable", name: "After Table", basedOn: "Normal", run: { size: 12 }, paragraph: { spacing: sp(0, 100, 240) } },
      { id: "CodeBlock", name: "Code Block", basedOn: "Normal", run: { font: MONO, size: 18 }, paragraph: { indent: { left: 100, right: 60 } } },
      { id: "FrontTitle", name: "Front Title", basedOn: "Normal", run: { size: 32, bold: true }, paragraph: { spacing: sp(0, 200), keepNext: true } },
      ...cap("FigureCaption", "Figure Caption", 0, 240), ...cap("TableCaption", "Table Caption", 160, 90), ...cap("ListingCaption", "Listing Caption", 160, 90),
      { id: "TOC1", name: "toc 1", basedOn: "Normal", run: { bold: true, size: 24 }, paragraph: { spacing: sp(90, 30, 250), tabStops: [{ type: D.TabStopType.RIGHT, position: W, leader: D.LeaderType.DOT }] } },
      { id: "TOC2", name: "toc 2", basedOn: "Normal", run: { size: 24 }, paragraph: { indent: { left: 300 }, spacing: sp(0, 10, 250), tabStops: [{ type: D.TabStopType.RIGHT, position: W, leader: D.LeaderType.DOT }] } },
      { id: "TOC3", name: "toc 3", basedOn: "Normal", run: { size: 24 }, paragraph: { indent: { left: 0, right: 500 }, spacing: sp(0, 40, 250), tabStops: [{ type: D.TabStopType.RIGHT, position: W, leader: D.LeaderType.DOT }] } },
    ],
  },
  numbering: { config: [
    { reference: "bul", levels: [{ level: 0, format: D.LevelFormat.BULLET, text: "•", alignment: D.AlignmentType.LEFT, style: { paragraph: { indent: { left: 567, hanging: 283 } } } }] },
    { reference: "num", levels: [{ level: 0, format: D.LevelFormat.DECIMAL, text: "%1.", alignment: D.AlignmentType.LEFT, style: { paragraph: { indent: { left: 567, hanging: 340 } } } }] } ] },
  sections: [
    { properties: { page: { size, margin: { left: 1440, right: 1440, top: 1440, bottom: 1440, header: 709, footer: 709 }, borders: {
        pageBorders: { display: D.PageBorderDisplay.FIRST_PAGE },
        pageBorderTop: bd(D.BorderStyle.THIN_THICK_SMALL_GAP, 1), pageBorderLeft: bd(D.BorderStyle.THIN_THICK_SMALL_GAP, 4),
        pageBorderBottom: bd(D.BorderStyle.THICK_THIN_SMALL_GAP, 1), pageBorderRight: bd(D.BorderStyle.THICK_THIN_SMALL_GAP, 4) } } }, children: cover },
    { properties: { type: D.SectionType.NEXT_PAGE, page: { size, margin, pageNumbers: { start: 1, formatType: D.NumberFormat.LOWER_ROMAN } } }, footers: { default: footer },
      children: [...s.abstract, front("Table of Contents"), toc(), front("List of Figures"), toc("Figure Caption"), front("List of Tables"), toc("Table Caption"), front("List of Listings", false), toc("Listing Caption"), ...s.naming] },
    { properties: { type: D.SectionType.NEXT_PAGE, page: { size, margin, pageNumbers: { start: 1, formatType: D.NumberFormat.DECIMAL } } }, footers: { default: footer }, children: s.body },
  ],
});
D.Packer.toBuffer(doc).then((b) => { fs.writeFileSync(OUT, b); console.log("wrote", OUT, (b.length / 1e6).toFixed(1), "MB"); });
