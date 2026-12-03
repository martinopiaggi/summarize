// Print template of Summarize. summarizer/pdf/__init__.py puts in front of it
//   #let settings = (paper: ..., margin: ..., font: ..., mono-font: ..., font-size: ..., line-spacing: ..., justify: ...)
// from the pdf: block of summarizer.yaml (see settings.py), and after it
//   #show: summary-doc.with(kind: ..., kicker: ..., title: ..., title-url: ..., meta: ...)
// and then the converted summary, whose text only arrives as string literals.
// The default fonts are embedded in Typst, so every machine prints the same;
// glyphs a font lacks (CJK, emoji...) fall back to the system fonts.

#let accent = rgb("#ff6363")
#let accent-ink = rgb("#9d332b")
#let ink = rgb("#1c1a17")
#let muted = rgb("#6a645c")
#let hairline = rgb("#e0dbd3")
#let tint = rgb("#f5f2ee")
#let mono = settings.mono-font
// Sizes are drawn for 10.5pt text and keep their proportions at any font-size.
#let scaled(size) = size * (settings.font-size / 10.5pt)

// Where a part of the video starts: the pipeline's chunk headers.
#let chunk(time, url: none) = block(sticky: true, above: 1.8em, below: 1em, {
  set text(font: mono, size: scaled(7.5pt), fill: accent-ink)
  grid(
    columns: (auto, 1fr),
    column-gutter: 0.7em,
    align: horizon,
    if url == none { time } else { link(url, time + " ↗") },
    line(length: 100%, stroke: 0.5pt + hairline),
  )
})

// A Mermaid diagram arrives as SVG drawn by Pele (see diagrams.py). Without
// one (a syntax error, or no Pele on this machine) its source is printed.
// Both link to mermaid.live, which draws the diagram from the link alone.
#let mermaid(code, url: none, svg: none) = {
  let label(body) = text(font: mono, size: scaled(6.5pt), tracking: 0.1em, fill: accent-ink, body)
  if svg != none {
    block(width: 100%, above: 1.5em, below: 1.5em, {
      // Natural size, shrunk to the text width and to a height that still fits
      // the first page under the title, since an image cannot break across pages.
      align(center, layout(size => {
        let natural = measure(image(bytes(svg), format: "svg"))
        let scale = if natural.width > 0pt and natural.height > 0pt {
          calc.min(1, size.width / natural.width, size.height * 0.68 / natural.height)
        } else { 1 }
        image(bytes(svg), format: "svg", width: natural.width * scale)
      }))
      if url != none {
        block(above: 0.6em, align(right, link(url, label[OPEN IN MERMAID.LIVE ↗])))
      }
    })
  } else {
    block(width: 100%, breakable: true, {
      block(sticky: true, below: 0.5em, {
        text(font: mono, size: scaled(6.5pt), tracking: 0.1em, fill: muted)[MERMAID DIAGRAM]
        if url != none {
          h(1fr)
          link(url, label[VIEW THE DIAGRAM ↗])
        }
      })
      raw(code, block: true, lang: "mermaid")
    })
  }
}

// The timestamp at the start of a transcript line.
#let stamp(time) = box(width: 4.4em, text(font: mono, size: 0.78em, fill: muted, time))

#let summary-doc(kind: "summary", kicker: none, title: none, title-url: none, meta: (), body) = {
  let transcript = kind == "transcript"

  set document(title: title)
  set page(
    paper: settings.paper,
    margin: settings.margin,
    footer: context {
      set text(font: mono, size: scaled(6.5pt), fill: muted, tracking: 0.04em)
      grid(columns: (1fr, auto), [SUMMARIZE], counter(page).display("1 / 1", both: true))
    },
  )
  set text(font: settings.font, size: settings.font-size, fill: ink, hyphenate: false)
  set par(
    justify: settings.justify and not transcript,
    leading: settings.line-spacing,
    spacing: if transcript { 0.55em } else { 1.05em },
    hanging-indent: if transcript { 4.4em } else { 0pt },
  )
  set block(spacing: 1.05em)
  set list(indent: 0.3em, body-indent: 0.55em, marker: ([•], [◦], [–]))
  set enum(indent: 0.3em, body-indent: 0.55em)
  set line(stroke: 0.5pt + hairline)
  set table(
    stroke: (_, y) => if y == 0 { (bottom: 0.7pt + ink) } else { (bottom: 0.4pt + hairline) },
    inset: (x: 6pt, y: 5pt),
  )

  show link: set text(fill: accent-ink)
  show heading: set block(above: 1.6em, below: 0.75em)
  show heading: set par(justify: false)
  show heading.where(level: 1): set text(size: scaled(15pt))
  show heading.where(level: 2): set text(size: scaled(12.5pt))
  show heading.where(level: 3): set text(size: scaled(11pt))
  show heading.where(level: 4): set text(size: scaled(10.5pt), style: "italic")
  show raw: set text(font: mono, size: scaled(8.4pt))
  show raw.where(block: true): it => block(width: 100%, fill: tint, inset: (x: 10pt, y: 9pt), radius: 3pt, it)
  show raw.where(block: false): it => box(fill: tint, outset: (x: 1.5pt, y: 2.5pt), radius: 2pt, it)
  // Explicit spacing: quote's own show-set rules would space this block 2.4em/1.8em.
  show quote.where(block: true): it => block(above: 1.2em, below: 1.2em, inset: (left: 12pt, y: 1pt), stroke: (left: 1.6pt + accent), {
    set text(fill: muted, style: "italic")
    it.body
  })
  show table: set text(size: scaled(9.4pt))
  show table: set par(justify: false)
  show table.cell.where(y: 0): set text(weight: "bold")

  block(width: 100%, below: 2em, {
    set par(justify: false)
    if kicker != none {
      block(below: 0.9em, text(size: scaled(7.5pt), weight: "bold", tracking: 0.16em, fill: accent-ink, upper(kicker)))
    }
    let heading = text(size: scaled(21pt), weight: "bold", title)
    block(below: 1em, if title-url == none { heading } else { link(title-url, text(fill: ink, heading)) })
    if meta.len() > 0 {
      block(below: 1.1em, grid(
        columns: (auto, 1fr),
        column-gutter: 1.1em,
        row-gutter: 0.55em,
        ..meta
          .map(item => (
            text(font: mono, size: scaled(6.5pt), tracking: 0.1em, fill: muted, baseline: -0.5pt, upper(item.label)),
            text(size: scaled(9pt), fill: muted, if item.url == none { item.value } else { link(item.url, item.value) }),
          ))
          .flatten(),
      ))
    }
    line(length: 100%, stroke: 1.4pt + accent)
  })

  body
}
