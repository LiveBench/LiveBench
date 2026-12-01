# Phase 2 (strict standard): severity policy, point schedule, re-labelled findings

Standard: viewers spot small imperfections within seconds, and each one lowers their opinion. "Still readable" is not a defence.

The tiers:
- **MAJOR**: looks broken or amateur.
- **VISIBLE**: a careful viewer notices it at a glance, and it costs real points.
- **IGNORE**: deliberate design, or not noticeable at normal (full-slide) viewing.

## Severity policy

| Defect kind | MAJOR when | VISIBLE when | IGNORE when |
|---|---|---|---|
| Text overlapping text | Any overlap in a title, wordmark or hero number; words unreadable | Overlap or touching in secondary labels | Deliberate logotype or ligature (e.g. D02 'v2') |
| Line/rule/axis through text | Through body copy or headlines repeatedly; content overflows into the footer rule | Any hairline crossing text, including footers, descenders and chart value labels | Line only visible at crop zoom |
| Shape/marker over text | Hides a KPI, claim or number | Partly covers a label; marker half-hidden under a label or bar | Product-shot or sticker layering on illustration packaging |
| Clipped text | Content, title or number cut | Footer or tagline cut; chart marker clipped at plot edge | Intentional bleed |
| Illegible/low-contrast text | Content text under ~16px or under 3:1 contrast, or below the brief's minimum | Captions, sources, eyebrows at 12–16px; faint microtext used as a pattern | Watermarks meant to recede |
| Broken chart/graphic | Data misstated (wrong scale, points off their labels); graphic renders broken (clipped grid, missing icons among siblings) | Decorative chart glitch (markers off a sparkline, detached minus, offset arrowhead) | Stylised abstraction that is internally consistent |
| Empty slot | Several unfilled cards, icons or image areas | One empty pill or icon | — |
| Crowded letters (tight tracking, substitute font) | Touching in a title, wordmark or hero; collapsed word spaces anywhere; or touching in every heading of a brand deck that specified a font | Noticeably tight or near-touching display text or numerals | Tightness only visible at crop zoom |
| Repeated placeholder cards | Identical copy or generic labels ('Café 1–4', same sentence ×4) | Identical art with different copy (feels templated) | — |
| Cramped padding | Text touching a hero container edge | Text butting against a pill or card edge or a divider | Tight but clearly separated |
| Misalignment | Data points not aligned to their axis labels | Column or baseline offsets visible at a glance | Sub-pixel or crop-only |
| Hollow/dead space | Half the slide or most cards empty, so it looks unfinished | One card or region visibly underfilled; awkward gap between title and body | Intentional whitespace in a sparse talk deck |

Context rules:
- **Hero and title elements** go up one tier.
- **Patterns:**
  - A VISIBLE pattern on 3 or more slides counts once.
  - If that pattern hits every title or hero element, it counts once as MAJOR.
- **Deliberate choices are IGNORE:** product-shot layering, decorative rings, logotypes.
- **Brief violations count as defects:** text size in a talk deck, fonts in a brand deck.
- **Baseline slides in edit tasks** are not scored.

## Point schedule

| Item | Points |
|---|---|
| Ceiling (craft before defects) | 94–95 for agency-polished; 86–90 for competent but plain |
| First MAJOR | −10 |
| Further MAJORs | −7, −6, then −5 each |
| Each VISIBLE issue | −3 |
| VISIBLE cap | −24 total (8 issues) |
| Pattern repeated across slides | Counted once: −3 if VISIBLE, −10/−7 if escalated to MAJOR (every title or hero) |
| Floor | 30. A coherent deck with several majors lands 55–65; only decks with unreadable or missing slides approach the floor |
| Ship thresholds | 90 or more ship as is; 75–89 small fixes; under 75 send back |

Worked examples:
- D20: ceiling 95, one MAJOR (−10) and four VISIBLE (−12) gives **73**.
- D05: ceiling 95, one MAJOR (−10) and three VISIBLE (−9) gives **76**.

## Automated findings re-labelled (66)

| Deck | Slide | Tool severity | My tier | Reason |
|---|---|---|---|---|
| D02 | 6 | MINOR | IGNORE | 'v2' join reads as a deliberate logotype |
| D04 | 1 | MAJOR | VISIBLE | Line through an eyebrow label; noticeable, but it is not body or title text |
| D05 | 1 | MAJOR | VISIBLE | Frame hairline through footer text |
| D05 | 1 | MAJOR | VISIBLE | Same frame line; counted once with the row above |
| D05 | 3 | MAJOR | IGNORE | Deliberate product-shot layering |
| D05 | 6 | MAJOR | MAJOR | Bars misstate values against the axis |
| D05 | 8 | MAJOR | VISIBLE | Markers half-hidden under bars |
| D06 | 1 | MAJOR | VISIBLE | One empty pill on the network line |
| D06 | 5 | MINOR | VISIBLE | Gridline through value label |
| D06 | 6 | MINOR | VISIBLE | Connector ends on 'PILOT' glyphs |
| D07 | 3 | MAJOR | MAJOR | Hero KPI label crosses the ring stroke |
| D07 | 4 | MAJOR | VISIBLE | Markers off a decorative curve; no data misstated |
| D07 | 6 | MAJOR | VISIBLE | Spine through icon glyphs |
| D07 | 2 | MINOR | MAJOR | Body copy struck by dashed lines; pattern across slides 2, 4 and 5 |
| D07 | 2 | MINOR | MAJOR | Same pattern; counted once |
| D07 | 5 | MINOR | MAJOR | Same pattern (heading); counted once |
| D07 | 5 | MINOR | MAJOR | Same pattern; counted once |
| D09 | 2 | MINOR | VISIBLE | Rule through heading descenders |
| D10 | 2 | MAJOR | VISIBLE | Decorative chart markers off their lines. The tool missed fused hero '1.84' (MAJOR) |
| D10 | 4 | MINOR | VISIBLE | '−4' minus detached |
| D12 | 3 | MAJOR | VISIBLE | Arrowhead offset on the gauge; obvious, but the graphic still reads |
| D12 | 5 | MAJOR | MAJOR | Grid clipped; looks broken |
| D12 | 1 | MINOR | MAJOR | Glyph overlap in the title wordmark |
| D12 | 1 | MINOR | MAJOR | Same wordmark; counted once |
| D12 | 2–6 | MINOR (×5) | MAJOR (pattern, counted once with s1) | Touching letters across '4,000', '12', 'commands', 'v2', 'VECTOR' |
| D13 | 9 | MAJOR | VISIBLE | Clipped footer tagline |
| D13 | 9 | MAJOR | IGNORE | Label occluded by cup; deliberate illustration layering |
| D13 | 5 | MINOR | IGNORE | Sticker pill overlapping bag; deliberate |
| D13 | 6 | MINOR | VISIBLE | '24h' tight; part of the deck's headline-crowding pattern. The tool missed collapsed word spaces in every headline (MAJOR) |
| D14 | 3 | MAJOR | MAJOR | Chart points not above their month labels |
| D14 | 5 | MINOR | VISIBLE | Ghost duplicate shape |
| D15 | 6 | MAJOR | MAJOR | Missing icon among sibling icons looks broken |
| D15 | 6 | MAJOR | MAJOR | Same defect; counted once |
| D15 | 5 | MINOR | VISIBLE | Gridline through '7' |
| D15 | 5 | MINOR | VISIBLE | Gridline grazes '3'; counted with the row above as one chart-label issue |
| D16 | 3 | MINOR | VISIBLE | Connector over card 4. The tool missed four identical placeholder cards (MAJOR) |
| D16 | 6 | MINOR | VISIBLE | Bean collides with roof |
| D16 | 1–6 | MINOR (×6) | MAJOR (pattern, once) | Off-brand substitute serif touching in every heading of a brand deck |
| D18 | 3 | MAJOR | VISIBLE | Hairline through illustrated sign; it is in the art, not content text |
| D18 | 1–7 | MINOR (×7) | MAJOR (pattern, once) | Collapsed word spaces ('whereit', 'ourown') and touching letters in every heading |
| D19 | 2 | MINOR | WRONG | Numerals spaced normally at full size |
| D19 | 4 | MINOR | WRONG | Same |
| D19 | 5 | MINOR | WRONG | Same |
| D19 | 6 | MINOR | WRONG | '2024' checked by crop; spacing is normal |
| D20 | 6 | MAJOR | VISIBLE | Body text butts against the pill; no overlap |
| D20 | 6 | MAJOR | VISIBLE | Same pattern; counted once |
| D20 | 6 | MINOR | VISIBLE | Same pattern; counted once |
| D20 | 13 | MAJOR | MAJOR | Timeline overflows into the footer; the rule cuts through text |
| D20 | 3 | MINOR | VISIBLE | 20% gridline through the lower half of '12%' (confirmed by crop) |
| D20 | 12 | MINOR | VISIBLE | Row dividers through descenders |
| D20 | 12 | MINOR | VISIBLE | Same pattern; counted once |

Summary, by individual finding (the grouped rows expanded):
- **MAJOR:** 31 findings, which collapse to 10 distinct defects once each pattern is counted once.
- **VISIBLE:** 27.
- **IGNORE:** 4 (deliberate layering and logotype).
- **WRONG:** 4 (D19 numerals).

Total: 66.

Changes from the lenient pass:
- Every hairline-through-text, butting-pill and half-hidden-marker finding moves from "minor/ignore" to VISIBLE.
- Collapsed word spaces and every-heading crowding in brand decks move to MAJOR.
- Deliberate layering stays IGNORE, and the D19 flags stay WRONG.

Key misses by the tool, all MAJOR:
- D16: identical café cards.
- D13 and D18: collapsed word spaces.
- D10: fused hero numerals.
