---
name: Octagon IQ
description: A UFC fight-prediction dashboard drawn like a fight broadcast's tale of the tape.
colors:
  graphite: "#121419"
  rail: "#0c0e12"
  slab: "#1b1e25"
  slab-raised: "#252932"
  well: "#16191f"
  hairline: "#2a2f38"
  hairline-strong: "#3b414c"
  ink: "#f1efe9"
  ink-mute: "#a9aeb8"
  ink-faint: "#878d98"
  red-corner: "#d7262e"
  red-corner-text: "#ff6a6e"
  blue-corner: "#3a74ec"
  blue-corner-text: "#93b5ff"
  state-gold: "#e0a526"
typography:
  display:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "clamp(40px, 4.6vw, 62px)"
    fontWeight: 800
    lineHeight: 0.92
    letterSpacing: "-0.005em"
    fontVariation: "'wdth' 66"
  figure:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "66px"
    fontWeight: 850
    lineHeight: 0.9
    fontFeature: "'tnum'"
    fontVariation: "'wdth' 64"
  fighter-name:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "60px"
    fontWeight: 850
    lineHeight: 0.88
    fontVariation: "'wdth' 62"
  headline:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "21px"
    fontWeight: 750
    lineHeight: 1.1
    fontVariation: "'wdth' 75"
  title:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "19px"
    fontWeight: 750
    lineHeight: 1.02
    fontVariation: "'wdth' 70"
  body:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "14px"
    fontWeight: 400
    lineHeight: 1.5
    fontVariation: "'wdth' 100"
  label:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "12.5px"
    fontWeight: 500
    lineHeight: 1.4
    letterSpacing: "0em"
    fontVariation: "'wdth' 100"
rounded:
  none: "0px"
  hairline: "2px"
  panel: "3px"
spacing:
  seam: "2px"
  xs: "4px"
  sm: "8px"
  md: "12px"
  lg: "16px"
  xl: "22px"
  section: "26px"
  gutter: "36px"
components:
  button-bone:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.graphite}"
    rounded: "{rounded.hairline}"
    padding: "9px 16px"
    height: "40px"
  button-red:
    backgroundColor: "{colors.red-corner}"
    textColor: "{colors.ink}"
    rounded: "{rounded.hairline}"
    padding: "9px 16px"
    height: "40px"
  button-ghost:
    backgroundColor: "transparent"
    textColor: "{colors.ink}"
    rounded: "{rounded.hairline}"
    padding: "9px 16px"
    height: "40px"
  button-ghost-hover:
    backgroundColor: "{colors.slab-raised}"
  seg-control:
    backgroundColor: "transparent"
    textColor: "{colors.ink-mute}"
    rounded: "{rounded.hairline}"
    padding: "6px 12px"
  seg-control-on:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.graphite}"
  slab:
    backgroundColor: "{colors.slab}"
    textColor: "{colors.ink}"
    rounded: "{rounded.none}"
    padding: "20px 22px"
  tape-spine:
    backgroundColor: "{colors.well}"
    textColor: "{colors.ink}"
    padding: "22px 20px 18px"
    width: "300px"
  bout-tile:
    backgroundColor: "{colors.slab}"
    textColor: "{colors.ink}"
    padding: "12px 14px"
  bout-tile-on:
    backgroundColor: "{colors.slab-raised}"
  lean-tag:
    backgroundColor: "transparent"
    textColor: "{colors.state-gold}"
    rounded: "{rounded.hairline}"
    padding: "3px 8px"
  belt:
    backgroundColor: "{colors.state-gold}"
    textColor: "#17130a"
    rounded: "{rounded.hairline}"
    padding: "2px 7px"
  nav-item:
    backgroundColor: "transparent"
    textColor: "{colors.ink-mute}"
    padding: "9px 20px"
  nav-item-on:
    backgroundColor: "{colors.slab-raised}"
    textColor: "{colors.ink}"
  search-field:
    backgroundColor: "{colors.slab}"
    textColor: "{colors.ink}"
    rounded: "{rounded.hairline}"
    padding: "11px 14px"
---

# Design System: Octagon IQ

## Overview

**Creative North Star: "The Fight-Night Broadcast"**

Octagon IQ looks like the graphics a fight broadcast puts on screen before a main event. Every comparison is drawn as a tale of the tape: the red corner always on the left, the blue corner always on the right, and a darker centre spine between them that holds the number that matters (the model's win chance). The same mirror shows up everywhere: on the main event tape, on each betting row, and on the head-to-head page.

The ground is dark graphite. Content sits on flat, square slabs separated by thin hairlines or a 2px seam of background showing through. There is one typeface, Archivo, used at several widths: squeezed narrow and heavy for fighter names and big figures, normal width for everything you read or click. Colour is rationed. Red and blue only mean "this corner". Gold only means a state: the model's lean, a champion, something live, or something selected.

Two things were kept from the earlier version on purpose: the soft cursor blob that drifts behind the page, and the character-select layout of the Fighters page (slanted champion panels, then an A to Z grid). They are the only places that allow tilt, shadow and blur.

**Key Characteristics:**
- Red left, blue right, mirrored across a centre spine. Never swapped.
- One family (Archivo), several widths. Condensed heavy for names and figures.
- Square corners, flat slabs, hairline rules. No glass, no glow.
- Gold marks a state, never decoration.
- Numbers use tabular figures so columns line up.
- Odds never appear without "Analysis only, not betting advice" beside them.

## Colors

A dark graphite broadcast palette with two corner colours and one state colour.

### Primary
- **Red Corner** (red-corner): the left fighter. Top rule of the red half of the tape and betting rows, red half of split bars, the "IQ" in the wordmark, the next-event date block, the LIVE badge, the primary red button, the "on" toggle.
- **Red Corner Text** (red-corner-text): the lighter red used when red is text on the dark ground (red win chance on the spine, red fighter names, the active nav icon). The deep red is too dark to read as text.

### Secondary
- **Blue Corner** (blue-corner): the right fighter. Top rule of the blue half, blue half of split bars, a blue pick button when chosen.
- **Blue Corner Text** (blue-corner-text): the lighter blue for blue text on the dark ground.

### Tertiary
- **State Gold** (state-gold): only for a state. The model's lean tag on Betting, the champion belt and champion card border, a positive "pts vs market" pill, the keyboard focus ring, the hover border on a champion panel, and the border of the "choose an opponent" bar.

### Neutral
- **Graphite** (graphite): the page ground. Also the inner cells of countdowns and stat grids.
- **Rail** (rail): the darker left sidebar.
- **Slab** (slab): every card, tape, bout tile and table panel.
- **Slab Raised** (slab-raised): hover and selected rows, the active nav item, the selected bout tile.
- **Well** (well): the recessed centre spine of the tape and the betting rows.
- **Hairline** (hairline): the default 1px divider between rows and around the sidebar.
- **Hairline Strong** (hairline-strong): borders on buttons, seg controls, inputs, and the top rule of the spine.
- **Ink** (ink): warm white text, and the fill of the "bone" button and the active seg button.
- **Ink Mute** (ink-mute): secondary text, losing stat values, nav items at rest.
- **Ink Faint** (ink-faint): table headers, footnotes, data dates.

### Named Rules
**The Corner Rule.** Red is the left fighter and blue is the right fighter, every time. Blue means only the blue corner. Red has one more job, as the broadcast's "on air" colour: the wordmark, the next event, LIVE, a switched-on toggle and the first pipeline step. Never use either as a generic warning, error or link colour.

**The Gold Means State Rule.** Gold appears only when something is the lean, the champion, live, focused or selected. If nothing has changed state, there is no gold on screen.

**The Text Tint Rule.** When a corner colour is text, use its lighter text version (red-corner-text, blue-corner-text). The full-strength corner colours are for fills and rules only.

## Typography

**Display Font:** Archivo (variable width 62% to 125%), falling back to system-ui
**Body Font:** Archivo at normal width
**Label Font:** Archivo at normal width

**Character:** One family doing every job by changing width. Squeezed and heavy, it reads like the name graphics on a fight broadcast. At normal width it is a calm, clear interface face.

### Hierarchy
- **Display** (800, 66% width, 40px to 62px, line-height 0.92): the page title, such as the event name. One per page.
- **Figure** (850, 64% width, 66px, line-height 0.9, tabular): the win chance on the tape spine. Other big figures use the same style smaller: KPI numbers (44px), betting odds (36px), countdown (28px).
- **Fighter Name** (850, 62% width, 26px to 60px depending on name length, line-height 0.88, uppercase): fighter names on the tape. The same uppercase condensed style is used for names on betting rows (27px), the fighter sheet (46px) and the head-to-head (30px).
- **Headline** (750, 75% width, 21px, line-height 1.1): card headings such as "Model picks".
- **Title** (750, 70% width, 19px): bout names in the bout strip and fighter cards.
- **Body** (400, normal width, 14px, line-height 1.5): all reading text. Explanatory lines stop at about 72 characters wide.
- **Label** (500, normal width, 12.5px to 13.5px, sentence case, no extra spacing): table headers, stat names, tags, footnotes.

### Named Rules
**The One Family Rule.** Archivo is the only typeface. Change the width and weight, not the font.

**The Upright Rule.** Display type is never italic. Emphasis tags are reset to upright.

**The Sentence-Case Label Rule.** Small labels are sentence case with normal letter spacing. Uppercase is kept for big condensed fighter names, where it reads like a broadcast name bar.

## Layout

The app is a two-column grid: a fixed 240px sidebar (the rail) on the left and the content area on the right. The rail holds the wordmark, fighter search, page links, upcoming events and the next-event slab with a countdown. The content area has a top strip (page name left, event facts right, hairline underneath), then the page title, then stacked panels 26px apart.

The content area has 36px side padding on desktop and 16px on phones. Panels sit edge to edge with only a 2px gap between them, so the graphite shows through as a seam instead of a gutter. Inside panels, padding is usually 20px to 22px.

The tape is a three-column grid: red half, centre spine (250px to 300px), blue half. Stat rows beneath it use the same three columns, so the stat name sits on the spine and each fighter's value sits on their own side. The better value is set bright and bold; the other stays muted.

**Responsive:** below 900px wide the rail becomes a top bar of page links (events, search and the countdown slab are hidden). Inside the content area, components respond to their own width (container queries): below 980px the tape puts the spine on top and the two halves side by side underneath; below 700px betting rows do the same. KPI rows go from four columns to two at 900px. The bout strip fills as many 176px tiles as fit.

**The Fixed Columns Rule.** Columns never move between states. Red stays in the left column and blue in the right column at every size.

## Elevation & Depth

The app is flat. Depth comes from tone, not shadow: the darker rail, the graphite ground, the slab, the raised slab for hover and selection, and the recessed well for the spine. Hairlines and 2px seams separate things.

Shadows exist in only three places: the Fighters page champion panels and fighter cards when hovered (they lift toward you), and the floating "choose an opponent" bar. These belong to the kept character-select world and to one floating control.

### Shadow Vocabulary
- **Panel lift** (`box-shadow: 0 22px 50px rgba(0,0,0,.5)`): champion panel on hover or focus.
- **Card lift** (`box-shadow: 0 16px 36px rgba(0,0,0,.45)`): fighter card on hover or focus, with a 7px rise.
- **Floating bar** (`box-shadow: 0 16px 40px rgba(0,0,0,.5)`): the "choose an opponent" bar fixed at the bottom of the screen.

### Named Rules
**The Flat Slab Rule.** Dashboard panels have no shadow, no blur and no gradient. Use a tone step (slab to slab-raised) or a hairline instead.

**The Photo Scrim Exception.** Fighter photos may carry a dark fade at the bottom (from clear at 62% to 72% graphite) so the text on top stays readable. That is the only gradient besides the cursor blob.

## Shapes

Corners are square or almost square. Panels, tapes, bout tiles and tables have no rounding. Buttons, inputs, seg controls, tags, badges and toggles have a 2px corner, just enough to stop them looking sharp. Photo panels on the Fighters page have a 3px corner.

The only slanted shapes are on the Fighters page: champion panels lean 7 degrees and fighter card photos lean 5 degrees, with the photo inside counter-slanted so faces stay upright.

Colour bars are thick flat rules: a 4px top rule in the corner colour on each half of the tape, 3px on betting rows, and a 10px split bar on the spine.

## Components

### Buttons
- **Shape:** 2px corners, at least 40px tall, 9px by 16px padding, 13.5px weight 600 text.
- **Bone (main action):** warm white fill with graphite text. Goes pure white on hover.
- **Red:** red corner fill with white text, for red-corner actions.
- **Ghost:** transparent with a strong hairline border. Hover fills with the raised slab.
- **Focus:** a 2px gold outline, 2px away from the edge.

### Seg Controls (toggles between views)
- **Style:** a row of small bordered buttons, 4px apart, 6px by 12px padding, 13px muted text.
- **State:** the selected one fills warm white with graphite text. Hover raises the background.
- **Pick buttons** on the fight card work the same way, but the chosen button fills with that fighter's corner colour.

### Slabs (cards)
- **Corner Style:** square.
- **Background:** slab, on the graphite ground.
- **Shadow Strategy:** none (see Flat Slab Rule).
- **Internal Padding:** 20px by 22px. Heading row on top with the title left and a control or link right.

### The Tape (signature)
The main event tale of the tape. Red half left (photo then name), centre spine, blue half right (mirrored: name then photo, right-aligned). Each half has a 4px corner-coloured top rule. The spine is the recessed well with a strong hairline on top. It shows the win chance for each side in large condensed figures (red number left, blue number right), a 10px split bar, the model's pick, and a small method line. Mirrored stat rows run underneath across all three columns. The odds row in the tape always carries "Analysis only, not betting advice" under its label.

### Bout Strip
A grid of small slab tiles (at least 176px), 2px apart. Each tile: slot and weight class in small faint text, the two names in condensed type, a thin 4px red/blue bar, and the two percentages. Hover raises the tile. The selected bout gets a warm white 1px border.

### Bet Rows
One row per bout, built like a mini tape: red side left, spine, blue side right. Each side shows the name, the price in big condensed figures, and what chance that price needs. The model's lean side gets a faint warm background and a gold outlined tag ("Model's lean · +x pts"). The page opens with a call-out that starts with "Analysis only, not betting advice."

### Split Bars
Two flat bars meeting at a 2px gap: red grows leftward from the middle, blue grows rightward from the middle. Used on the spine (10px tall), in bout tiles (4px) and in stat comparison bars in tables (6px).

### Call-outs
A slab with a strong hairline border, 12px by 14px padding, 13.5px text. Used for data-freshness notices and the betting disclaimer. No icon, no colour fill.

### Tables
Full width, no outer border. Headers are 12.5px faint text, sentence case, with a strong hairline beneath. Rows are separated by hairlines. Numbers are right-aligned with tabular figures. Clickable rows raise on hover. Pills (2px corners, 12.5px weight 600) mark picks: a faint red or blue tint for a corner, a gold outline for a positive edge.

### Navigation
- **Rail:** links are 14.5px muted text with an 18px line icon. Hover lightens the text on a slightly lighter strip. The current page gets the raised slab, bold text and a red icon.
- **Mobile:** the rail becomes a wrapping row of text-only links under the wordmark.

### Champion Panels (Fighters page, kept)
Tall slanted photo panels in a row, one per division champion, with the division and name above. Hovering or focusing a panel widens it, shows more detail, turns its border gold and lifts it with a shadow. The panel also tilts slightly toward the pointer.

### Fighter Cards (Fighters page, kept)
An A to Z grid of slanted 3:4 photo cards with the name below in condensed type. A sticky letter bar sits on top, with guide words showing the first and last fighter in view. Champions have a gold border and a gold belt badge. Former fighters are shown in greyscale with muted names.

### Fighter Sheet (modal)
A dark overlay with a centred slab (up to 720px wide, strong hairline border, 26px padding). It shows the slanted photo with its credit, an optional gold belt, the name in big uppercase condensed type, action buttons, and a grid of stats in small graphite cells 2px apart. A square close button sits top right.

### Inputs
Graphite or slab background, strong hairline border, 2px corners, 16px text where people type on phones. Focus lightens the border to the muted ink colour.

## Motion

Motion is short and comes from the middle.
- **Grow from the spine:** split bars grow outward from the centre (0.45s, cubic-bezier(.16,1,.3,1)).
- **The sideways wipe:** one reveal, a left-to-right clip wipe, used for champion panels and fighter cards as they appear, slightly staggered.
- **State changes:** background and colour fades of 0.15s on hover.
- **Reduced motion:** when the visitor asks for reduced motion, every animation and transition is switched off, the pointer tilt stops and the cursor blob is not shown. The blob is also hidden on touch screens.

## Do's and Don'ts

### Do:
- **Do** put the red corner on the left and the blue corner on the right, every time, mirrored across a centre spine.
- **Do** use Archivo for everything, changing width: condensed and heavy (62% to 75% width, 750 to 900 weight) for names and figures, normal width for interface text.
- **Do** use tabular figures for every number that sits in a column.
- **Do** keep corners square on panels and 2px on controls.
- **Do** separate panels with hairlines or a 2px seam, and show hover and selection with a tone step.
- **Do** save gold for a state: lean, champion, live, focus or selected.
- **Do** place "Analysis only, not betting advice" beside every odds figure.
- **Do** keep the cursor blob and the character-select Fighters page as they are.

### Don't:
- **Don't** use italic display type.
- **Don't** put small eyebrow labels above headings.
- **Don't** use tracked, all-caps micro-labels. Small labels are sentence case with normal spacing.
- **Don't** use glass, frosted blur or translucent cards.
- **Don't** add decorative gradients or glows. The cursor blob is the one kept exception, and the photo scrim is only there for legibility.
- **Don't** use blue for anything but the blue corner, or red as a generic error, warning or link colour.
- **Don't** round panels into soft stat cards.
- **Don't** show odds anywhere without the "Analysis only, not betting advice" line next to them.
