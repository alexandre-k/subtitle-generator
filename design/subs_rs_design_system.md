---
name: "subs-rs Studio"
description: "Dark studio editing design system for subs-rs, a local GPU-accelerated video subtitle generator and LLM translator."
---

## Overview

**subs-rs Studio** is a precision, dark-mode desktop workstation aesthetic inspired by modern non-linear video editors and developer utilities (Linear, DaVinci Resolve, Raycast). It pairs a deep charcoal canvas with elevated matte panels, crisp 1px structural borders, and restrained indigo and cyan accents so power users can monitor GPU/LLM pipelines and inspect bilingual SRT cues for hours without eye strain.

## Colors

The palette anchors on a deep charcoal canvas (`#0E1015`) and matte elevated panels (`#161922`) separated by crisp 1px borders (`#262B38`). Primary actions use a high-contrast indigo (`#4F46E5`) alongside the signature `#6366F1` indigo accent and `#22D3EE` cyan telemetry accent. Semantic status colors (emerald, amber, crimson) are reserved strictly for pipeline states, GPU/LLM health, and reading-speed thresholds.

```yaml
colors:
  canvas: "#0E1015"
  on-canvas: "#F1F5F9"
  surface: "#161922"
  on-surface: "#E2E8F0"
  surface-elevated: "#1D212D"
  on-surface-elevated: "#F8FAFC"
  surface-muted: "#12151C"
  on-surface-muted: "#94A3B8"
  border: "#262B38"
  border-strong: "#363D4F"
  primary: "#4F46E5"
  on-primary: "#FFFFFF"
  indigo-accent: "#6366F1"
  cyan-accent: "#22D3EE"
  on-cyan-accent: "#08121A"
  success: "#10B981"
  on-success: "#041B11"
  success-surface: "#0D2B22"
  on-success-surface: "#34D399"
  warning: "#F59E0B"
  on-warning: "#1F1300"
  warning-surface: "#2D210A"
  on-warning-surface: "#FBBF24"
  error: "#DC2626"
  on-error: "#FFFFFF"
  error-surface: "#2D1215"
  on-error-surface: "#F87171"
  outline: "#64748B"
  outline-variant: "#262B38"
```

## Typography

**Inter** handles all UI chrome, configuration labels, and dialogue text with clean geometric legibility at compact sizes. **JetBrains Mono** with tabular numerals (`tabular-nums`) is used exclusively for SRT timestamps, cue indices, reading-speed telemetry (`cps`), model IDs, and hardware counters so columns align vertically.

```yaml
typography:
  headline-lg:
    fontFamily: "Inter"
    fontSize: 20px
    fontWeight: 600
    lineHeight: 28px
    letterSpacing: -0.02em
  headline-md:
    fontFamily: "Inter"
    fontSize: 15px
    fontWeight: 600
    lineHeight: 22px
    letterSpacing: -0.01em
  title-sm:
    fontFamily: "Inter"
    fontSize: 13px
    fontWeight: 600
    lineHeight: 18px
    letterSpacing: 0em
  body-md:
    fontFamily: "Inter"
    fontSize: 13px
    fontWeight: 400
    lineHeight: 20px
    letterSpacing: 0em
  body-sm:
    fontFamily: "Inter"
    fontSize: 12px
    fontWeight: 400
    lineHeight: 18px
    letterSpacing: 0em
  label-lg:
    fontFamily: "Inter"
    fontSize: 13px
    fontWeight: 500
    lineHeight: 18px
    letterSpacing: 0em
  label-md:
    fontFamily: "Inter"
    fontSize: 12px
    fontWeight: 500
    lineHeight: 16px
    letterSpacing: 0.01em
  label-sm:
    fontFamily: "Inter"
    fontSize: 12px
    fontWeight: 500
    lineHeight: 14px
    letterSpacing: 0.02em
  mono-md:
    fontFamily: "JetBrains Mono"
    fontSize: 12px
    fontWeight: 500
    lineHeight: 18px
    letterSpacing: -0.01em
  mono-sm:
    fontFamily: "JetBrains Mono"
    fontSize: 12px
    fontWeight: 400
    lineHeight: 16px
    letterSpacing: 0em
```

## Layout & Spacing

The desktop workstation uses a 3-zone CSS Grid shell: a fixed-height top utility header, a scrollable left configuration sidebar (`360px`–`380px` on desktop), and a flexible right workspace split vertically into the Pipeline Progress & Timing Bar above the Side-by-Side Subtitle Preview & Inspector. Spacing follows a strict `4px` base step so dense controls remain airy and scannable.

```yaml
spacing:
  gutter-xs: 4px
  gutter-sm: 8px
  gutter-md: 12px
  gutter-lg: 16px
  gutter-xl: 24px
  section: 32px
  page-margin: 16px
```

## Elevation & Depth

Hierarchy relies on **tonal matte layers paired with 1px structural borders** (`#262B38`) rather than heavy drop shadows. The base canvas (`#0E1015`) recedes behind matte panel cards (`#161922`), while interactive inputs, active tabs, and hovered rows step up to `#1D212D`. No glassmorphism or neon glow blobs are used.

## Shapes

Corners are crisp and technical: `6px` (`sm`) for inputs, pills, and compact controls; `8px` (`DEFAULT`) for buttons and chips; `10px` (`md`) for collapsible configuration cards and workspace panels; and `9999px` (`full`) for status dots, toggles, and telemetry badges.

```yaml
rounded:
  xs: 4px
  sm: 6px
  DEFAULT: 8px
  md: 10px
  lg: 12px
  full: 9999px
```

## Motion & Micro-interaction

Interactions are immediate and mechanical. Button presses, toggle switches, and row hover highlights resolve in `100ms`, while collapsible drawers and tab transitions settle in `180ms` with a crisp ease-out curve. No decorative looping animations are used.

```yaml
motion:
  state-change:
    duration: 100ms
    delay: 0ms
    timingFunction: ease-out
  surface-enter:
    duration: 180ms
    delay: 0ms
    timingFunction: cubic-bezier(0.2, 0, 0, 1)
  surface-exit:
    duration: 120ms
    delay: 0ms
    timingFunction: cubic-bezier(0.3, 0, 1, 1)
```

## Voice & Content Strategy

Copy is technical, concise, and direct. Labels use sentence case or clean title case for section headers, with verb-led primary actions ("Generate Subtitles", "Export .srt"). Hardware telemetry, model identifiers, and timestamps are always rendered in `JetBrains Mono` with `tabular-nums` and exact units (`0.8s`, `42x RT`, `5.4 cps`, `18 chars/line`).

## Components

Component implementations live as individual HTML sticker sheet files in
`components/`. Each file contains the canonical, styled HTML components with
`<!-- COMPONENT: name -->` comment markers. Read each file before use.

- **Button** → `@components/button.html` — `button-primary`, `button-icon`, `button-with-icon`
- **Card** → `@components/card.html` — `card-elevated`, `card-action`, `card-interactive`, `card-interactive-2`
- **Table** → `@components/table.html` — `table-standard`, `table-interactive`, `table-selectable`
- **Toggle** → `@components/toggle.html` — `toggle-standard`, `toggle-label`, `toggle-description`
