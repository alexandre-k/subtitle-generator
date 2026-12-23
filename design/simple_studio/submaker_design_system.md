---
name: "SubMaker"
description: "Friendly, Google-inspired light design system for SubMaker, an effortless video subtitle generator and translator."
---

## Overview

**SubMaker** is a warm, approachable consumer web application inspired by Google Translate and Google Drive. It pairs generous whitespace, crisp light surfaces, soft rounded cards (`16px`–`24px`), subtle elevation shadows, and a single calm Google Blue accent (`#1A73E8`) so anyone can add and translate video subtitles in under 15 seconds without encountering technical jargon.

## Colors

The palette centers on a bright, airy canvas (`#F8FAFD`), pure white elevated cards (`#FFFFFF`), and soft gray-blue pill surfaces (`#F1F3F4`) framed by light hairline borders (`#DADCE0`). Primary actions use Google Blue (`#1A73E8`) with white text, while completion states use soft Google Green (`#1E8E3E`). Gentle amber (`#B06000` on `#FEF7E0`) is reserved exclusively for the subtle "A bit fast to read" cue indicator.

```yaml
colors:
  canvas: "#F8FAFD"
  on-canvas: "#1F1F1F"
  surface: "#FFFFFF"
  on-surface: "#1F1F1F"
  surface-muted: "#F1F3F4"
  on-surface-muted: "#5F6368"
  surface-tint: "#E8F0FE"
  on-surface-tint: "#174EA6"
  border: "#DADCE0"
  border-subtle: "#E8EAED"
  primary: "#1A73E8"
  on-primary: "#FFFFFF"
  primary-hover: "#1557B0"
  success: "#1E8E3E"
  on-success: "#101010"
  success-surface: "#E6F4EA"
  on-success-surface: "#137333"
  warning-dot: "#F9AB00"
  warning-surface: "#FEF7E0"
  on-warning-surface: "#AB5E00"
  error: "#D93025"
  on-error: "#FFFFFF"
  outline: "#80868B"
```

## Typography

**Inter** provides friendly, geometric clarity across headings, dropzone prompts, and comfortable `15px`–`16px` subtitle reading rows. **JetBrains Mono** is reserved strictly for timestamps and the collapsed "Show technical details" drawer.

```yaml
typography:
  display-lg:
    fontFamily: "Inter"
    fontSize: 36px
    fontWeight: 600
    lineHeight: 44px
    letterSpacing: -0.02em
  display-lg-mobile:
    fontFamily: "Inter"
    fontSize: 28px
    fontWeight: 600
    lineHeight: 34px
    letterSpacing: -0.015em
  headline-lg:
    fontFamily: "Inter"
    fontSize: 22px
    fontWeight: 600
    lineHeight: 28px
    letterSpacing: -0.01em
  headline-md:
    fontFamily: "Inter"
    fontSize: 18px
    fontWeight: 600
    lineHeight: 24px
    letterSpacing: -0.01em
  title-sm:
    fontFamily: "Inter"
    fontSize: 14px
    fontWeight: 600
    lineHeight: 20px
    letterSpacing: 0em
  body-lg:
    fontFamily: "Inter"
    fontSize: 16px
    fontWeight: 400
    lineHeight: 24px
    letterSpacing: 0em
  body-md:
    fontFamily: "Inter"
    fontSize: 15px
    fontWeight: 400
    lineHeight: 22px
    letterSpacing: 0em
  body-sm:
    fontFamily: "Inter"
    fontSize: 13px
    fontWeight: 400
    lineHeight: 20px
    letterSpacing: 0em
  label-lg:
    fontFamily: "Inter"
    fontSize: 14px
    fontWeight: 500
    lineHeight: 20px
    letterSpacing: 0em
  label-md:
    fontFamily: "Inter"
    fontSize: 13px
    fontWeight: 500
    lineHeight: 18px
    letterSpacing: 0em
  label-sm:
    fontFamily: "Inter"
    fontSize: 12px
    fontWeight: 500
    lineHeight: 16px
    letterSpacing: 0.01em
  mono-sm:
    fontFamily: "JetBrains Mono"
    fontSize: 12px
    fontWeight: 400
    lineHeight: 18px
    letterSpacing: 0em
```

## Layout & Spacing

SubMaker uses a generous single-column centered layout (`max-w-3xl` for upload and processing, `max-w-5xl` for review & editing) with ample breathing room (`24px`–`32px` padding) so every state has one clear focus.

```yaml
spacing:
  gutter-xs: 4px
  gutter-sm: 8px
  gutter-md: 12px
  gutter-lg: 16px
  gutter-xl: 24px
  section: 32px
  page-margin: 24px
```

## Elevation & Depth

Cards use pure white surfaces (`#FFFFFF`) over a soft `#F8FAFD` canvas, paired with subtle `1px` borders (`#E8EAED`) and gentle diffused elevation shadows (`shadow-sm` / `shadow-md`) rather than heavy outlines.

## Shapes

Generous, friendly corner radii define the visual tone: `16px` (`md`) for inner containers and subtitle rows, `24px` (`lg`) for hero dropzones and centered status cards, and `9999px` (`full`) for pill buttons, language selectors, and search inputs.

```yaml
rounded:
  sm: 8px
  DEFAULT: 12px
  md: 16px
  lg: 24px
  full: 9999px
```

## Motion & Micro-interaction

Transitions are smooth and calm (`150ms`–`220ms` ease-out) for hover states, drawer slides, and progress bar updates.

```yaml
motion:
  state-change:
    duration: 150ms
    delay: 0ms
    timingFunction: ease-out
  surface-enter:
    duration: 220ms
    delay: 0ms
    timingFunction: cubic-bezier(0.2, 0, 0, 1)
  surface-exit:
    duration: 150ms
    delay: 0ms
    timingFunction: cubic-bezier(0.3, 0, 1, 1)
```

## Voice & Content Strategy

Copy is warm, plain-spoken, and completely free of engineering jargon. Every label describes what happens in everyday human terms ("Add subtitles to any video", "Listening to your video…", "A bit fast to read", "Download Subtitles (.srt)").

## Components

Component implementations live as individual HTML sticker sheet files in
`components/`. Each file contains the canonical, styled HTML components with
`<!-- COMPONENT: name -->` comment markers. Read each file before use.

- **Button** → `@components/button.html` — `button-primary`, `button-icon`, `button-with-icon`
- **Card** → `@components/card.html` — `card-elevated`, `card-action`, `card-interactive`, `card-interactive-2`
- **Toggle** → `@components/toggle.html` — `toggle-standard`, `toggle-label`, `toggle-description`
