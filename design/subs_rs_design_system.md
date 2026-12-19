---
name: "subs-rs Studio"
description: "Warm, precise desktop studio system for GPU-accelerated Whisper transcription and LLM subtitle translation."
---

## Overview

subs-rs Studio is a native desktop utility for filmmakers, translators, and media editors turning video, audio, or existing `.srt` files into timed, readable subtitles. The interface pairs warm studio-paper neutrality with crisp technical hierarchy: generous breathing room, tabular monospace timestamps, and progressive disclosure that keeps everyday defaults upfront while tucking Whisper and `llama-swap` flags into an expandable drawer.

The visual style blends **Minimalism** and **Soft Precision**: tonal surface layering instead of heavy drop shadows, subtle hairline borders, and high-contrast amber and teal accents that signal active processing and completion without visual noise.

## Colors

Warm studio paper (`#FBF9F6`) grounds the desktop window so long-running transcription sessions and dense `.srt` cue lists stay comfortable to read. Deep burnt amber (`primary`) drives primary actions like starting a job, while deep teal (`secondary`) marks completed pipeline stages and ready-to-save `.srt` outputs.

```yaml
colors:
  success: "#15803D"
  on-success: "#FFFFFF"
  warning: "#B45309"
  on-warning: "#FFFFFF"
  light:
    primary: "#903F00"
    on-primary: "#FFFFFF"
    primary-container: "#B45309"
    on-primary-container: "#FFF1EB"
    secondary: "#006A63"
    on-secondary: "#FFFFFF"
    secondary-container: "#99EFE5"
    on-secondary-container: "#006F67"
    tertiary: "#005998"
    on-tertiary: "#FFFFFF"
    tertiary-container: "#0072C0"
    on-tertiary-container: "#EEF3FF"
    error: "#BA1A1A"
    on-error: "#FFFFFF"
    error-container: "#FFDAD6"
    on-error-container: "#93000A"
    background: "#FBF9F6"
    on-background: "#1B1C1A"
    surface: "#FBF9F6"
    surface-dim: "#DBDAD7"
    surface-bright: "#FBF9F6"
    surface-container-lowest: "#FFFFFF"
    surface-container-low: "#F5F3F0"
    surface-container: "#EFEEEB"
    surface-container-high: "#EAE8E5"
    surface-container-highest: "#E4E2DF"
    on-surface: "#1B1C1A"
    surface-variant: "#FADDCE"
    on-surface-variant: "#564338"
    outline: "#897267"
    outline-variant: "#DDC1B3"
    inverse-surface: "#30312F"
    inverse-on-surface: "#F2F0ED"
    inverse-primary: "#FFB68E"
  dark:
    primary: "#FFB68E"
    on-primary: "#532200"
    primary-container: "#B45309"
    on-primary-container: "#FFF1EB"
    secondary: "#80D5CB"
    on-secondary: "#003733"
    secondary-container: "#007068"
    on-secondary-container: "#9AF0E5"
    tertiary: "#9FCAFF"
    on-tertiary: "#003259"
    tertiary-container: "#0072C0"
    on-tertiary-container: "#EEF3FF"
    error: "#FFB4AB"
    on-error: "#690005"
    error-container: "#93000A"
    on-error-container: "#FFDAD6"
    background: "#131412"
    on-background: "#E4E2DF"
    surface: "#131412"
    surface-dim: "#131412"
    surface-bright: "#393938"
    surface-container-lowest: "#0E0E0D"
    surface-container-low: "#1B1C1A"
    surface-container: "#1F201E"
    surface-container-high: "#2A2A28"
    surface-container-highest: "#343533"
    on-surface: "#E4E2DF"
    surface-variant: "#564338"
    on-surface-variant: "#DDC1B3"
    outline: "#A48C7F"
    outline-variant: "#564338"
    inverse-surface: "#E4E2DF"
    inverse-on-surface: "#30312F"
    inverse-primary: "#9B4500"
```

## Typography

**Plus Jakarta Sans** anchors window titles and section headers with clean geometric clarity. **Instrument Sans** handles all form labels, controls, and subtitle cue text for effortless scanning. **Spline Sans Mono** renders `.srt` timecodes (`00:14:22,450 --> 00:14:25,100`), character-per-line counts, and CLI command previews with strict tabular alignment.

```yaml
typography:
  display-lg:
    fontFamily: "Plus Jakarta Sans"
    fontSize: 36px
    fontWeight: 700
    lineHeight: 44px
    letterSpacing: -0.5px
  display-lg-mobile:
    fontFamily: "Plus Jakarta Sans"
    fontSize: 28px
    fontWeight: 700
    lineHeight: 34px
    letterSpacing: -0.25px
  headline-lg:
    fontFamily: "Plus Jakarta Sans"
    fontSize: 24px
    fontWeight: 700
    lineHeight: 30px
    letterSpacing: -0.25px
  headline-md:
    fontFamily: "Plus Jakarta Sans"
    fontSize: 18px
    fontWeight: 600
    lineHeight: 24px
    letterSpacing: -0.1px
  title-md:
    fontFamily: "Plus Jakarta Sans"
    fontSize: 15px
    fontWeight: 600
    lineHeight: 20px
    letterSpacing: 0px
  body-md:
    fontFamily: "Instrument Sans"
    fontSize: 14px
    fontWeight: 400
    lineHeight: 21px
    letterSpacing: 0px
  body-sm:
    fontFamily: "Instrument Sans"
    fontSize: 13px
    fontWeight: 400
    lineHeight: 19px
    letterSpacing: 0px
  label-lg:
    fontFamily: "Instrument Sans"
    fontSize: 14px
    fontWeight: 600
    lineHeight: 20px
    letterSpacing: 0px
  label-md:
    fontFamily: "Instrument Sans"
    fontSize: 12px
    fontWeight: 600
    lineHeight: 16px
    letterSpacing: 0.2px
  label-sm:
    fontFamily: "Instrument Sans"
    fontSize: 12px
    fontWeight: 500
    lineHeight: 14px
    letterSpacing: 0.3px
  mono-md:
    fontFamily: "Spline Sans Mono"
    fontSize: 13px
    fontWeight: 500
    lineHeight: 18px
    letterSpacing: 0px
  mono-sm:
    fontFamily: "Spline Sans Mono"
    fontSize: 12px
    fontWeight: 500
    lineHeight: 16px
    letterSpacing: 0px
```

## Layout & Spacing

The desktop workspace uses a **two-column split workbench** inside a 1280px frame: a fixed-proportion left inspector rail (roughly 420px) for media selection, essential options, collapsible Advanced CLI settings, and live job progress, paired with a fluid right pane for the `.srt` cue preview and export bar. An 8px base grid (with a 4px micro-step) governs all padding and gaps.

```yaml
spacing:
  gutter-xs: 4px
  gutter-sm: 8px
  gutter-md: 16px
  gutter-lg: 24px
  gutter-xl: 32px
  section: 48px
  page-margin: 24px
```

## Elevation & Depth

Hierarchy relies on **tonal surface layering** (`surface` → `surface-container-low` → `surface-container-lowest`) paired with subtle `outline-variant` hairline borders. Cards and panels avoid heavy drop shadows; only floating popovers or active primary buttons use a restrained ambient lift.

## Shapes

**Soft Precision** keeps the desktop tool approachable yet exact: 12px outer card corners, 8px inner controls and buttons, and pill-shaped (`9999px`) status badges and stage chips. Nested elements step down their radius by the container padding.

```yaml
rounded:
  sm: 4px
  DEFAULT: 8px
  md: 12px
  lg: 16px
  xl: 24px
  full: 9999px
```

## Motion & Micro-interaction

Motion is crisp and functional. Button presses and toggle switches respond within 100ms, while the Advanced CLI drawer and stage transitions decelerate smoothly over 220ms. Progress bars animate deterministically with real percentage updates; nothing pulses or loops purely for decoration.

```yaml
motion:
  state-change:
    duration: 100ms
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

- **Tone of voice:** Direct, technical, unhurried. Name exact tools and outputs (`ffmpeg`, `Whisper`, `llama-swap`, `.srt`) without marketing fluff.
- **Capitalisation:** Sentence case for all headings, labels, buttons, and menu items (`Generate subtitles`, `Advanced CLI options`).
- **Button and action labels:** Verb + outcome (`Generate subtitles`, `Open .srt folder`, `Copy cue`).
- **Numbers and timecodes:** Always use tabular monospace (`00:14:22,450`, `22 chars/line`, `18.4x real time`).

## Components

Component implementations live as individual HTML sticker sheet files in
`components/`. Each file contains the canonical, styled HTML components with
`<!-- COMPONENT: name -->` comment markers. Read each file before use.

- **Button** → `@components/button.html` — `button-primary`, `button-icon`, `button-with-icon`
- **Card** → `@components/card.html` — `card-elevated`, `card-action`, `card-interactive`, `card-interactive-2`
- **Input Field** → `@components/input-field.html` — `input-field-text`, `input-field-icon`
- **Select** → `@components/select.html` — `select-native`, `select-custom`
