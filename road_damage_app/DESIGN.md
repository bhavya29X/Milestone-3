---
name: RoadScan
description: Road damage read from one photograph, introduced by a scroll-driven 3D night road.
colors:
  night: "#0C0E10"
  slab: "#14171A"
  raise: "#1C2024"
  line: "#2A2F34"
  line-strong: "#3A4046"
  chalk: "#EEECE6"
  mute: "#9EA19B"
  dim: "#7A7E78"
  hivis: "#FF6A1F"
  danger: "#FF7A6E"
typography:
  hero:
    fontFamily: "Schibsted Grotesk, system-ui, -apple-system, Segoe UI, sans-serif"
    fontSize: "clamp(44px, min(6.6vw, 11.5svh), 116px)"
    fontWeight: 650
    lineHeight: 0.92
    letterSpacing: "-0.05em"
  display:
    fontFamily: "Schibsted Grotesk, system-ui, -apple-system, Segoe UI, sans-serif"
    fontSize: "clamp(40px, 5.4vw, 84px)"
    fontWeight: 600
    lineHeight: 0.98
    letterSpacing: "-0.04em"
  body:
    fontFamily: "Schibsted Grotesk, system-ui, -apple-system, Segoe UI, sans-serif"
    fontSize: "16px"
    fontWeight: 400
    lineHeight: 1.6
  label:
    fontFamily: "Red Hat Mono, ui-monospace, Menlo, Consolas, monospace"
    fontSize: "12px"
    fontWeight: 500
    letterSpacing: "0.06em"
  data:
    fontFamily: "Red Hat Mono, ui-monospace, Menlo, Consolas, monospace"
    fontSize: "13px"
    fontWeight: 400
    fontFeature: "\"tnum\""
rounded:
  none: "0px"
  pill: "999px"
spacing:
  gutter: "clamp(16px, 2vw, 32px)"
  page: "clamp(20px, 4.4vw, 72px)"
  section: "clamp(96px, 16vh, 180px)"
components:
  button-primary:
    backgroundColor: "{colors.hivis}"
    textColor: "{colors.night}"
    rounded: "{rounded.pill}"
    padding: "16px 22px"
  button-primary-hover:
    backgroundColor: "{colors.chalk}"
  button-ghost:
    textColor: "{colors.chalk}"
    rounded: "{rounded.pill}"
    padding: "16px 22px"
  submit:
    backgroundColor: "{colors.hivis}"
    textColor: "{colors.night}"
    rounded: "{rounded.pill}"
    padding: "22px 28px"
    width: "100%"
  plate:
    backgroundColor: "{colors.slab}"
    rounded: "{rounded.none}"
  confidence-meter:
    backgroundColor: "{colors.hivis}"
    height: "4px"
---

# Design System: RoadScan

## Overview

**Creative North Star: "The Night Road Survey"**

The page opens on a rendered stretch of asphalt at night, built in WebGL: worn lane paint, a longitudinal crack, a transverse crack, an alligator-cracked patch and a pothole. A hi-vis orange scan line sweeps the road, and wireframe boxes in the four class colours mark each defect. Scrolling flies the camera to each damage type in turn and ends looking straight down, the way the model sees a photo. The rest of the page is a long, quiet survey report: how it works, the scan bench, results, the model, limits and how to run it.

The look is dark asphalt, road-paint white and one hi-vis orange. Structure comes from hairlines, large type and space; motion carries the story (camera flight, word reveals, drawn rails and meters), never decoration.

Rejected on purpose: neon-on-black glow effects, glassy cards, and the earlier yellow survey grid and pale specimen-sheet looks.

**Key Characteristics:**
- A real 3D scene in the first viewport, labelled as an illustration, not a model result.
- One accent (hi-vis orange) for actions, the scan line and measured scores.
- Class colours appear only where they identify a damage class.
- Long scroll with one story section, then report sections separated by hairlines.
- Every animation respects reduced motion.

## Colors

Asphalt darks, road-paint white and one hi-vis orange.

### Primary
- **Hi-Vis Orange** (#FF6A1F): primary buttons, the scan line in 3D and on the upload plate, confidence meters, the scroll progress bar, focus rings, selection.

### Neutral
- **Night Asphalt** (#0C0E10): page ground and 3D fog.
- **Slab** (#14171A) and **Raised Slab** (#1C2024): plate, code blocks, compare backdrop.
- **Hairline** (#2A2F34) and **Strong Hairline** (#3A4046): rules, outlines, ghost-button borders.
- **Road-Paint White** (#EEECE6): text and lane markings.
- **Mute** (#9EA19B) and **Dim** (#7A7E78): secondary text and labels.
- **Fault** (#FF7A6E): error notice only.

Class colours (#ef4444, #2563eb, #d97706, #16a34a) come from the model's annotation code and must match the drawn boxes.

### Named Rules
**The Hi-Vis Rule.** Orange means "act here" or "this was measured". Anything else stays neutral.

## Typography

**Sans:** Schibsted Grotesk (self-hosted). **Mono:** Red Hat Mono (self-hosted), used for labels and measured values only.

### Hierarchy
- **Hero** (650, clamp(44px, min(6.6vw, 11.5svh), 116px), line-height 0.92, tracking -0.05em): the opening headline.
- **Display** (600, up to 84px, tracking -0.04em): section headings and tour step titles.
- **Body** (400, 16 to 20px, line-height 1.6).
- **Label** (Red Hat Mono 500, 12px, uppercase, 0.06em tracking).
- **Data** (Red Hat Mono, tabular figures): scores, box coordinates, timings, spec values.

## Layout

12-column grid, fluid gutter clamp(16px, 2vw, 32px), page padding clamp(20px, 4.4vw, 72px), sections padded clamp(96px, 16vh, 180px). The tour is a 600svh section with a sticky full-screen canvas; on wide screens the 3D scene is shifted right so text sits on the left over a dark scrim. Breakpoints: 1000px (columns stack, tour shift halves) and 640px (text moves to the bottom of the tour, navigation hides).

## Elevation & Depth

Flat. Depth comes from the 3D scene, tonal slabs and hairlines.

**Shadow Vocabulary:**
- `0 4px 18px rgba(0,0,0,.45)`: compare-slider knob only.

## Shapes

Square plates, images and tables. Buttons and the header call-to-action are full pills (999px). Class dots are circles. The upload plate has 22px registration corners that close in when a file is dragged over.

## Components

### Buttons
Pill-shaped. Primary is hi-vis orange with dark text and turns road-paint white on hover; ghost buttons have a strong hairline border that turns white on hover. Arrows slide 4px on hover.

### 3D tour (signature)
WebGL road with fbm asphalt, paint wear, procedural cracks (polyline and Voronoi), a displaced pothole, an orange scan band with a trailing grid, and box wireframes with HTML labels projected from 3D. Six camera keyframes are driven by scroll with eased interpolation and mouse parallax. Pauses off-screen; hides cleanly without WebGL.

### Upload plate
Slab ground, registration corners, upload icon; drag-over turns corners orange; the chosen photo opens from the centre; while analysing, the photo goes grey under a graticule and the scan line sweeps. Mouse tilt in 3D on desktop. Submit button is a full-width orange pill with a spinner state.

### Results
Three large figures (detections, CPU time, threshold), a per-class count bar row, a compare slider (original / annotated), and a list where every finding shows its ID, class, score, a confidence meter with a threshold tick, and its box coordinates.

## Do's and Don'ts

### Do:
- **Do** keep hi-vis orange (#FF6A1F) as the only accent.
- **Do** label the 3D scene as an illustration, not a model result.
- **Do** show every finding with its score, meter and box.
- **Do** keep the disclaimer and provisional-threshold note on the page.
- **Do** keep reduced-motion support for every animation.

### Don't:
- **Don't** add coloured glows or halos; the hook flags them.
- **Don't** use class colours outside class identification.
- **Don't** add accuracy claims or present scores as probabilities.
