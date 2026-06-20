# Number Detection Evolution Process

Local web tool for a two-stage pool-ball number recognition loop:

```text
ball detector -> ball crops -> color/pattern classifier -> number mapping
```

The UI labels crops with `cue, 1, 2, ..., 10, ignore`, while the manifest stores
the richer fields used for training:

- `number_label`
- `color_label`
- `pattern_label`
- `color_pattern_class`
- `trainable`
- `quality`

Ultralytics classify trains these classes by default:

```text
cue_ball
yellow_solid
blue_solid
red_solid
purple_solid
orange_solid
green_solid
maroon_solid
black_solid
yellow_stripe
blue_stripe
```

## Start

```powershell
.\setup_env.ps1
.\start.ps1
```

Then open:

```text
http://127.0.0.1:8788
```

## Workflow

1. Import an MP4 and extract frames.
   The import panel shows upload/extraction progress while frames are being written.
2. Pick an existing ball detector `.pt`.
3. Generate ball crops from the selected frame or all missing frames.
4. Label crops with the UI buttons or shortcuts.
5. Preview the trainable classify dataset.
6. Train an Ultralytics classification model.
7. Predict crops and use `color_pattern_class -> number` mapping for output.
