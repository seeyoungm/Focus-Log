# FocusLog

SwiftUI iPhone simulator prototype for the study-focus project.

## What it does

- loads a bundled CoreML focus model if one exists
- lets you pick a test movie in the simulator
- samples clip frames and runs a `focused / blank` prediction
- keeps a separate drowsiness card as a prototype placeholder/demo state

## Model hookup

1. Export the PyTorch checkpoint to CoreML.

```bash
python -m pip install coremltools
python export_coreml.py \
  --run-dir ./artifacts/daisee_blank/2026-04-12_v2
```

2. Drag the exported `.mlpackage` or `.mlmodel` into the `FocusLog` target in Xcode.
3. Prefer the file name `FocusLogBlankClassifier.mlpackage`.

Xcode will compile it into `.mlmodelc` automatically at build time.

## Run

1. Open `ios/StudyFocusPrototype/StudyFocusPrototype.xcodeproj` in Xcode.
2. Choose an iPhone Simulator.
3. Run the `FocusLog` scheme.
4. Tap `Pick Test Video` and choose a clip.

The app automatically searches the bundle for:

- `FocusLogBlankClassifier`
- `FocusLogClassifier`
- `StudyFocusBlankClassifier`
- `StudyFocusClassifier`
- `FocusBlankClassifier`
- `FocusClassifier`

## Notes

- The simulator is set up for clip-based testing, not live camera capture.
- The drowsiness panel is a placeholder/demo control in this prototype.
- If you want, the next step can be a real-device camera pipeline and a converted eye-state model.
