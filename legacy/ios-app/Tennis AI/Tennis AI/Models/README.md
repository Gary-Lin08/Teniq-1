# Models Folder

Place your Core ML models in this directory and include them in the `Tennis AI` target.

Recommended filenames in priority order:

1. `TrackNet.mlmodel`
2. `TrackNetTennis.mlmodel`
3. `TennisTrackNet.mlmodel`

Model loading:

- Xcode compiles `.mlmodel` files to `.mlmodelc` at build time and includes them in the app bundle.
- At launch, the app loads the model from its bundle. If the model is missing, the app shows an error and blocks new jobs.

This directory contains `TrackNet.mlmodel`, converted from `TrackNetV2/tf2torch/track.pt`.
