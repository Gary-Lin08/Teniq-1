# Contributing

Thanks for helping. The most valuable contributions right now are:

1. **Footage.** Phone recordings of real play, from any angle and at 60 fps if possible, that you own and are happy to
   release under CC BY 4.0. Open an issue first; don't attach large files to pull requests.
2. **Labels.** Frame-accurate hits, bounces and shot types on that footage.
3. **Failure reports.** A clip where the engine is confidently wrong is worth more than one where it is right. Use the
   bug template and attach `analysis.json`.

## Development

```sh
python -m pip install "./engine[test]"
PYTHONPATH=engine python -m pytest engine/tests -q
```

Changes to the web or desktop app belong in [tennis-ai-app](https://github.com/Gary-Lin08/tennis-ai-app).

## Rules for accuracy changes

- Report before/after numbers on the same benchmark split, using the scripts in `engine/scripts/`.
- Never loosen an honesty gate (speed fit residual, line-call interval, court alignment) just to publish more numbers.
  If a gate must change, justify it with synthetic and real-data evidence in the pull request.
- Keep the code free of network calls and telemetry; analysis must run offline.

By contributing you agree that your contribution is licensed under Apache-2.0.
