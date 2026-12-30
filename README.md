# umbrella-album-day (相册里的这一天)

In-app Agent skill: split-screen umbrella photo canopy collage poster (相册里的这一天, 1080x1440 PNG) with offline segmentation protection

- **Effect ID**: `b5-a08`
- **Output**: PNG 1080×1440
- **In-App Compliant**: 100% offline deterministic rendering (Python stdlib + Pillow + NumPy + ffmpeg), bundled OFL fonts, zero external APIs or runtime downloads, validated with `creation-skill-creator` 7-gate strict preflight (`0 errors, 0 warnings`).

## Quick Usage

See [SKILL.md](SKILL.md) for the full in-app execution contract and [references/params.md](references/params.md) for all JSON parameters.

```bash
python3 scripts/render.py --out outputs --config-json '{"source": "input.jpg"}'
```

## License

MIT (see [LICENSE](LICENSE); bundled fonts licensed under SIL OFL 1.1 in `assets/fonts/OFL.txt`).
