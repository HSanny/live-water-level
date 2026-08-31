# live-water-level

<p align="center">
  <img src="docs/media/gauge_reading.gif" alt="Reading a water level in metres off a graduated gauge" width="640">
</p>

**Read a water level off a gauge — in metres — straight from a camera frame, on CPU.**

A fixed camera already points at most staff gauges, so the level can be read from the
video you already have, with no extra sensor in the water. The pipeline segments the
water, finds the graduated ruler, crosses the two, reads the level against a two-point
calibration, and reports how much it trusts the number.

<table>
  <tr>
    <td align="center"><img src="docs/media/lock_wall.gif" width="320"><br><sub>Waterline on a clean lock wall</sub></td>
    <td align="center"><img src="docs/media/surface_line.gif" width="320"><br><sub>Surface line across an open estuary</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/media/open_water_region.gif" width="320"><br><sub>Water-region segmentation, coastal</sub></td>
    <td align="center"><img src="docs/demo.png" width="320"><br><sub>Annotated still + level badge</sub></td>
  </tr>
</table>

```bash
make install && make app      # Gradio demo at http://localhost:7860
```

More depth: [`MODEL_CARD.md`](MODEL_CARD.md) · [`TRAINING.md`](TRAINING.md) · [`NOTES.md`](NOTES.md)

> Generic, from-scratch reimplementation for portfolio purposes. No employer, client,
> or PUB data or code is used anywhere here; sample clips are public-domain /
> Creative-Commons footage.

MIT — see [`LICENSE`](LICENSE).
</content>
