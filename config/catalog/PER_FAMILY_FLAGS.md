# Per-family forbidden flags

## garage

The garage builder does not support exterior weather models; garage is
an indoor scene. The following flags must **not** appear in a garage
entry's `args`:

- `--snow`, `--snow-grain-mm`, `--snow-dirt`, `--snow-coat`,
  `--snowfall-mmh`, `--snowfall-range-m`, `--snowflake-density`
- `--road`, `--road-wear`, `--road-wear-texel-m`, `--road-rtable`,
  `--road-detile`
- `--verge`
- `--deer`, `--deer-distance-m`, `--deer-offset-m`, `--deer-heading-deg`
- `--ego-beam`
- `--oncoming`, `--oncoming-beam`, `--oncoming-distance-m`

## tunnel

The tunnel builder also does not support these exterior-only flags:

- `--snow`, `--snow-grain-mm`, `--snow-dirt`, `--snow-coat`,
  `--snowfall-mmh`, `--snowfall-range-m`, `--snowflake-density`
- `--verge`
- `--deer`, `--deer-distance-m`, `--deer-offset-m`, `--deer-heading-deg`
- `--ego-beam`
- `--oncoming`, `--oncoming-beam`, `--oncoming-distance-m`
- `--traffic`
- `--proxy-cars`
- `--seed`
- `--allow-missing-assets`
- `--road`, `--road-wear`, `--road-wear-texel-m`, `--road-rtable`,
  `--road-detile`
- `--haze`, `--visibility-m`, `--global-illuminance-lux`
- `--sun-elevation`, `--sun-azimuth`
- `--sky`, `--sky-spectrum`

## highway, urban, rural

No per-family flag bans apply. All flags in each builder's `--help`
are potentially valid.  The `--snow` flag is valid for urban and rural
but not available as a top-level option in the current code.
