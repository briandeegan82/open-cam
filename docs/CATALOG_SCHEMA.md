# Scene Catalog Schema

Version: 1 | Last updated: 2026-12-12

## Top-level keys

| Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `schema_version` | integer | no | 1 | Schema version. Only `1` is supported. |
| `scenes` | mapping | yes | — | Scene name → entry mapping. |

Any other top-level key is invalid and will cause the catalog tool to
reject the file.

## Entry keys

Each value inside `scenes` is a mapping with the following keys:

| Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `family` | string | yes | — | Scene family: `highway`, `urban`, `rural`, `garage` or `tunnel`. |
| `args` | list of strings | no | `[]` | Builder CLI arguments. |
| `traffic` | list of strings | no | `[]` | Traffic variants to expand over. Each value produces an additional `--traffic <val>` in the output command. |
| `focus-distances` | list of numbers | no | `[]` | Focus-distance variants in metres. Each value produces `--camera realistic --focus-distance <N>` in the output command. |

The catalog tool creates one output scene per **cross-product** of
`traffic × focus-distances`. If a scene has no expansion list, it
produces exactly one command.

## Family: highway

Builder: `tools/build_highway_scene.py`

Allowed flags (subset used by the catalog; the full set of `--help`
options is always valid on the builder itself):

| Flag | Valid values | Description |
| --- | --- | --- |
| `--sky` | `analytic`, `hosek`, `kloofendal_43d_clear`, `kloofendal_48d_partly_cloudy`, `prague`, `syferfontein_6d_clear` | Sky model |
| `--sun-elevation` | float `[0,90]` | Sun elevation degrees (for analytic) |
| `--time-of-day` | `day`, `dusk`, `night` | Lighting mode |
| `--road-wetness` | `dry`, `damp`, `wet`, `flooded` | Road water state |
| `--snow` | `none`, `verges`, `slush`, `packed` | Snow model |
| `--road` | `asphalt031`, `asphalt026c`, `asphalt023s`, `asphalt030`, `asphalt021`, `concrete046`, `pavingstones070`, `pavingstones128`, `plain` | Road texture |
| `--road-wear` | `none`, `light`, `moderate`, `heavy` | Road wear level |
| `--road-wear-texel-m` | float | Wear-map texel size (metres) |
| `--road-rtable` | string | Road r-table CSV or name |
| `--road-detile` | `auto`, `off` | Break up texture repeat |
| `--verge` | `grass004`, `gravel023`, `ground062s` | Verge texture |
| `--traffic` | `default`, `none` | Traffic variant (also supported via `traffic:` key) |
| `--proxy-cars` | flag | Use box proxies |
| `--vegetation` | `full`, `shrubs`, `none` | Vegetation density |
| `--seed` | integer | Scenario seed |
| `--camera` | `perspective`, `pinhole`, `thinlens`, `realistic` | Camera type |
| `--focus-distance` | float (>0) | Focus distance metres (camera must be `realistic` or `thinlens`) |
| `--cam-height` | float | Camera height above road (m) |
| `--cam-lane` | int | Ego lane index |
| `--cam-pitch` | float | Camera pitch degrees |
| `--xres` | int (>0) | Film horizontal resolution |
| `--yres` | int (>0) | Film vertical resolution |
| `--pixelsamples` | int (>0) | Samples per pixel |
| `--film` | `spectral`, `rgb` | Film type |
| `--spectral-nbuckets` | int (>0) | Spectral bucket count |
| `--maxdepth` | int (>0) | Path max depth |
| `--sampler` | `pmj02bn`, `zsobol` | Pixel sampler |
| `--regularize` | flag | Path regularization |
| `--light-layers` | flag | Write rear-lamp light layer |
| `--film-output` | string | Output filename |
| `--film-diagonal-mm` | float | Realistic camera film diagonal |
| `--fov` | float (>0) | Pinhole/thinlens FOV degrees |
| `--thinlens-lens-radius` | float | Thin-lens lens radius |
| `--lensfile` | string | Realistic camera lens file |
| `--aperture-diameter-mm` | float | Aperture diameter |
| `--haze` | `none`, `clear`, `hazy`, `mist`, `fog` | Atmospheric haze |
| `--visibility-m` | float | Visibility distance (metres) |
| `--haze-phase` | `effective`, `mixed`, `two-component` | Haze phase function |
| `--haze-height-m` | float | Haze layer height |
| `--global-illuminance-lux` | float | Override horizontal illuminance |
| `--prague-dataset` | path | Prague sky dataset file |
| `--prague-visibility-km` | float | Prague visibility (20–131.8 km) |
| `--turbidity` | float (1–10) | Turbidity for Hosek sky |
| `--sky-spectrum` | `rgb`, `daylight` | Sky spectral mode |
| `--sun-azimuth` | float | Sun azimuth from road direction (degrees) |
| `--camera` | — | See above |
| `--exposure-s` | float | Integration time (seconds) |
| `--rolling-line-time-s` | float | Rolling shutter interval |
| `--headlamps` | `auto`, `mixed`, `led`, `halogen`, `off` | Headlamp type |
| `--brake-lights` | `none`, `lead`, `all` | Brake light setting |
| `--tail-lamps` | `detailed`, `simple` | Taillamp detail |
| `--rear-fog-lamps` | `auto`, `on`, `none` | Rear fog lamp |
| `--rear-fog-visibility-m` | float | Rear fog trigger distance |
| `--indicators` | `none`, `lead`, `all` | Direction indicators |
| `--indicator-side` | `left`, `right`, `hazard` | Indicator side |
| `--reversing-lamps` | `none`, `lead`, `all` | Reversing lamps |
| `--rear-lamp-beam` | `shaped`, `lambertian` | Rear lamp beam shape |
| `--streetlights` | `auto`, `none`, `led_4000k`, `hps` | Street lights |
| `--retroreflective` | `auto`, `on`, `off` | Retro reflectors |
| `--street-furniture` | `none`, `pavement` | Pavement furniture (shared) |
| `--light-layers` | flag | Light layer output |
| `--film` | `spectral`, `rgb` | Film type |
| `--film-lambda-min` | float | Film band minimum |
| `--film-lambda-max` | float | Film band maximum |
| `--step-nm` | float | Spectral step size |
| `--sampler-seed` | int | Sampler seed |
| `--guiding` | flag | Path guiding (OpenPGL) |
| `--lamp-regularize` | float | Lamp regularization |
| `--fog-bank` | `Z0:Z1` | Fog bank range |
| `--fog-bank-ramp-m` | float | Fog bank transition distance |
| `--fog-bank-outside` | flag | Fog outside tunnel |
| `--fog-patchiness` | float | Fog-patch uniformity |
| `--fog-patch-scale-m` | float | Fog-patch scale |
| `--fog-patch-seed` | int | Fog-patch seed |
| `--fog-droplets` | `none`, `advection`, `radiation` | Fog droplet model |
| `--haze-albedo` | float (0–1) | Haze single-scatter albedo |
| `--haze-profile` | `exponential`, `layer` | Haze vertical profile |
| `--night-sun-elevation` | float | Night sun elevation |
| `--twilight-sun-elevation` | float | Twilight sun elevation |
| `--moon-phase-deg` | float (0–180) | Moon phase |
| `--moon-elevation` | float | Moon elevation |
| `--moon-azimuth` | float | Moon azimuth |
| `--headlamps` | `auto`, `mixed`, `led`, `halogen`, `off` | Headlamp model |
| `--tail-lamps` | `detailed`, `simple` | Taillamp model |
| `--brake-lamps` | `none`, `lead`, `all` | Brake lights |
| `--indicators` | `none`, `lead`, `all` | Turn indicators |
| `--indicator-side` | `left`, `right`, `hazard` | Indicator side |
| `--reversing-lamps` | `none`, `lead`, `all` | Reversing lamps |
| `--rear-lamp-beam` | `shaped`, `lambertian` | Rear lamp beam shape |
| `--distant-terrain` | `auto`, `none`, `hills` | Distant terrain |

## Family: urban

Builder: `tools/build_urban_scene.py`

| Flag | Valid values | Description |
| --- | --- | --- |
| `--signal-state` | `red`, `amber`, `green` | Ego-facing signal |
| `--signal-pwm-hz` | float | Traffic LED PWM frequency |
| `--signal-duty` | float (0–1) | Signal duty cycle |
| `--signal-model` | `procedural`, `nyc80s`, `backplate12` | Signal head type |
| `--street-furniture` | `none`, `pavement` | Pavement furniture |
| `--work-zone` | `none`, `cones`, `drums` | Construction zone |
| `--two-wheelers` | `none`, `parked` | Motorbike/scooter placement |
| `--shop-signs` | string | Shop LED sign config value |
| `--shop-pwm-hz` | float | Shop LED PWM frequency |
| `--shop-duty` | float (0–1) | Shop LED duty cycle |
| `--lit-windows` | float (0–1) | Fraction of lit windows |
| `--facade-style` | `procedural`, `kits` | Facade model |
| `--kit-storeys` | `match`, `kit` | Kit storey mode |
| `--kit-cross-street` | `on`, `off` | Cross-street kit lots |
| `--kit-metals` | `conductor`, `diffuse` | Kit metal treatment |
| `--facade-textures` | `none`, `mixed` | Facade texture maps |
| `--road-wetness` | `dry`, `damp`, `wet`, `flooded` | Road water |
| `--puddles` | flag | Water in wheel ruts |
| `--spray` | flag | Spray behind vehicles |
| `--wet-marking-rl` | float | Wet marking reflectance |
| `--rain-ripples` | `auto`, `off` | Raindrop ripples |
| `--tyre-tracks` | float | Tyre track dryness |
| `--vru` | `none`, `pedestrian`, `child`, `cyclist`, `motorcyclist`, `escooter` | AEB target |
| `--vru-distance-m` | float | Target distance ahead |
| `--vru-offset-m` | float | Lateral offset from edge |
| `--vru-motion` | `crossing`, `along` | Target motion direction |
| `--vru-gait-phase` | float (0–1) | Stride phase |
| `--vru-speed-kmh` | float | Target speed km/h |
| `--vru-bike` | string | Imported bike model name |
| `--vru-turn-radius-m` | float | Rider turn radius |
| `--vru-lean-deg` | float | Rider lean angle |
| `--vru-steer-deg` | float | Handlebar angle |
| `--vru-lamps` | `auto`, `on`, `off` | Two-wheeler lamps |
| `--vru-obstruction` | `none`, `parked-cars` | Obstacles behind target |
| `--vru-clothing` | `dark`, `light`, `ncap`, `red`, `yellow` | Target clothing |
| `--vru-skin-tau` | float | Melanin optical depth |
| `--sign-set` | `none`, `stvo`, `mutcd` | Sign artwork row |
| `--sign-start-m` | float | First sign distance |
| `--sign-spacing-m` | float | Sign spacing |
| `--sign-offset-m` | float | Sign-to-edge gap |
| `--sign-bottom-m` | float | Sign bottom height |
| `--sign-sheeting` | `type1`, `type3`, `type11` | Retro sheeting class |
| `--time-of-day` | `day`, `dusk`, `night` | Lighting mode |
| `--sun-elevation` | float [0–90] | Sun elevation |
| `--sun-azimuth` | float | Sun azimuth |
| `--headlamps` | `auto`, `mixed`, `led`, `halogen`, `off` | Headlamp type |
| `--brake-lights` | `none`, `lead`, `all` | Brake lights |
| `--tail-lamps` | `detailed`, `simple` | Taillamp detail |
| `--rear-fog-lamps` | `auto`, `on`, `none` | Rear fog lamp |
| `--rear-fog-visibility-m` | float | Rear fog trigger |
| `--indicators` | `none`, `lead`, `all` | Direction indicators |
| `--indicator-side` | `left`, `right`, `hazard` | Indicator side |
| `--reversing-lamps` | `none`, `lead`, `all` | Reversing lamps |
| `--rear-lamp-beam` | `shaped`, `lambertian` | Rear lamp beam |
| `--streetlights` | `auto`, `none`, `led_4000k`, `hps` | Street lights |
| `--retroreflective` | `auto`, `on`, `off` | Retro reflectors |
| `--camera` | `perspective`, `pinhole`, `thinlens`, `realistic` | Camera |
| `--focus-distance` | float (>0) | Focus distance |
| `--seed` | int | Seed |
| `--proxy-cars` | flag | Box proxies |
| `--allow-missing-assets` | flag | Skip missing assets |
| `--out-dir` | path | Output directory |
| `--exposure-s` | float | Integration time |
| `--rolling-line-time-s` | float | Rolling shutter |
| `--film` | `spectral`, `rgb` | Film type |
| `--xres`, `--yres` | int (>0) | Film resolution |
| `--pixelsamples` | int (>0) | Samples per pixel |
| `--maxdepth` | int (>0) | Max depth |
| `--regularize` | flag | Path regularization |
| `--lensfile` | string | Lens file |
| `--aperture-diameter-mm` | float | Aperture diameter |
| `--film-diagonal-mm` | float | Film diagonal |
| `--fov` | float (>0) | FOV degrees |
| `--thinlens-lens-radius` | float | Lens radius |
| `--cam-height` | float | Camera height |
| `--cam-pitch` | float | Camera pitch |
| `--sky-spectrum` | `rgb`, `daylight` | Sky spectrum mode |
| `--spectral-nbuckets` | int (>0) | Spectral buckets |
| `--spectral-lambda-min` | float | Spectral min |
| `--spectral-lambda-max` | float | Spectral max |
| `--step-nm` | float | Step size |
| `--film-lambda-min` | float | Film band min |
| `--film-lambda-max` | float | Film band max |
| `--camera` | — | See above |
| `--exposure-s` | float | Integration time |
| `--rolling-line-time-s` | float | Rolling shutter |
| `--headlamps` | `auto`, `mixed`, `led`, `halogen`, `off` | Headlamp model |
| `--tail-lamps` | `detailed`, `simple` | Taillamp model |
| `--brake-lamps` | `none`, `lead`, `all` | Brake lights |
| `--indicators` | `none`, `lead`, `all` | Turn indicators |
| `--indicator-side` | `left`, `right`, `hazard` | Indicator side |
| `--reversing-lamps` | `none`, `lead`, `all` | Reversing lamps |
| `--rear-lamp-beam` | `shaped`, `lambertian` | Rear lamp beam shape |
| `--distant-terrain` | `auto`, `none`, `hills` | Distant terrain |

## Family: rural

Builder: `tools/build_rural_scene.py`

| Flag | Valid values | Description |
| --- | --- | --- |
| `--ego-beam` | `low`, `high` | Ego headlamp mode |
| `--oncoming` | `car`, `none` | Oncoming vehicle |
| `--oncoming-beam` | `low`, `high` | Oncoming beam mode |
| `--oncoming-distance-m` | float | Oncoming distance ahead |
| `--deer` | `none`, `roe`, `red` | Deer model |
| `--deer-distance-m` | float | Deer distance ahead |
| `--deer-offset-m` | float | Lateral position |
| `--deer-heading-deg` | float | Deer heading rotation |
| `--road-wetness` | `dry`, `damp`, `wet`, `flooded` | Road water |
| `--puddles` | flag | Puddles |
| `--spray` | flag | Spray |
| `--wet-marking-rl` | float | Wet marking reflectance |
| `--rain-ripples` | `auto`, `off` | Rain ripples |
| `--tyre-tracks` | float | Tyre track dryness |
| `--time-of-day` | `day`, `dusk`, `night` | Lighting mode |
| `--headlamps` | `auto`, `mixed`, `led`, `halogen`, `off` | Headlamp model |
| `--tail-lamps` | `detailed`, `simple` | Taillamp model |
| `--brake-lamps` | `none`, `lead`, `all` | Brake lights |
| `--indicators` | `none`, `lead`, `all` | Turn indicators |
| `--indicator-side` | `left`, `right`, `hazard` | Indicator side |
| `--reversing-lamps` | `none`, `lead`, `all` | Reversing lamps |
| `--rear-lamp-beam` | `shaped`, `lambertian` | Rear lamp beam shape |
| `--distant-terrain` | `auto`, `none`, `hills` | Distant terrain |
| `--camera` | `perspective`, `pinhole`, `thinlens`, `realistic` | Camera |
| `--focus-distance` | float (>0) | Focus distance |
| `--seed` | int | Seed |
| `--proxy-cars` | flag | Box proxies |
| `--out-dir` | path | Output directory |
| `--exposure-s` | float | Integration time |
| `--rolling-line-time-s` | float | Rolling shutter |
| `--film` | `spectral`, `rgb` | Film type |
| `--xres`, `--yres` | int (>0) | Film resolution |
| `--pixelsamples` | int (>0) | Samples per pixel |
| `--maxdepth` | int (>0) | Max depth |
| `--regularize` | flag | Path regularization |
| `--lensfile` | string | Lens file |
| `--aperture-diameter-mm` | float | Aperture diameter |
| `--film-diagonal-mm` | float | Film diagonal |
| `--fov` | float (>0) | FOV degrees |
| `--thinlens-lens-radius` | float | Lens radius |
| `--cam-height` | float | Camera height |
| `--cam-pitch` | float | Camera pitch |
| `--haze` | `none`, `clear`, `hazy`, `mist`, `fog` | Atmospheric haze |
| `--visibility-m` | float | Visibility distance |
| `--haze-phase` | `effective`, `mixed`, `two-component` | Haze phase function |
| `--haze-height-m` | float | Haze layer height |
| `--global-illuminance-lux` | float | Override horizontal illuminance |
| `--prague-dataset` | path | Prague sky dataset file |
| `--prague-visibility-km` | float | Prague visibility |
| `--turbidity` | float (1–10) | Turbidity for Hosek |
| `--sky` | string | Sky model name |
| `--sky-spectrum` | `rgb`, `daylight` | Sky spectral mode |
| `--sun-azimuth` | float | Sun azimuth |
| `--night-sun-elevation` | float | Night sun elevation |
| `--twilight-sun-elevation` | float | Twilight sun elevation |
| `--moon-phase-deg` | float (0–180) | Moon phase |
| `--moon-elevation` | float | Moon elevation |
| `--moon-azimuth` | float | Moon azimuth |
| `--camera` | — | See above |
| `--exposure-s` | float | Integration time |
| `--rolling-line-time-s` | float | Rolling shutter |
| `--headlamps` | `auto`, `mixed`, `led`, `halogen`, `off` | Headlamp model |
| `--tail-lamps` | `detailed`, `simple` | Taillamp model |
| `--brake-lamps` | `none`, `lead`, `all` | Brake lights |
| `--indicators` | `none`, `lead`, `all` | Turn indicators |
| `--indicator-side` | `left`, `right`, `hazard` | Indicator side |
| `--reversing-lamps` | `none`, `lead`, `all` | Reversing lamps |
| `--rear-lamp-beam` | `shaped`, `lambertian` | Rear lamp beam shape |

## Family: garage

Builder: `tools/build_garage_scene.py`

| Flag | Valid values | Description |
| --- | --- | --- |
| `--view` | `front`, `rear`, `left`, `right` | Camera view direction |
| `--lighting` | `fluorescent`, `led`, `mixed` | Lighting type |
| `--fluorescent-type` | `f2`, `f11` | CIE fluorescent type |
| `--lights-off-fraction` | float (0–1) | Fraction of dead luminaires |
| `--mains-flicker` | `on`, `off` | Mains flicker |
| `--mains-hz` | `50.0`, `60.0` | Mains frequency |
| `--mains-phases` | `1`, `3` | Mains phases |
| `--fluorescent-ballast` | `magnetic`, `electronic` | Ballast type |
| `--led-percent-flicker` | float | LED driver ripple % |
| `--occupancy` | float (0–1) | Bay occupancy fraction |
| `--ego-body` / `--no-ego-body` | flag | Include ego car body |
| `--camera` | `perspective`, `pinhole`, `thinlens`, `realistic` | Camera |
| `--focus-distance` | float (>0) | Focus distance |
| `--seed` | int | Seed |
| `--proxy-cars` | flag | Box proxies |
| `--out-dir` | path | Output directory |
| `--exposure-s` | float | Integration time |
| `--rolling-line-time-s` | float | Rolling shutter |
| `--film` | `spectral`, `rgb` | Film type |
| `--xres`, `--yres` | int (>0) | Film resolution |
| `--pixelsamples` | int (>0) | Samples per pixel |
| `--maxdepth` | int (>0) | Max depth |
| `--regularize` | flag | Path regularization |
| `--lensfile` | string | Lens file |
| `--aperture-diameter-mm` | float | Aperture diameter |
| `--film-diagonal-mm` | float | Film diagonal |
| `--fov` | float (>0) | FOV degrees |
| `--thinlens-lens-radius` | float | Lens radius |
| `--allow-missing-assets` | flag | Skip missing assets |
| `--road-wetness` | `dry`, `damp`, `wet`, `flooded` | Road water |
| `--puddles` | flag | Puddles |
| `--spray` | flag | Spray |
| `--wet-marking-rl` | float | Wet marking reflectance |
| `--rain-ripples` | `auto`, `off` | Rain ripples |
| `--tyre-tracks` | float | Tyre track dryness |
| `--snow` | `none`, `verges`, `slush`, `packed` | Snow model |
| `--snow-grain-mm` | float | Snow grain size |
| `--snow-dirt` | `clean`, `light`, `heavy` | Snow impurity |
| `--haze` | `none`, `clear`, `hazy`, `mist`, `fog` | Atmospheric haze |
| `--visibility-m` | float | Visibility distance |
| `--haze-phase` | `effective`, `mixed`, `two-component` | Haze phase function |
| `--haze-height-m` | float | Haze layer height |
| `--global-illuminance-lux` | float | Override horizontal illuminance |
| `--prague-dataset` | path | Prague sky dataset |
| `--prague-visibility-km` | float | Prague visibility |
| `--turbidity` | float (1–10) | Turbidity for Hosek |
| `--sky` | string | Sky model name |
| `--sky-spectrum` | `rgb`, `daylight` | Sky spectral mode |
| `--sun-azimuth` | float | Sun azimuth |

### E01-REQ-09 note on garage

The `snow` flag is **not valid for the garage family** because garage
scenes are **indoor** environments with no exterior sky or weather
models. The catalog tool must reject `snow:` in a garage entry with
a per-family error.

## Family: tunnel

Builder: `tools/build_tunnel_scene.py`

| Flag | Valid values | Description |
| --- | --- | --- |
| `--view` | `outside_in`, `inside_out`, `both` | Camera view |
| `--sun-elevation` | float [0–90] | Sun elevation |
| `--sun-azimuth` | float | Sun azimuth |
| `--global-illuminance-lux` | float | Override illuminance |
| `--tunnel-length` | float | Tunnel length (m) |
| `--portal-distance` | float | Portal-to-camera distance (m) |
| `--exit-distance` | float | Exit-to-camera distance (m) |
| `--sky-portal-guide` | float (0–1) | Portal sky guide fraction |
| `--l20` | float | Design luminance (cd/m²) |
| `--k` | float | Threshold-zone ratio |
| `--interior-luminance` | float | Interior luminance (cd/m²) |
| `--zone-profile` | `stepped`, `two-step` | Zone profile |
| `--design-speed-kmh` | float | Design speed (km/h) |
| `--threshold-length` | float | Threshold length (m) |
| `--transition-lengths` | string | Transition step lengths |
| `--exit-lengths` | string | Exit step lengths |
| `--spacing-threshold` | float | Threshold luminaire spacing (m) |
| `--spacing-transition` | float | Transition spacing (m) |
| `--spacing-interior` | float | Interior spacing (m) |
| `--spacing-exit` | float | Exit spacing (m) |
| `--lamp` | `led_4000k`, `hps` | Lamp type |
| `--luminaire-solve` | `interreflection`, `direct` | Luminaire solve method |
| `--target` / `--no-target` | flag | Place target cars |
| `--camera` | `perspective`, `pinhole`, `thinlens`, `realistic` | Camera |
| `--focus-distance` | float (>0) | Focus distance |
| `--seed` | int | Seed |
| `--proxy-cars` | flag | Box proxies |
| `--out-dir` | path | Output directory |
| `--exposure-s` | float | Integration time |
| `--rolling-line-time-s` | float | Rolling shutter |
| `--film` | `spectral`, `rgb` | Film type |
| `--xres`, `--yres` | int (>0) | Film resolution |
| `--pixelsamples` | int (>0) | Samples per pixel |
| `--maxdepth` | int (>0) | Max depth |
| `--regularize` | flag | Path regularization |
| `--lensfile` | string | Lens file |
| `--aperture-diameter-mm` | float | Aperture diameter |
| `--film-diagonal-mm` | float | Film diagonal |
| `--fov` | float (>0) | FOV degrees |
| `--thinlens-lens-radius` | float | Lens radius |
| `--cam-height` | float | Camera height |
| `--cam-lane` | int | Ego lane |
| `--cam-pitch` | float | Camera pitch |
| `--guiding` | flag | Path guiding |
| `--road-reflection` | `lambertian`, `rtable` | Road reflection |
| `--road-rtable` | string | R-table CSV/name |
| `--sampler-seed` | int | Sampler seed |
| `--haze` | `none`, `clear`, `hazy`, `mist`, `fog` | Atmospheric haze |
| `--visibility-m` | float | Visibility distance |
| `--haze-phase` | `effective`, `mixed`, `two-component` | Haze phase |
| `--haze-height-m` | float | Haze height |
| `--global-illuminance-lux` | float | Override illuminance |
| `--prague-dataset` | path | Prague sky dataset |
| `--prague-visibility-km` | float | Prague visibility |
| `--turbidity` | float (1–10) | Turbidity |
| `--sky` | string | Sky model |
| `--sky-spectrum` | `rgb`, `daylight` | Sky spectrum |
| `--sun-azimuth` | float | Sun azimuth |
| `--camera` | — | See above |
| `--exposure-s` | float | Integration time |
| `--headlamps` | `auto`, `mixed`, `led`, `halogen`, `off` | Headlamp model |
| `--tail-lamps` | `detailed`, `simple` | Taillamp model |
| `--brake-lamps` | `none`, `lead`, `all` | Brake lights |
| `--indicators` | `none`, `lead`, `all` | Turn indicators |
| `--indicator-side` | `left`, `right`, `hazard` | Indicator side |
| `--reversing-lamps` | `none`, `lead`, `all` | Reversing lamps |
| `--rear-lamp-beam` | `shaped`, `lambertian` | Rear lamp beam |

## Document / code consistency

Per **E01-REQ-11**, the test suite at
`tests/test_scene_catalog_validation.py::test_req11_document_matches_code`
verifies that every flag family declared here exists in the code's
per-family validation lists.  If a flag is removed from the document,
the test fails at `venv/bin/python -m pytest tests/test_scene_catalog_validation.py`.

## Per-family flag validation (E01-REQ-09)

The catalog tool maintains a per-family set of **allowed top-level flags**
in the builder's `--help` output.  When processing a catalog, it checks
that every flag in an entry's `args` list appears in that family's
allowed set.  A flag not in the allowed set causes a non-zero exit naming
the scene and the disallowed flag.

The catalog tool itself uses a **per-family flag blacklist** (flags known
to be disallowed) as a fast-fail proxy for the full --help list.  If a
blacklisted flag appears, the tool rejects it.  This approach keeps the
tool testable without parsing each builder's `--help` at runtime.
