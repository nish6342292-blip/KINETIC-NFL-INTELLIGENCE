# Data contract

KINET!C does not redistribute NFL tracking or player-outcome datasets. Bring a dataset that you are permitted to use and document its provenance, license, season coverage and unit of observation.

## Model Studio input

Upload a CSV with:

- A numeric outcome column (for example, a separation metric).
- A chronological column (for example, season, week, game date or event date).
- One or more predictor columns (numeric or categorical).
- Optional player/game/play identifiers for auditing and grouping.

The target and chronological columns are always excluded from predictors. Evaluation uses an ordered, future-only temporal holdout. It is not a substitute for grouped, nested, or external-season validation when those are required by the research design.

## Tracking feature pipeline

src/features.py expects player_id, x, and y; it also respects game_id, play_id and frame when present. Coordinates are assumed to be yards and the sampling rate is supplied as fps.

src/data_io.py recognizes common aliases including nflId, nfl_id, gsis_id, frameId, frame_id, gameId and playId.

## Integrity requirements

- Keep source files, URLs, license terms and retrieval dates with each experiment.
- Never label generated demo rows as observed NFL data.
- Never infer causality from predictive association.
- Do not use post-outcome variables as predictors.
- Check repeated players, games, seasons and route families for leakage.
- Report sample sizes, missingness, holdout definition and uncertainty with every result.
