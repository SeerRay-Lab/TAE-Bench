# Known issues

Notes on running and scoring the benchmark; during evaluation, handle the cases below as described here.

## The evaluation rules themselves (report separately)

- **32000-token limit per reply**: opencode sets a 32000-token limit on a single reply (reasoning counted). A run that hits the limit without submitting an answer is recorded as a failure, and the results table reports each model's truncation count separately. The rate at which models hit it varies widely.
- **Budgets are invisible to the model**: the per-task step and time budgets are not told to the model; time is wall-clock, including provider latency and rate-limit retries. Report separately the runs where "time ran out but steps did not".
- **Reasoning effort uses provider defaults**: opencode does not send `reasoning_effort`, so all models run with the provider's default setting.
- **Token accounting differs by provider**: for some providers, completion tokens exclude reasoning tokens, and local vLLM does not return reasoning tokens; opencode does no context compaction, so the context of long tasks can reach hundreds of thousands of tokens.
- **Number of tools**: protocol version 4 does not provide web_search and image_search. Tasks that need network access have 29 tools, and local tasks have 27; for network tasks, web access first consults the recorded cache in `release_assets/net_cache/`, and requests that hit it are reproducible; for fully offline operation, set `TEB_NET_MODE=replay`.

## Scoring

- **Some verifiers are sensitive to machine load**: scoring for tasks such as `adapted/tbs_traffic_flux_inversion` actually runs the program the model submitted, and when the machine is busy it may be judged wrong because of wall-clock truncation. Official scoring should be done when the machine is idle, one run at a time; the `checker_serial` and `heavy` lanes in `utils/run_parallel_lanes.yaml` exist for this purpose.
- **The verifier process limit of `adapted/tbs_baseline_free_localization`, `tbs_guided_wave_localization`, `tbs_virtual_baseline_localizat`, and `tbs_genomic_model_ranking` is counted across the whole host**: the verifiers of these tasks use the same uid and set `RLIMIT_NPROC=4`, so under concurrent scoring exec reports EAGAIN and honest submissions lose points. These tasks must be scored serially on the same machine (the launcher's `checker_serial` already does this).
- **The text parser of `adapted/hle_knights_swap_solvable` can give false negatives**: the parser already handles three kinds of phrasing: answers whose first paragraph already names all the options, retractions of the "the answer above is wrong" kind, and answers that give the opposite conclusion after the first paragraph. When an answer contains the correct set but is phrased in a more unusual way, it may still be scored 0. Before reporting scores, list such runs and review them manually.
- **The upstream verifier of `adapted/tb4_ontology_kg_querying` checks only vocabulary**: for newly added triples it only checks whether the predicates and classes are in the ontology or source-data vocabulary, not whether the source data supports them. Adding this check requires a reference `unified.ttl` first and a change to the upstream verifier.
- **Scoring of `adapted/tbs_traffic_flux_inversion` can be very slow**: each time, the checker runs the upstream verifier for up to 1920 seconds, and one scoring may run several rounds. `utils/score_official.py` uses `--eval-timeout` (4 hours recommended) to limit the duration of a single scoring.

## Efficiency metric (effective interaction rate, EIR)

- **Unavailable EIR**: when a labeling rule cannot finish, the run has no EIR and does not enter the EIR average.
- **Text-only OCR**: OCR output can satisfy text evidence nodes, but it does not satisfy a node that requires viewing an image.

## Environment

- **Speech transcription is slow on CPU**: the `asr` tool runs Whisper on CPU on machines without a GPU, and each tool replica handles only one request at a time. The launcher's `asr` lane makes each replica run only one audio task at a time. Tool calls return as a stream and send progress at intervals, so opencode does not abort them for exceeding 300 seconds.
- **Task containers have no external network**: the environment of `adapted/tbs_neo_orbit_determination` pins astropy's IERS data; once it passes its validity period, the Python process first tries to download it, waits 30–85 seconds, and falls back to local data. Accuracy is unaffected, but the waits may add up to a command timeout.
- **Model-service limits on image size**: `zoom` crops by the region the model gives and does not limit the aspect ratio. Some model services reject images with an aspect ratio ≥ 200 (Qwen-VL series) or with a side shorter than 14 pixels (Volcano Engine), and the whole request returns 400. Such runs are rejections by the provider, are not counted in the results, and should be rerun.
- **Empty assistant messages left after a provider reply stalls**: some providers (Moonshot) reject conversations that contain an empty assistant message. Such runs are not counted in the results and should be rerun.
