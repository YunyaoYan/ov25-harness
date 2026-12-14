# Task-aware offline plugin

Use this plugin to answer a question about an uploaded recording. It runs inside the
existing subtask API. It adds no endpoint, service or background watcher.

## Enable it

In a copy of `configs/ov25.toml`, change the existing factory and keep the text planner
off for a first run.

```toml
[subtask]
factory = "ov25_harness.offline:factory"

[rewrite]
enabled = false
```

Use the real OpenAI-compatible chat backend. Set `[chat]` URL, model,
`context_tokens` and `encoder_tokens` to match that server. The video backend must
accept OV2.5 video data URLs, `media_io_kwargs.video` and `mm_processor_kwargs`.
Keep FFmpeg and FFprobe available as configured in `[media]`.
Run `ov25-harness serve --config path/to/settings.toml` and check the `subtask` field
in `GET /healthz`. Use the usual offline recording upload and question calls.
Set `factory = ""` to return to direct answers. The fake backend always uses direct answers.

## What reaches the model

| Request | Visual input and prompt |
| --- | --- |
| Ordinary QA, counting, OCR or comparison | The visible video and normally the original question, including answer choices. Explicit ranges and an earlier playback cursor restrict the supplied clip. A current-view request uses up to the preceding four seconds. |
| Full-video temporal grounding (TG) | One video call with the original time question, units and requested output. No duration suffix. The sampling plan is returned in `tg_sampling`. |
| Two specified endpoint boxes (SG) | Decode the nearest visible source frames. A recognized start/end box schema gets one request per endpoint and local assembly. Other formats can use both images together. |
| Point or box | Match the requested output, add the relevant coordinate contract and validate the result. Multi-point requests can return a list. Explicit enumeration can add one-point-per-instance guidance. |

Example for a single point

```text
Point to the blue cup.
Return [x,y] as a JSON array in 0-1000 units.
```

The plugin also accepts a single image from an in-process caller via a one-element
`OfflineRequest.frames` with no recording. This does not add a still-image upload to the public API.
Recordings use visual input only. Returned fields such as `selection_route`,
`source_frame_indices`, `source_window_s` and `tg_sampling` depend on the selected path.
A planned frame count or resolution is a request to the server, not a measurement of its decoder.

### Still-image bounding boxes

For a single supplied image, try `Box the cup.` or `Box the cup and the plate.`
Read `result.fields["grounding_matches"]` on a successful labeled request. Each entry has
a `label` and a `bbox_2d` in left, top, right, bottom order. Multiply horizontal values
by image width / 1000 and vertical values by image height / 1000. Reject zero-area
boxes and draw nothing for an empty list. Check the status before using the fields.

A valid nonempty detection takes one vision call. If a rule-selected labeled box
response is empty or malformed, the plugin checks visibility on the same image.
Only a clear positive answer permits one more localization with a serialization
example. A negative answer produces an empty result. Uncertain verification or a
failed retry preserves the first result. The optional `box_recovery` field records
`absent`, `empty` or `relocalized`. These calls share the original turn deadline
and vision concurrency limit. Points, explicit coordinate arrays and endpoint
requests keep their own output contracts.

## Sampling and text planning

Adaptive sampling chooses a target rate by duration (4 fps through 30 s, 2 fps through
120 s, then 1 fps for ordinary video) and fits an even frame count and a 48-pixel grid
to the source and token limits. The processor samples uniformly by default.
Very short inputs, motion cues, capacity retries for QA and explicit windows can change
the count. See [configuration](configuration.md#offline) for overrides.

To use a compatible text planner such as DeepSeek, set the existing `[rewrite]`
section's `enabled = true`, full chat-completions URL, model, timeout and optionally
`api_key_env`. Only enable a planner trusted to receive question text, relevant dialogue,
timing metadata and, for coordinate formatting, structured visual results. It receives
no media. Rules handle clear requests first. The planner may resolve a reference, select
a scope, disambiguate a point count or propose an observation instruction. Returned
coordinate arrays are checked against local conversion. On planner failure the plugin
uses local decisions where possible. An unresolved viewing restriction can still require
clarification. Keeping the planner disabled does not disable sampling or coordinate rules.

## Test without model credentials

```sh
python -m unittest discover -s tests/offline -t .
```

The factory tests use a mock HTTP transport, including one test that creates and decodes
a temporary MP4 when the media tools are installed.
