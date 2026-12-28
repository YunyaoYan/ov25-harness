# OV2.5 codec recording QA

Use this plugin for questions about an uploaded recording. It sends the visible video file to the
OV2.5 processor with `video_backend="codec"`. The processor builds canvases, source patch positions
and timestamped text. A generic OpenAI video endpoint can decode the video to RGB frames before the
processor sees it. Setting its frame count to the canvas count would lose the codec positions.

## Enable

1. Keep a **trusted local** OV2.5 Instruct release directory with its processor, modeling code,
   tokenizer and weights. The worker executes the checkpoint's Python code with
   `trust_remote_code=True` and loads local files only.
2. Use a Python 3.11 worker environment with PyTorch, torchvision, Accelerate, the release's
   Transformers version (5.7 series) and the matching Linux `codec-video-prep` wheel (tested with
   0.3.1). Run `codec-video-prep-doctor` there. For partial playback use ffmpeg with libx264.
3. Set `[codec] model_path` in [the example](../configs/ov25-codec.toml). Set `python` to the
   worker interpreter if it differs from the service interpreter. The example enables the
   30-to-60-minute tier with larger upload and timeout limits. The ordinary service defaults
   still allow up to 1,800 seconds and 128 MiB. All uploads retain the 108,000 source frame limit.
4. Start `ov25-harness serve --config configs/ov25-codec.toml`. Open an
   [offline session](api.md#offline-recordings) and upload the recording as usual.

Each harness process starts one worker on demand. It loads a separate model with automatic device
placement and serializes codec jobs. Restrict visible devices to those reserved for this worker and
allow for model weights, activations and KV cache. The worker splits vision work at 32,768 raw
patches where the model supports it. A cancelled or timed-out active turn stops the worker and its
decoders. A subsequent question starts a fresh worker. The uploaded recording is retained for the
session, while each turn's codec files are temporary. Live questions use the usual direct path.

## Defaults and overrides

TC is the target number of canvases. MP is the pixel budget per canvas. The effective duration is
the visible frame count divided by the recording's frame rate. With `t` set, only frames with
presentation times at or before `t` reach the processor. The upper bound in each row is inclusive.

| Visible duration | 2B or 4B TC / MP | 9B TC / MP | Reader segments |
| --- | --- | --- | --- |
| Through 30 s | 64 / 313600 | 128 / 313600 | 4 |
| Over 30 s through 120 s | 256 / 313600 | 256 / 313600 | 4 |
| Over 120 s through 1800 s | 512 / 313600 | 512 / 313600 | 4 |
| Over 1800 s | 1024 / 156800 | 768 / 235200 | 8 |

The TC and MP profiles come from paired offline QA comparisons without subtitles. On the 4B questions with
both results available across Video-MME, LongVideoBench, LVBench, VideoEval-Pro and MLVU, the
mapping matched 6,183 of 8,791 answers against 6,155 for fixed TC512 / MP313600. This is an in-sample
replay. The short TC64 comparison covers only 12 Video-MME videos. No benchmark ID is used at runtime.

Omit `codec` in the text request for automatic selection. To pin individual fields for one question,
send for example the following body to `POST /v1/sessions/{sid}/text`.

```json
{"text":"What happens at the end?", "codec":{"tc":256,"mp":156800,"parallel_segments":2}}
```

Each supplied field takes precedence over the corresponding `[codec]` setting, which takes
precedence over the table. The same options are available in both places.

| Option | Default | Allowed |
| --- | --- | --- |
| `tc` or `target_canvas` | From duration | 2 to 1024 |
| `mp` or `max_pixels` | From duration | 2304 to 400000 |
| `num_sampled_frames` | 8 times the resolved TC | 2 to 8192 |
| `allocation_power` | 1.0 | 0 to 4, with 0 for equal P allocation |
| `parallel_segments` | From visible duration | Integer 0 to 32. Use 0 or 1 for serial decoding |

The reader divides the requested frames across CPU processes with one decoder thread per
segment. Each process decodes its segment sequentially. Pinning TC or MP leaves the default
segment count tied to visible duration. This setting is independent of P-window grouping.
For a serial turn with automatic TC and MP, send `"codec":{"parallel_segments":0}`.
On hosts with limited CPU cores or RAM, account for the extra processes, pixel buffers and
bitcost arrays. The Linux worker uses a fork server so decoders do not inherit the loaded GPU model.

The adaptive P-window recipe uses uniform-count sampling, 16-pixel patches, 3x3 blocks,
start anchors and 0 to 7 P windows per segment. A request cannot set a path, interpreter or
resource limit. Invalid overrides, including overrides on live or non-codec sessions, return 422.

## Token limits and result rows

`[codec] model_size` accepts `"2b"`, `"4b"` or `"9b"` and defaults to the size in the model
directory name. The worker checks the actual grid and patch positions against the visual
placeholders. It accounts for the complete tokenized prompt, including timestamps, plus 1024 output
tokens, against the smaller of `[codec] context_tokens` (default 102400) and the model context.
Set `[codec] encoder_tokens` only to impose a separate cap on merged visual tokens. The legacy
`[chat] encoder_tokens = 11552` was a profiled budget for an HTTP inference server. Its value
depends on that server's model and launch parameters and does not apply to the local worker.

The result has `task="offline_codec"`, `backend="ov25_codec"` and a `codec` object with duration,
model size, resolved `tc`, `mp`, sample count, allocation power and `parallel_segments`.
The last field records the configured segment count. The reader can use fewer processes for
small samples or log a warning and retry serially on a segment seek failure. After processing it also reports
`canvases` (after padding removal), `visual_tokens` and `input_tokens`. On a budget failure the
status is `codec_over_budget` with `budget`, `required` and `limit` under `codec`. The turn ends
before generation and the selected settings are preserved. A prefix with fewer than two frames
returns `insufficient_evidence`.
