# Lane 01: ingest

Turn a user input into a normalized job: metadata, an audio file, and a decision about
whether speech recognition is needed at all.

## Inputs

A local file path.

## Outputs

`probe.json` with container, duration, stream table, and start offsets.
`audio.wav`, 16 kHz mono signed 16-bit.
Optionally `source.srt` when an embedded track is used.

## Design notes

`ffprobe -show_streams -show_format` provides `format.start_time` and each stream's
`start_time`. MP4 edit lists and remuxed TS sources routinely present the first frame at
a nonzero time, so the offset is recorded once and applied to every cue at write time.

Embedded subtitle tracks are preferred over recognition when the track is text-based
(SRT, ASS, mov_text, webvtt), has a language tag matching the requested source, and has
more than a handful of cues. Image-based tracks (PGS, VobSub) are not a text source: they
are listed, marked unusable, and their presence tells lane 10 where on the picture the
caption band sits.

A track's language string is compared against the requested source through the language
registry's alias map (lane 11), never by string equality: containers write ISO 639-2
(`kor`, `chi`, `zho`), and BCP 47 does not contain those strings when a two letter form
exists.

Audio extraction is `ffmpeg -vn -ac 1 -ar 16000`. No trimming, no loudnorm, no VAD. Any
pre-ASR silence removal destroys the mapping back to the original timeline.

Local files only. URL input is out of scope, so nothing in this lane touches the network
and a job can always be reproduced from the file on disk.

## Acceptance assertions

- IN1.1 `probe.json` reports container name, duration in ms, every stream's codec type,
  and both `format.start_time` and audio `start_time` in ms.
- IN1.2 Text subtitle tracks are listed with index, codec, and language tag; image
  tracks are listed and marked unusable.
- IN1.3 When a usable embedded track matches the requested source language, the job
  takes the skip-recognition path and `source.srt` exists.
- IN1.4 `audio.wav` is 16 kHz, mono, s16le, and its duration is within 50 ms of the
  source audio stream duration.
- IN1.5 The recorded start offset is present in `probe.json` and is applied to every
  cue at write time; a fixture with a 400 ms offset produces cues shifted by 400 ms.
- IN1.6 Unreadable or DRM-protected files fail with a message naming the file and the
  ffprobe error, not a traceback.
- IN1.7 A file with no audio stream fails with a message saying so, before any
  recognition is attempted.
