# VLC SubSync — Design

Automatically re-times the **currently selected subtitle track** to the **currently
selected audio track** in VLC, fixing both constant delays and progressive drift
(e.g. 23.976↔25 fps or 29.97↔23.976 fps conversions, ad-break cuts) with zero user
input.

## Why this architecture

* VLC 3.x scripting is Lua only; Lua cannot run Whisper. Heavy lifting happens in a
  Python helper (`vlcsubsync`) that uses **faster-whisper** (CTranslate2) and **PyAV**
  (bundles FFmpeg libs, so no system ffmpeg is needed).
* Spawning processes from VLC Lua is unreliable: `os.execute` flashes a console window
  on Windows, blocks the interface, and is denied entirely for sandboxed VLC
  (snap/flatpak). So the Lua side and Python side talk through a **file-based job
  queue** in VLC's user-data dir. The helper is a small per-user **daemon** that
  **starts with VLC and exits ~15 s after it** (never at login): a systemd path unit
  or a launchd agent starts it when VLC writes its `intf_state`; on Windows and on
  Linux without systemd the Lua intf launches it itself. See "Lifecycle".
* Fully automatic mode needs a **Lua interface script** (`lua/intf/subsync.lua`,
  enabled via `vlcrc`: `extraintf=luaintf`, `lua-intf=subsync`), because VLC
  extensions must be activated manually each session. A companion **extension**
  (`lua/extensions/subsync_ext.lua`, View menu) provides "Sync now", "Sync now
  (exhaustive)", auto on/off and status.

```
VLC ── intf/subsync.lua ──writes──► <q>/requests/<id>.req
   ▲                                     │
   │ add_subtitle(out)            vlc-subsync serve (daemon)
   │                                     │ decode audio (PyAV) → VAD → sample windows
   └──reads── <q>/jobs/<id>.status ◄─────┘ → Whisper words → anchors → piecewise fit
                <q>/out/<id>.srt               → write retimed subtitles
```

`<q>` (the *queue dir*) = `vlc.config.userdatadir() .. "/subsync"`, i.e.
| platform | queue dir |
|---|---|
| Linux native | `~/.local/share/vlc/subsync` |
| Linux snap | `~/snap/vlc/current/.local/share/vlc/subsync` |
| Linux flatpak | `~/.var/app/org.videolan.VLC/data/vlc/subsync` |
| macOS | `~/Library/Application Support/org.videolan.vlc/subsync` |
| Windows | `%APPDATA%\vlc\subsync` |

The daemon watches **every one of these that exists** (plus any given with
`--queue-dir`). Installer creates them (with `requests/`, `jobs/`, `out/`).

## Repository layout

```
pyproject.toml                 # package "vlc-subsync", module "vlcsubsync", hatchling
src/vlcsubsync/
  __init__.py                  # __version__
  cli.py                       # argparse entry: sync | serve | setup | uninstall | doctor | download-models
  config.py                    # Config dataclass, load/save (TOML-ish key=value in <config dir>/config.ini)
  media.py                     # PyAV: probe streams, decode audio track → 16k mono float32, extract embedded text subs
  subtitles.py                 # load/save via pysubs2; sidecar discovery; language guess
  openfiles.py                 # which subtitle files a running VLC has open (external tracks)
  transcribe.py                # faster-whisper wrapper (Transcriber protocol) + model mgmt
  vad.py                       # speech-activity (faster-whisper's silero VAD) → speech mask / segments
  align.py                     # anchors from words↔cues, robust piecewise-linear fit, VAD fallback
  sync.py                      # orchestration: sync_subtitles(...) -> SyncResult
  protocol.py                  # key=value file format, request/status dataclasses, atomic writes
  daemon.py                    # queue watcher, heartbeat, job runner, result cache
  lifecycle.py                 # idle exit (VLC gone), model unloading, process priority
  setup_vlc.py                 # install/uninstall Lua scripts, vlcrc edits, start-with-VLC, dirs
  lua/intf/subsync.lua         # shipped as package data, copied into VLC by `setup`
  lua/extensions/subsync_ext.lua
tests/                         # pytest; tests/lua/ runs Lua via `lupa` with a mocked `vlc` module
tests/fixtures/                # small generated media + ground-truth subs (committed)
scripts/                       # fixture generation, dev helpers
install.sh  install.ps1  install.cmd   # one-liners: get uv → uv tool install → vlc-subsync setup
.github/workflows/             # ci.yml (lint, unit, lua, integration), release.yml
```

## Contracts

### Python API (core ↔ daemon)

```python
# vlcsubsync/sync.py
@dataclass
class SubtitleSource:
    kind: Literal["embedded", "external"]
    index: int | None = None      # ordinal among the container's subtitle streams (0-based), for embedded
    path: str | None = None       # for external

@dataclass
class SyncResult:
    output_path: str
    method: str                   # "whisper" | "vad" | "none"
    offset: float                 # seconds, at t=0 (new = old*scale + offset for the dominant segment)
    scale: float                  # drift factor of the dominant segment (1.0 = no drift)
    segments: int                 # number of piecewise segments
    confidence: float             # 0..1
    anchors: int
    applied: bool                 # False if confidence too low → output == original timing
    message: str                  # human summary, e.g. "offset +2.35s, drift +4.1%"

def sync_subtitles(media_path: str, audio_index: int, subtitle: SubtitleSource,
                   output_path: str, config: Config,
                   progress: Callable[[float, str], None] = lambda p, m: None,
                   transcriber: Transcriber | None = None) -> SyncResult
```
`audio_index` = ordinal among the container's **audio** streams (0-based), which is
the order VLC lists them. External subs: if VLC's sub ordinal ≥ number of embedded
sub streams, the track is external track `k = ordinal - n_embedded`. VLC 3 lists the
external tracks in four groups (`LoadSlaves` in src/input/input.c, checked with VLC
3.0.20): the files given when the video opened (`--sub-file`, the Open dialog's "Use a
subtitle file", the `input-slave` option, and every file added during an earlier play
of the same playlist item, our synced copies too, because VLC keeps them on the item),
then the sidecars it found itself, then the tracks without a file (an MKV's attached
`application/x-srt` subtitles, and the closed captions VLC finds in the video as it
decodes the first frames), then the files added during this play (Subtitle → Add
Subtitle File, drag and drop, VLSub's "Download and load") in the order they were
added. Each file is one track, except a VobSub `.idx`: one per `id:` line (language)
it lists, together (an `.idx` whose `.sub` VLC can't open, as VLC spells the name, is
read another way: not counted on). (VLC 3 also silently drops a `--sub-file` whose
URI doesn't sort before every sidecar it found, and drops a file given at startup
only if its URI is the same as a sidecar's: a `Subs/` file added during an earlier
play is loaded again as a sidecar, `…/./Subs/…`.) VLC 3's Lua API can't tell which file
a track came from (no slave URI, the label has at most a language, the `sub-file`
variable only holds the startup file), so the intf sends `sub_count` (the subtitle
tracks it lists) and `sub_added` (how many of them showed up after the input reached
`PLAYING_S`; empty when unknown: the input was already open at the intf's first tick
and had played 5 s past its `start-time` (the intf started after the video; VLC starts
its interfaces before it plays anything, so any later input is at most a tick old, and
a resume point says nothing), or `vlc.var.create` is missing, which the intf uses to
mark each input object so it notices the same item playing again), both without our
synced tracks and closed captions, and `sub_cc`, the closed-caption tracks it left out
(VLC names a track's info category `Stream <id>` and gives its codec as `… (c608)` or
`(c708)`; empty when VLC's info can't be read, and then they are counted): VLC makes
them from the video as it decodes it, sometimes after the intf saw the input open, and
there is no file to sync (selecting one syncs nothing). It also sends VLC's subtitle autodetection settings for the input
(`sub_autodetect`, `sub_fuzzy`, `sub_paths` from `sub-autodetect-file`,
`sub-autodetect-fuzzy` and `sub-autodetect-path`, which VLC creates on every input),
VLC's `LC_COLLATE` locale (`sub_collate`, `os.setlocale(nil, "collate")`) and the
input's `sub-file` variable (`sub_file`: the `--sub-file` or the Open dialog's subtitle
file, which VLC applies as an option of the playlist item; empty for none), read once
per input object; the extension sends them too. The intf also keeps, for each playlist
item (`vlc.playlist.current()`), what each play added: `sub_earlier` is how many tracks
VLC may load as this play opens from the earlier plays (the tracks they added, our
synced copies, plus the `input-slave` option's files) and `sub_earlier_min` how many it
surely does (our synced copies of earlier plays that still exist); both empty when
unknown (no playlist id, or the intf can't tell plays apart or started after VLC
played). Then `daemon.resolve_source`:
1. works out the sidecars VLC loaded by itself and their order with a copy of VLC 3's
   rules (`sidecars.VlcSidecars`, port of `subtitles_Detect` in src/input/subtitles.c
   and the two sorts in `LoadSlaves`): the media dir, then each `sub-autodetect-path`
   dir (default `./Subtitles, ./subtitles, ./Subs, ./subs`, Windows `.\subtitles,
   .\subs`), files with VLC's subtitle extensions that aren't hidden, priority 4 for
   the video's name, 3 for a name that starts with it, 2 for one that contains it, 1
   for any other (names compared as VLC's `strcpy_trim` gives them), kept if at least
   `sub-autodetect-fuzzy` (default 3); a `.sub` with an `.idx` of the same name and a
   `.cdg` below priority 4 are dropped. VLC then sorts them by URI (`slave_strcmp`),
   with the `--sub-file` (priority 5) in front of them before the sort, and deletes
   every item with the `--sub-file`'s URI from the second one on: the sidecar copy of
   the `--sub-file` if it sorted first, else the `--sub-file` itself (on glibc and
   macOS nothing matches after that, since freeing it overwrites the URI it compares
   with; on Windows both may happen). It then appends the files added during an
   earlier play and sorts again by priority (`SlaveCompare`). Both sorts are C `qsort`,
   which is not stable: Windows' msvcrt swaps equal items (`Movie.en.srt` and
   `Movie.es.srt` load as es, en), Apple's uses insertion sort up to 7 items, glibc a
   merge sort, and a dropped file stays in the first sort as an item equal to every
   other. So SubSync calls this machine's own `qsort` through ctypes with the same
   comparators (`VlcSidecars.lists`). VLC for Linux compares URIs with `strcoll` in its
   locale; VLC for Windows and macOS (cross-compiled, built without `HAVE_STRCOLL`)
   compares bytes. Where SubSync can't redo the sort (no `qsort`, a locale it can't
   load), the order isn't certain and a sidecar is picked only where every possible
   order agrees. The files added during an earlier play can't be seen, so VLC's counts
   say how many there are. Without `sub_file` (an older intf) the `--sub-file` may be
   any sidecar or another file at any rank: every case is tried, and a file is picked
   only if all the lists agree. `scripts/vlc_order_probe.py` (workflow "VLC subtitle
   order": on pull requests that change the copy and monthly, with real VLC on Linux,
   macOS and Windows) checks the copy against VLC's own log. Without the settings (an
   older intf) the defaults are used, with the helper's own locale and "C"; on Linux
   the order then counts as certain only where the names' priorities alone decide it.
   With VLC's settings and `sub_file` known, when VLC lists one external track, none
   was added later and the rules find one file, it picks that file
   (`subtitles.find_sidecars` and the CLI use the same rules, the CLI in its own
   locale);
2. otherwise asks the OS which subtitle files (any of VLC's subtitle extensions) the
   VLC process playing the video has open (`openfiles.subtitles_open_in_vlc`): VLC
   keeps every subtitle file it loaded open while the video plays. Linux reads
   `/proc/<pid>/fd` of processes named `vlc` (snap/Flatpak too), macOS runs `lsof -c
   VLC`, Windows asks the Restart Manager about each subtitle file near the video
   (`subtitles.subtitle_files_near`: the media dir, `Subs/`-style dirs and
   `Subs/<video name>/`, any name), so there a file added from another folder is not
   found. On Linux an fd of a file that was replaced since VLC opened it (saved again
   through a rename, `… (deleted)`) counts as that path if it exists again. Our synced
   copies (`<q>/out/`) don't count, and a VobSub `.idx`/`.sub` pair is one file. The
   sidecars among the open files are VLC's sidecar group (in VLC's order); the other
   files were given at startup or added since, and every one of those VLC has open
   must be one or the other: VLC's tracks at the start beyond the sidecars are files
   given at startup or tracks without a file, and every split the counts allow is
   tried. Counted in tracks, the files given at startup are at most `sub_earlier`
   (plus the other languages of an open `.idx` not near the video: the intf counts the
   `input-slave` option's files) and, where the OS lists every file VLC has open, at
   most the other files, our synced copies and the sidecars it has open; at least our
   synced copies (`sub_earlier_min`) plus the other files not added during this play.
   Tracks without a file are at most the video's attached subtitles
   (`media.probe(...).attached_srt`) when the intf left closed captions out, else not
   bounded. With VLC's settings known, each open sidecar is also tried as one saved and
   added after the video opened (VLSub, drag and drop), and a file is picked only if
   every list agrees. A file VLC has open that its rules would load but
   the copy didn't find means the copy is wrong for this VLC (another version, a
   playlist item's own options): the job then fails instead of guessing (logged as a
   warning). A file the rules find that VLC hasn't open may have been saved there
   after the video opened (VLC never sorted it) or failed to load (VLC did): the lists
   with and without each such file must agree (up to 6 of them; more make the order
   unsure). Without the count of tracks added since the video opened (the extension's
   Sync now, an intf that started after the video) a sidecar added by hand can't be
   told from one VLC found, so a sidecar is picked only if it is the only one VLC has
   open and the only file VLC lists. If the OS can't tell (no VLC with the video open, `lsof` missing, an error),
   a request from VLC only gets the sidecar rule (`k` within the sidecars), and with
   VLC's settings known only if VLC listed as many files at the start as there are
   now and no list lost a sidecar or the `--sub-file` (VLC deleting a `--sub-file`
   and maybe its copy, which leaves room for a file saved since); the CLI also takes the one subtitle file near
   the video beyond the sidecars (its own numbering, see README);
3. picks a file outside the sidecars only where the counts place it for certain
   (`daemon._track_in_list`, `daemon._external_track_file` for `find_sidecars`): it is
   the only subtitle file VLC has open and VLC lists one external track; or VLC lists
   one track added later, every track listed at the start is a sidecar or without a
   file, and it is the only other file (or the sidecar saved since); or it is the only
   other file and the one file given at startup (it comes first: track `k = 0`, the
   sidecars follow). Our synced copies of earlier plays and tracks without a file are
   never picked. A request without the counts (an older intf) gets only the sidecar
   rule and the only open file, since VLC lists files given at startup before the
   sidecars; the CLI numbers the one other file after the sidecars
   (`assume_sidecars_first`). Without VLC's settings, files VLC may have loaded by
   itself with other settings (`sidecars.may_be_autoloaded`: in the media dir or a
   `Subs/`/`Subtitles/` dir, name containing the video's as VLC compares names; VLC
   sorts them among its sidecars) make it fall back to the sidecar rule. Otherwise
   the job fails with "Can't tell which file subtitle track N is" or, without other
   files, "Can't find the file of subtitle track N". The error says to name the wanted
   file like the video, keep it next to it and reopen the video (and, for a request
   without VLC's settings, to restart VLC first if SubSync was updated since it started:
   the old intf is still running), then names the possible files last, so the advice
   survives the status's 240-character limit. On the command line it says to use
   `--sub-file` instead, and a number past every file is "Subtitle track N not found".

### File protocol (Lua ↔ daemon) — all files UTF-8 `key=value` lines

Writers always write `<name>.tmp` then `os.rename` (atomic). Readers ignore unknown keys.
Values are single-line (newlines replaced by spaces).

`<q>/requests/<id>.req` (Lua → daemon). `id` = `[0-9A-Za-z_-]+`, Lua uses `os.time()`+counter.
```
version=1
id=1728221234_1
media=/abs/path/to/movie.mkv          # local filesystem path (decoded from file:// URI)
audio_index=1                          # ordinal among audio tracks (0-based)
audio_label=Track 2 - [English]
sub_index=0                            # ordinal among subtitle tracks VLC lists (0-based, our own synced tracks excluded)
sub_label=Track 1 - [English]
sub_count=2                            # subtitle tracks VLC lists (our synced ones excluded), see "External subs"
sub_added=0                            # how many of those showed up after the video opened (empty: unknown)
sub_autodetect=1                       # optional: VLC's sub-autodetect-file (1/0), see "External subs"
sub_fuzzy=3                            # optional: VLC's sub-autodetect-fuzzy
sub_paths=./Subtitles, ./subtitles, ./Subs, ./subs  # optional: VLC's sub-autodetect-path (empty: none)
sub_collate=en_US.UTF-8                # optional: VLC's LC_COLLATE locale
sub_file=                              # optional: VLC's sub-file variable (empty: none)
sub_earlier=1                          # optional: tracks earlier plays of the playlist item may add at the start
sub_earlier_min=1                      # optional: how many of those surely (sent with sub_earlier)
sub_cc=2                               # optional: closed-caption tracks left out of sub_index/sub_count/sub_added
sub_path=                              # optional explicit external subtitle path
force=0                                # 1 = ignore result cache
mode=exhaustive                        # optional: fast|thorough|exhaustive, overrides config
cache_only=1                           # optional: only answer from the result cache
```
`mode` is omitted for the default; unknown values are ignored (config mode used).
`cache_only=1` (the intf's lookup while it waits after a file opens, see "Lua
behaviour") is answered at once when picked up, never queued and never synced: the
cached result's `done` status if it is *applied*, else `state=miss` (no entry, an
unapplied one, cache off, or any error). A helper from before it ignores the key and
syncs as usual.
`<q>/jobs/<id>.status` (daemon → Lua), rewritten on each update:
```
id=...
state=queued|running|done|error|miss  # miss: only for cache_only requests
progress=0.42
message=Transcribing 3/10
output=/abs/path/<q>/out/<id>.srt      # when done
applied=1
method=whisper
offset=2.350
scale=1.0417
confidence=0.93
```
`<q>/heartbeat` (daemon): `time=<unix seconds>\npid=<pid>\nversion=<x.y.z>\ncache=on|off`
(`cache` = `config.ini`'s setting; absent in helpers from before it); refreshed every ≤2 s.
Lua considers the daemon alive if `os.time() - time <= 10`.

`<q>/control` (extension → intf; `cache=on|off` → daemon, see the result cache below): `sync_now=<counter>`, `auto=1|0`, optionally
`sync_now_mode=exhaustive`, and `messages=all|errors` once "Show all messages" was used
(kept by every control write; absent = errors, see "On-screen messages"). intf reacts
when `sync_now` increases; the `sync_now_mode` present in that same write becomes the
request's `mode=` (absent = no `mode` key, i.e. the configured mode). "Sync now
(exhaustive)" in the extension writes it; "Sync subtitles now" does not.
`<q>/intf_state` (intf → extension, display only, except `modes`): `state`, `message`,
`last_result`, `modes` (the `sync_now_mode` values it understands; an intf from before
sync modes lacks it, and the extension then asks for a VLC restart instead of claiming
an exhaustive sync).

`<q>/launcher` (setup → intf), see "Lifecycle":
```
version=1
mode=spawn                             # spawn: intf starts exe; service: systemd/launchd does
exe=C:\Users\me\...\Scripts\pythonw.exe   # absolute (8.3 short form if non-ASCII)
args=-m vlcsubsync.cli serve --no-console  # whitespace-separated arguments (POSIX: `serve`)
```

Daemon housekeeping: delete `.req` once picked up; delete jobs/out older than 7 days.
Result cache key = sha1(media path, size, mtime, audio_index, sub source identity,
model, version, effective mode) → reuse previous output instantly unless `force=1`.
`cache=off` in `config.ini` skips both the lookup and the store (debugging), and
leaves stored results untouched (a forced sync drops no other mode's entry);
`cache=on|off` in `<q>/control` (the extension's "Use cached results" toggle, kept by
every control write) wins over it for jobs from that queue dir.
`vlc-subsync clear-cache` deletes the results dir (`D.clear_results_cache`); so does
the daemon when it finds `<q>/clear_cache` (the extension's "Delete cached results"),
which it removes first (a job running then still stores its result afterwards). A
cache hit whose file vanished meanwhile re-syncs. Housekeeping removes a
`clear_cache.tmp` older than an hour (VLC died mid-write).
Effective mode = the request's `mode=`, else the config's. A lookup tries the
exhaustive key, then thorough, down to the job's own mode: a result of a *more*
thorough mode also answers a later cheaper request for the same file and tracks
(it used at least the same evidence), never the other way round. So after
"Sync now (exhaustive)", reopening the file reuses the exhaustive result.
* Another mode's entry is only used if it was applied (`applied=1`). Example: an
  exhaustive run that lost its windows to CUDA OOM and fell back to VAD with
  `applied=0` must not block a fast sync that might succeed. The job's own mode
  reuses unapplied results as before, so hopeless work is not redone.
* A request for the running job's media and tracks cancels it when the user asked
  for another mode: an explicit different `mode=` ("Sync now (exhaustive)" during a
  fast run), or `force=1` in another mode ("Sync subtitles now" during an exhaustive
  run). Automatic requests (no `mode`, no `force`) wait for it.
* A forced run (`force=1`) stores its result and deletes the other modes' entries
  for the same file and tracks, so the newest forced result wins on the next open.
* The order assumes the mode defaults. Explicit `windows=N` / `verify_windows=N` are
  not part of the key and can make "thorough" sample less than "fast". This is
  accepted: such settings are rare and were never in the key.

### Lua behaviour (intf)
Loop every ~500 ms (`vlc.misc.mwait`); VLC 3 has no `should_die()` — `mwait` raises "Interrupted." when the interface is closing, which ends the loop.
`intf_state` is rewritten at least every 5 s while VLC runs and gets `state=stopped`
when the loop ends; the daemon's idle exit relies on both. With `launcher` `mode=spawn`
the intf starts the helper at startup and whenever the heartbeat is stale (checked
every 2 s), at most once per 60 s and 3 times per session; `mode=service` never
spawns. Without a `launcher` file (set up by an older version) it tries once, when a
job finds no heartbeat, from the usual install paths (non-Windows, non-sandboxed).
Trigger a sync when, for the current input, (a) playback started with a sub track
selected, (b) `spu-es` changed to a non-disabled track that isn't one we added, or
(c) `audio-es` changed while a sub track is selected; debounce 1.5 s; only one job in
flight per input (newer request supersedes).
**Wait after opening.** For 10 s after a file opens (`START_HOLD_US`, wall clock) an
automatic trigger does not transcribe: VLC, or the user, may still be switching to
the tracks they want, and syncing a mismatched audio/subtitle pair wastes minutes.
The trigger sends a quiet `cache_only=1` request instead (once per tracks): a `done`
answer (an applied cached result) is used at once; on `miss` the trigger waits for the
10 s, then sends the normal request (which still gets an unapplied cached result from
the cache). The wait ends early when the user changes the audio or subtitle track:
changes within 2 s (`START_SETTLE_US`) of the first audio track showing up are VLC's
own picks and do not count. "Sync subtitles now" never waits, and a result
remembered from earlier in the session is applied at once as before. `intf_state`
says `state=waiting` meanwhile. Track ordinals come from
`vlc.var.get_list(input, "audio-es"/"spu-es")` (skip value -1 "Disable"; skip ES ids we
added). The intf remembers the `spu-es` ids listed at the first tick that sees the
input in state `PLAYING_S`/`PAUSE_S` (VLC loads the sidecars and the startup files
before that); ids that show up later count as `sub_added`. It sets a variable
(`subsync-seen`, `vlc.var.create`) on every input object it sees: a new object for the
same file means the item plays again, which is handled like a new file (its synced
tracks are forgotten, the wait after opening starts again). On `done` + `applied=1`: `vlc.input.add_subtitle(output, true)` (try path, then
`vlc.strings.make_uri(output)`), remember the new ES id(s) as "ours → source", OSD
`"Subtitles synced: <message>"`. On error / not applied: short OSD message, keep
original. Remember the result per (input, audio, source) so re-selecting doesn't resync.
OSD messages via `vlc.osd.message(text, channel, "top-right", 3000000)`. A job with
`mode=exhaustive` (or thorough) says so in its OSD/progress text: "Syncing subtitles
(exhaustive, may take a while)… 42% – Transcribing 20/58 (exhaustive)".

#### On-screen messages

By default only errors reach the OSD; the rest is logged at debug level ("OSD (hidden,
messages=errors): …") and still shows in the Status dialog through `intf_state`.
`messages=all` in `<q>/control` ("Show all messages: ON" in the extension) shows
everything, as 1.0.2 and earlier did. The intf picks the value up on its next tick.

- Errors (always shown): `SubSync: cannot write request (see log)`, `SubSync helper not
  running` (it could not be started), `SubSync: could not load synced subtitles`,
  `SubSync: not synced (<message>) – keeping original timing` (the helper did not trust
  its result, e.g. too few transcript matches or a language mismatch), `SubSync error:
  <message>`, `SubSync: select a subtitle track first` ("Sync now" with subtitles
  disabled).
- Informational (only with `messages=all`): `Syncing subtitles…` and its progress
  updates, `SubSync helper not running – starting it…`, `Subtitles synced: <message>`
  (also on re-selecting a synced track), and the extension's confirmations
  (`SubSync: sync requested`, the fallback's `Syncing subtitles…` and `Subtitles synced`,
  the ON/OFF toggles, `SubSync: deleting cached results`, `SubSync: all messages ON`).
- Extension dialogs are unaffected: they only open from a menu click and either report
  an error, explain why the click did nothing yet, or are the Status window itself.

## Alignment algorithm (align.py)
1. Decode selected audio stream → 16 kHz mono float32.
2. VAD → speech segments over whole file (cheap).
3. Choose K windows (default ~ max(8, duration/240s), 30 s each) evenly across the
   file, snapped to speech-dense regions; transcribe with word timestamps. The
   count and the later verification budget depend on the sync mode (see "Sync
   modes"); exhaustive mode transcribes consecutive windows instead.
   Language: guess from subtitle text (stopword heuristic); English → `*.en` model,
   else multilingual model with `language=<guess>` (transcription always uses the
   subtitle language when it is known). Audio language: whisper detect (the
   multilingual model, also for `*.en`) on up to `LANG_CHECK_WINDOWS` = 5 planned
   windows, the most speech-dense one of each of 5 consecutive groups; each
   detection with probability ≥ 0.5 votes with the window's speech seconds. It stops
   early once the subtitle language leads by at least the unchecked windows' speech.
   Not a mismatch while the subtitle language has at least as much speech as all
   others together (mixed audio: documentaries, archive footage, some foreign
   dialogue; the most talkative window is often the foreign part, so a single-window
   check would veto those). A mismatch with no window in the subtitle language →
   skip to VAD fallback, transcribing nothing. A mismatch with some → transcribe
   those windows first (confirmation); go on with the rest of the plan only if they
   give ≥ 6 inlier anchors, else VAD fallback ("audio language is mostly 'xx'").
4. Anchors: normalize words (lowercase, strip punctuation, numbers→digits); subtitle
   tokens get times inside each cue: `cue start + min(lead / scale, cap)`, where
   `lead` = characters before the token at a nominal 15 chars/s and `cap` = the same
   fraction of the cue's duration. The speaking rate is nominal in the *audio* clock,
   so under drift the in-cue offset is divided by the fitted scale (without this, a
   1.25× file biases later words by up to 25% of their in-cue offset; fit_mapping
   refits once with the first line's scale). Match rare-ish n-grams (n=3, then 2)
   between transcript windows and the *whole* subtitle token stream (no assumption on
   offset magnitude) → (sub_time, audio_time) pairs, weighted by n-gram uniqueness.
5. Fit `audio = scale*sub + offset` robustly (RANSAC + IRLS refine). Scales are bounded
   to 0.78–1.28 (−22% / +28%). Long segments use a free fit that snaps to a known
   framerate ratio (`align.SCALE_CANDIDATES`) when within 0.0015 of it; short or sparse
   segments pick the best-fitting ratio, with a prior towards 1.0 that grows with the
   ratio's size. Snapping is judged per anchor *or* per transcription window: a
   window's word timestamps share a bias of 0.2–0.4 s on real audio, so one biased
   window must not tilt the line off an exact ratio. The ratio is taken if the
   per-window median residuals are no worse, or if the free slope is within 2
   standard errors of it, with each window one observation (SE = robust spread of
   the window medians / (√windows · spread of window positions)). Ratios beyond ±10%
   also need at least 10 anchors:

   | ratio | typical cause |
   |---|---|
   | 1 | same release, only an offset |
   | 25/23.976, 23.976/25 | PAL ↔ film/NTSC-film (+4.3% / −4.1%) |
   | 24/23.976, 23.976/24 | 24 ↔ 23.976 fps (±0.1%) |
   | 25/24, 24/25 | PAL ↔ 24 fps (+4.2% / −4.0%) |
   | 29.97/23.976, 23.976/29.97 | NTSC TV ↔ film (+25% / −20%), seen on real TV episodes |
   | 29.97/25, 25/29.97 | NTSC TV ↔ PAL (+19.9% / −16.6%) |

   If residuals show
   ≥2 clusters (cuts), fit piecewise-linear with DP over time-sorted anchors with a
   segment penalty (segments share `scale` unless evidence otherwise). If anchors are
   too sparse in a region, transcribe more windows there (adaptive, bounded).
6. Bisection verification (`align.subdivide`; differences below the 1 s inlier
   threshold, e.g. 0.6 s steps that the fit absorbs into a tilted compromise line):
   * Each segment is checked against the window nearest its midpoint (transcribed
     there if none lies within `clamp(len/8, 30, 90)` s and the budget
     `verify_windows` allows: auto = 2 + 1 per 30 min) and against every window
     already inside it (free). A window's own consensus is the mode of the residuals
     of *all* its candidate anchors (however far from the line), kept if ≥ 6
     transcript tokens support it. The window *disagrees* if that consensus is
     > 0.25 s off the line (10 s off is disagreement, not missing evidence), or the
     line explains < 50% of what the consensus does; it is *unknown* only without
     a coherent consensus (music, silence, garbled words). A segment verifies only on
     positive evidence: at least one window agrees and none disagrees.
   * A probe window without coherent evidence is not agreement: other positions
     (±¼ of the segment) are tried while the budget lasts. A segment with no
     evidence at all is left as it is and counted in `verify_unverified`; empty
     probes in `verify_empty_probes`.
   * On disagreement two cuts are tried: the best cue gap near the midpoint, and the
     cue gap at the L1 change point of the per-window median residuals (sections at
     1/3 and 2/3 leave both midpoint halves mixed). Each half is refitted with known
     ratios only (dominant scale, parent scale, 1.0, or `_best_candidate_scale`; a free
     scale over a few windows follows local wobble and extrapolates badly), judged by
     the mean |window median| with 1.0, then the dominant scale, winning near-ties.
   * A split is kept if the halves differ by > 0.25 s + 2·SE (SE from the spread of
     per-window medians, so one window's timestamp bias is not a "section") and it
     explains the disagreement: the per-window error halves, or one half verifies on
     its own and drops it ≥ 20% (the other half is left to the recursion). Smooth
     wobble fails this test and is left to step 7.
   * A segment that is not split may still be replaced by a refit of its whole range
     that verifies (or halves its error): the initial dominant line can be a
     compromise. Recursion stops at 2×120 s, depth 5 or when the probe has nothing new.
   * Segments too short to split get one probe at their point farthest from any
     window (independent evidence) and are folded into a neighbour when at least as
     many audio regions vote for the neighbour as for them (ties favour fewer
     segments). A fold compares two lines, so each window votes for the line its
     consensus is closer to (if within 0.5 s); overlapping windows (centres < 30 s
     apart) share their audio and its timestamp bias and cast one vote. The safety
     net below leaves the outvoted windows out of its comparison. Real cases: with
     beam-1 CPU decoding the cold-open window(s) came back 1.6 s late and created a
     false 90 s first segment; in thorough mode an adaptive window overlapped the
     biased one and outvoted the probe 2:0 until overlapping windows voted once.
   * Adjacent segments merge when one refit of both *positively* verifies against all
     their windows (a genuine 10 s cut holding < 10% of the anchors stays: its windows
     disagree with any merged line). Boundaries of new splits
     use the usual cue-gap / speech-overlap placement. Safety net: the result is
     dropped if it explains < 90% of the inliers or its median residual grows > 0.05 s.
   * Known limit: a section needs two windows of evidence (one window's timestamps
     can be off by more than a second), so sections shorter than the window spacing
     (~4 min by default) can be missed.
7. Local refinement (`align.refine_local`), three steps that each work on the
   residual of the previous one, so they cannot fight, assembled into **one
   continuous correction curve relative to the fitted lines, bounded by ±0.5 s in
   total** (`_assemble_correction`): each segment contributes its shift (steps 1–2)
   and wobble knots (step 3), every segment boundary gets a shared knot (mean of both
   sides), and all values are clipped to ±0.5 s. The curve is linear between knots
   and flat outside them, so the total never exceeds the bound, and the mapping jumps
   at a boundary exactly as much as the fitted lines do. Refinement alone never
   creates a backward jump (which `retime` would resolve by squeezing earlier cues);
   genuine cuts keep theirs.
   1. per segment: shift by the weighted median residual of its inlier anchors
      (one candidate per transcript token);
   2. global: `refine_with_speech` snaps mapped cue starts to the nearest speech
      onset (±0.5 s) and applies the median shift when it is *precise*: standard
      error of the median ≤ 0.04 s and MAD ≤ 0.25 s (real dialogue has a 0.1–0.2 s
      MAD; the old MAD ≤ 0.12 gate rejected useful shifts). Speech onsets are
      independent of Whisper's timestamp bias, so they own the absolute level;
   3. per segment: smooth correction knots every 120 s (subtitle clock), from the
      ±120 s neighbourhood: per-window median anchor residuals (variance
      SE² + 0.2² for the window's shared timestamp bias) and median speech-onset
      deltas (SE²), each relative to its own segment baseline, combined by
      precision, shrunk towards 0 with a 0.2 s prior, smoothed [¼ ½ ¼] and linearly
      interpolated (`Segment.knots`). Slow wobble is followed; single lines are not
      moved individually.
8. VAD fallback (language mismatch / too few anchors): cross-correlate the speech mask
   with the subtitle-on mask at 10 ms resolution over the same candidate scales
   (FFT). Each scale's peak height above its own baseline is divided by the same
   prior as `_best_candidate_scale` (1.0: ×1/0.98, others: 1 + 2·|s − 1|), and the
   winner must stand out against the best rival scale that maps the file > 3 s
   differently (`cross_scale`): more candidates must not mean more chances for a
   noise maximum to win.
9. Confidence: (1 − e^(−inliers/12)) · (0.35 + 0.65·inlier weight ratio) ·
   (0.4 + 0.6·window coverage) · e^(−max(0, residual − 0.25)/0.4) · 0.95^(segments−1).
   The residual is the median |inlier residual| after removing up to 0.2 s of each
   window's median (its shared timestamp bias is not misfit; a line off by more still
   shows the excess). Verification probe windows count in the coverage denominator
   only if they contribute inliers.
10. Quality gate: apply only if confidence ≥ threshold; clamp cue overlaps; write
   output in the source format when possible (ASS keeps styles), else SRT.

## Sync modes (`mode=` in config, per-request `mode=`, `vlc-subsync sync --mode`)

| mode | windows (step 3) | adaptive (step 5) | verification budget (step 6) |
|---|---|---|---|
| `fast` (default) | `max(8, d/240 s)` sampled | ≤ `max(4, K/2)` | `2 + 1 per 30 min` |
| `thorough` | `max(20, d/96 s)` sampled (~2.5×) | ≤ `max(4, K/2)` | 3× fast |
| `exhaustive` | consecutive `[0,30) [30,60) …` up to `d`, minus silent ones | none | 0 |

* Exhaustive skips a window with < 0.5 s of VAD speech (`sync.MIN_SPEECH_SECONDS`);
  the last window may be shorter than 30 s. Every window with speech is transcribed,
  so adaptive and verification probes have nothing left to add (they could only pick
  silent windows); the fit, bisection verification (with the windows already
  inside each segment) and local refinement run on all anchors as usual.
* Explicit `windows=N` / `verify_windows=N` keep overriding the per-mode defaults
  (`windows` is ignored by exhaustive, which covers everything).
* Cost is roughly linear in the number of transcribed windows: exhaustive is one
  Whisper pass over all dialogue. On a 28.7 min episode it transcribed 50 windows,
  against fast's 12–13 (8 sampled + adaptive). That took 1.9× fast's runtime on GPU
  and 2.3× on CPU, because decoding and VAD (~7.5 s) are fixed. README has the table.

## Config (`config.ini` in platformdirs user config dir `vlc-subsync`)
`mode=fast|thorough|exhaustive`, `model_en=base.en`, `model_multi=base`,
`device=auto|cpu|cuda`, `compute_type=int8`, `windows=auto`, `verify_windows=auto`,
`min_confidence=0.5`, `threads=0` (= `max(1, min(8, cpu_count // 2))`, leaving half
the cores to VLC). Invalid values are ignored (default kept).
The daemon loads the config for every job.
`device=auto` tries CUDA and silently falls back to CPU on any load error.

## Installation UX
* Linux/macOS: `curl -LsSf https://github.com/sergimn/VLCSubtitleSync/releases/latest/download/install.sh | sh`
* Windows: double-click `install.cmd` (or `irm …/install.ps1 | iex`).
Steps: install `uv` if missing (a pinned version, the one CI uses) → `uv tool install --python 3.12 vlc-subsync@<archive url>`
(a release's installers: `vlc-subsync@<release wheel> --constraints <release>/constraints.txt`,
the dependency versions pinned in `uv.lock` that the release's CI tested; uv ≥ 0.5.6
(the first with `uv tool install --constraints`) is required for that, otherwise the
installer stops and asks to update uv; a local constraints file is passed as a `file://`
URL, because uv splits a `--constraints` value at spaces;
`VLC_SUBSYNC_CONSTRAINTS` names another file or URL, or `none` for the newest versions)
(Windows on ARM: `cpython-3.12-windows-x86_64-none`, since ctranslate2 has no win_arm64
wheels; the helper runs under x64 emulation) → on Windows, import the speech engine
(`av, ctranslate2, onnxruntime, faster_whisper`) and, if that fails, install the
Visual C++ 2015-2022 x64 runtime (`aka.ms/vs/17/release/vc_redist.x64.exe`, one UAC
prompt) and check again; a fresh Windows may lack it and the wheels need it
(ctranslate2.dll, onnxruntime) → fail rather than report success if it still fails
→ `vlc-subsync setup` which: copies Lua scripts into every detected VLC (native,
snap, flatpak), lists them as one "SubSync" add-on (icon, summary, description) in
that VLC's `<userdatadir>/catalog.xml` (without an entry there, VLC's Addons Manager
shows each script by file name with a broken icon), edits each `vlcrc` (`extraintf` append `luaintf` preserving existing
entries, `lua-intf=subsync`) with a backup, creates queue dirs, registers the
start-with-VLC mechanism and the `launcher` files (see "Lifecycle"; nothing is
started now), removes the login autostart of earlier versions, pre-downloads the
default English model. `vlc-subsync uninstall` reverses everything (including any
leftover earlier-version autostart). `vlc-subsync doctor` diagnoses, including the
lifecycle state (path unit enabled/active, LaunchAgent loaded, launcher exe present,
leftover login autostart).

## Lifecycle (the helper runs only while VLC runs)

Owner requirement: the helper is **not** a login service.

**Exit** (`lifecycle.IdleExitPolicy`, checked every second; injectable monotonic and
wall clocks). VLC counts as alive if any watched queue's `intf_state` has
`time` ≤ 20 s old and `state != stopped`. When no VLC is alive and no job is queued
or running for 15 s, the daemon exits (code 0). A fresh daemon that has seen neither
VLC nor a job waits up to 60 s first (VLC may still be starting, or a request
started it); a `state=stopped` written in the last 60 s cuts that wait. So: VLC
closed → exit ~15–17 s later; VLC killed → ~35 s (20 s staleness + 15 s); a job in
flight always finishes first. Before exiting it polls `requests/` once more and then
empties `requests/` (else `DirectoryNotEmpty` / `QueueDirectories` would restart it
forever): non-`.req` entries older than 60 s (files and directories) are deleted, and
`.req` files still there after 10 s are ones it could not read or delete. Whatever it
cannot delete is moved to `<q>/rejected/` (cleaned after 7 days); if even that fails it
logs it once. At startup only the non-`.req` junk is cleaned. `serve --persistent` disables all this.
If a new instance starts while the old one is exiting, it waits up to 3 s for the lock.
Started by systemd (`INVOCATION_ID` set) while another instance keeps the lock (e.g. a
manual `serve --persistent`), it stays up while VLC runs, retrying the lock, instead
of exiting: every exit would count toward the unit's start limit as VLC keeps
triggering the path unit, and hitting it fails the path unit until `reset-failed`.

**Models**: 60 s after the last job that ran the engine, the *worker thread* calls
`transcribe.clear_cache()` (drops each model under its transcriber lock), drops the
Silero VAD, runs `gc.collect()` and `malloc_trim(0)`, and logs the RSS before/after.
Running on the worker means it can never overlap a job. The result cache (kept 7
days after last use) is unchanged.

**Priority** (`lifecycle.lower_priority`, at `serve` start before any thread, since
Linux nice/ioprio are per thread and inherited): nice ≥ 10 (never lowered), Linux
`SCHED_BATCH` + idle I/O class via `ioprio_set` (raw syscall through ctypes, known
arches only), Windows `BELOW_NORMAL_PRIORITY_CLASS`. Every step is best effort and
never raises. `VLC_SUBSYNC_PRIORITY=normal` skips it (tests).

**Linux (systemd user session)**: `~/.config/systemd/user/vlc-subsync.path`, enabled
(`WantedBy=default.target`: only the inotify watch inside the user manager exists at
login, no process), with `PathModified=<q>/intf_state` and
`DirectoryNotEmpty=<q>/requests` for each usable queue dir, `Unit=vlc-subsync.service`.
The service is `Type=simple`, `Nice=10`, `IOSchedulingClass=idle`,
`CPUSchedulingPolicy=batch`, no `Restart=` (VLC's next 5 s write starts it again) and
no `[Install]` (never enabled by itself). `StartLimitIntervalSec=600` +
`StartLimitBurst=20` stop a crash loop (a VLC session normally starts it once);
re-running setup does `reset-failed`. When re-setup changes the watched paths (e.g. a
new snap install), it runs `daemon-reload` and then `restart vlc-subsync.path`, since
a running path unit keeps its old watches. The Lua intf's tmp+rename write triggers
`PathModified` (the watched inode is replaced).
*Snap*: the queue dir is `~/snap/vlc/current/.local/share/vlc/subsync`, and
`current` is a symlink to the revision dir that snapd switches on refresh. systemd
resolves the symlink when it sets the watch (inotify follows it), but it also watches
every parent directory, so the switch of `current` in `~/snap/vlc` makes it re-set
the watches on the new target. Verified with systemd 249: after swapping
`current` from `x1` to `x2`, writes to the old revision no longer trigger, and writes
through `current` (now `x2`) do. The snap queue dir is therefore written with
`current`, never with a revision number.
*No systemd user session*: `launcher` `mode=spawn`; the intf runs
`'<exe>' 'serve' >/dev/null 2>&1 &`. Snap/flatpak VLC cannot do that (sandbox), so
setup warns that those need a manually started `vlc-subsync serve --persistent`.
Migration: an old always-on unit (has `[Install]` or a `default.target.wants`
link) is `disable --now`'d *before* its file is replaced, and an XDG autostart
`.desktop` is removed.

**macOS**: `~/Library/LaunchAgents/io.github.sergimn.vlc-subsync.plist` with
`WatchPaths` = each `<q>/intf_state`, `QueueDirectories` = each `<q>/requests`,
`ProcessType=Background`, `LowPriorityIO=true`, no `KeepAlive`, no `RunAtLoad`; setup
`bootout`s and `bootstrap`s it. An old plist with `KeepAlive`/`RunAtLoad` is booted
out and replaced. Not verified on a Mac in this change. launchd also throttles
relaunches (10 s by default), which only delays a restart right after an exit.

**`setup --vlc-dir X`**: the daemon only finds the default VLC dirs by itself, so the
start command gets `--queue-dir <X>/subsync` for each custom dir (ExecStart,
`ProgramArguments`, launcher `args`), and the path unit / LaunchAgent / launchers
watch the custom dirs *plus* the detected usable VLC installs instead of replacing
them. A later `setup` (plain, as on upgrade, or for another `--vlc-dir`) keeps the
custom dirs found in the installed command whose queue dir still exists;
`uninstall --vlc-dir X` drops X and rewrites the start-with-VLC files for whatever
remains (removing them only when nothing does). `doctor` lists those dirs. Launcher
`args` are whitespace-split by the Lua side, so in `mode=spawn` (Windows, Linux
without systemd) a custom dir whose path has whitespace (after the 8.3 short form
on Windows) cannot be passed: setup warns, leaves it out of `args` and writes no
launcher there (its VLC would only start a helper that ignores it). systemd and
launchd take arguments one by one and have no such limit.

**Windows**: setup writes `<q>/launcher` (`mode=spawn`, absolute path of the tool
environment's GUI-subsystem `pythonw.exe` with `-m vlcsubsync.cli serve --no-console`,
as an 8.3 short path if it has non-ASCII characters, since Lua's `os.execute` uses the
ANSI code page). The intf runs `start "" /B "<exe>" <args>`. Not the
`vlc-subsync-daemon.exe` entry point: uv generates that launcher on install, so it has
no reputation and Smart App Control / App Control for Business block it ("An
Application Control policy has blocked this file"), while `pythonw.exe` is the same
file on every PC. The entry point remains the fallback when there is no `pythonw.exe`.
Startup shortcut and `HKCU\…\Run\SubSync` of earlier versions are removed.
Options considered (VLC 3 Lua has no process API besides `os.execute`/`io.popen`, both
C `system()`/`_popen()`, i.e. `cmd.exe /c`):
* `os.execute('"<exe>"')`: cmd.exe gets a console (VLC has none to share), which may
  flash. cmd.exe does not wait for a GUI program, but `start` makes that explicit.
* `os.execute('start "" /B "<exe>"')`: same single cmd.exe flash, returns at once;
  the GUI exe opens no window. **Chosen.**
* `io.popen`: same cmd.exe, plus a pipe; no benefit.
* `wscript //B launcher.vbs` (`WshShell.Run cmd, 0`): still launched through cmd.exe,
  so the same flash. It only helps to hide *console* programs, adds a process, often
  triggers antivirus heuristics, and VBScript is deprecated by Microsoft.
Residual behaviour (from documentation, **not verified on Windows**): one brief
console flash when VLC starts and the helper is not already running; at most 3 per
session if it keeps dying. A `%` in the exe path could be expanded by cmd.exe (the
default install paths have none).
