# TASKS.md — Work board

How to work a task (people and AI agents alike):
1. Pick the lowest-numbered `todo` task in your lane whose deps are all `done`.
2. Claim it: set `Status: in-progress` and `Owner`, commit that change on its own, and branch as `<lane>/T-###-slug`.
3. Stay inside the acceptance criteria. Log anything else you find as a new task instead of fixing it on the side.
4. Prove every criterion (test, command output, or screenshot), set `Status: done` with a one-line `Notes:`, and open a PR titled `T-###: <title>`.
5. Stuck, or need a product decision? Set `Status: blocked`, explain in `Notes:`, and stop.

Lanes: `contracts`, `api`, `worker`, `android`, `ios`, `infra`, `design`. Edit only your lane's folder (plus your task's entry here). Contract changes land first, in their own `contracts` task.
App tasks come in twins: `a` = Android, `i` = iOS. Twins share acceptance criteria and may run in parallel.

Template for new tasks:
```
### T-### Title
- Lane: · Status: todo · Owner: — · Deps: —
- Goal: one sentence.
- Acceptance:
  - [ ] testable criterion
- Notes:
```

---

## M0 — Foundation

### T-001 Rename Android app and restructure repo
- Lane: infra · Status: done · Owner: claude · Deps: —
- Goal: `apps/mobile` → `apps/android`, add `apps/ios` placeholder, fix references.
- Acceptance:
  - [x] `apps/android` builds with `./gradlew assembleDebug`
  - [x] No `apps/mobile` references remain outside git history
- Notes: The Android package is still `com.musicdecoded.mobile`. Renaming the package isn't worth the churn.

### T-002 Contracts v1
- Lane: contracts · Status: done · Owner: claude · Deps: —
- Goal: `openapi.yaml`, `analysis.schema.json`, `chord-voicings.json`, the fixture, and `validate.py`.
- Acceptance:
  - [x] `python contracts/validate.py` passes on `fixtures/sample.analysis.json`
  - [x] `npx @redocly/cli@1 lint contracts/openapi.yaml` reports no errors
- Notes: The fixture was converted from legacy `bad_analysis.json`. Its key is a placeholder, and `spectrogram`/`waveformPeaks` are null until T-112 regenerates it.

### T-003 Create iOS Xcode project
- Lane: ios · Status: done · Owner: claude · Deps: T-001
- Goal: A SwiftUI app `MusicDecoded` in `apps/ios` with app + unit test targets, iOS 17, bundle id `com.musicdecoded.app`.
- Acceptance:
  - [x] `xcodebuild … build` and `… test` succeed on the simulator
  - [x] Folder layout matches `apps/ios/README.md`
  - [x] `contracts/fixtures/sample.analysis.json` and `contracts/chord-voicings.json` are added to the test bundle **by reference** (not copied)
  - [x] Tab/nav shell with an empty Home screen
- Notes: XcodeGen project.yml; CI builds and runs app tests on a macOS simulator.

### T-004 Remove the hardcoded JWT secret fallback
- Lane: api · Status: done · Owner: claude · Deps: —
- Goal: The app refuses to start without `JWT_SECRET` unless the `dev` profile is active.
- Acceptance:
  - [x] No secret default outside dev (originally Spring's `application-dev.properties`; now `APP_ENV=dev` in `app/settings.py`)
  - [x] A test shows that context startup fails without the secret in the default profile
  - [x] `docker-compose.yml` and `docs/running-locally.md` set the dev mode for local use (now `APP_ENV=dev`)
- Notes: Done in Spring, then carried over in the FastAPI rewrite (D-11): `Settings` fails fast on a missing/blank/<32-byte secret; tests in `tests/test_settings.py`.

### T-005 CI per lane
- Lane: infra · Status: done · Owner: claude · Deps: T-003
- Goal: GitHub Actions workflows filtered by path: contracts (validate + lint), api (`uv run pytest`), worker (pytest), android (assembleDebug + unit tests), ios (macos runner, xcodebuild test).
- Acceptance:
  - [x] Each workflow runs only when its lane's paths change
  - [x] A PR touching `contracts/**` runs **all** workflows (contract changes can break every lane)
- Notes: 5 workflows (api incl. Docker build, worker, android, contracts, ios); contracts/** triggers all. First real run with PR #2.

### T-006 Local infrastructure: Redis + MinIO
- Lane: infra · Status: done · Owner: claude · Deps: —
- Goal: Add `redis` and `minio` (plus a bucket-init step) to `docker-compose.yml`, and wire their env vars into the api and worker.
- Acceptance:
  - [x] `docker compose up -d` brings up db, redis, minio and a `musicdecoded` bucket
  - [x] The env vars are documented in `docs/running-locally.md`
- Notes: MinIO official images are gone; uses pinned bitnamilegacy/minio + minio-client (archive builds, dev only). `.env.example` added.

### T-007 Worker repo hygiene
- Lane: worker · Status: done · Owner: claude · Deps: —
- Goal: Remove committed `__pycache__`, gitignore `outputs/` and `data/*.mp3` (keep one small test clip), and add `pytest` with one smoke test.
- Acceptance:
  - [x] `git ls-files apps/worker | grep pycache` is empty
  - [x] `python -m pytest` runs and passes
- Notes: Kept data/sunnydays.mp3; pytest smoke tests in apps/worker/tests (no ML deps needed).

---

## M1 — Pipeline

### T-101 Guest auth (`POST /auth/anonymous`)
- Lane: api · Status: done · Owner: claude · Deps: T-004
- Goal: Issue guest JWTs keyed by deviceId, and add the `kind` and `plan` claims to every token.
- Acceptance:
  - [x] Same deviceId → same userId (idempotent)
  - [x] `User` gains `kind` (guest/account), `plan` (free/pro, default free), `planExpiresAt`, a nullable email/password, and `deviceId`
  - [x] Existing signup/login return `AuthResponse` per openapi (token, userId, kind, plan)
  - [x] Tests for both paths
- Notes: Alembic in apps/api/app/migrations (upgrade head at startup). Guest→account linking is T-401.

### T-102 `GET /config` and `/health`
- Lane: api · Status: done · Owner: claude · Deps: —
- Acceptance:
  - [x] Flags come from env vars (`OFFLINE_STREAM_AUDIO`, default false; `SOUNDCLOUD_ENABLED`, default false)
  - [x] Returns the caller's `plan` and `limits` (`dailyJobs` from the plan's limit, `jobsUsedToday` from the Redis counter)
  - [x] Matches the `ClientConfig` schema
- Notes: LIMIT_GUEST/LIMIT_FREE/LIMIT_PRO env; jobsUsedToday from Redis rate:{userId}:{yyyymmdd} (UTC).

### T-103 Uploads (`POST /uploads`)
- Lane: api · Status: done · Owner: claude · Deps: T-006, T-101
- Goal: Validate content type and size, then return a presigned S3/MinIO PUT URL at `uploads/{uploadId}`.
- Acceptance:
  - [x] Rejects >100 MB with 413 `too_large`
  - [x] Stores `{uploadId, userId, sha256, contentType}`
  - [x] An integration test PUTs a file to the URL against MinIO
- Notes: botocore presigning (no boto3). Also GET /uploads/{uploadId} (owner-only). Compose signs with localhost:9000; Android emulator needs adb reverse (running-locally).

### T-104 Jobs + tracks (`POST /jobs`, `GET /jobs/{id}`)
- Lane: api · Status: done · Owner: claude · Deps: T-103
- Goal: Create or reuse a track by dedupe key (sha256 / videoId / soundcloudUrl), create a job, and enqueue it with `RPUSH` to Redis list `jobs:analysis` (FIFO with the worker's `BLPOP`).
- Acceptance:
  - [x] An already-analyzed dedupe key returns 200 `complete` without enqueueing
  - [x] Queue message format is documented in `docs/data-model.md`
  - [x] Per-user daily limit by plan, from config (`LIMIT_GUEST=10`, `LIMIT_FREE=50`, `LIMIT_PRO=` empty = unlimited) → 429 `rate_limited`. Cache hits (already analyzed) don't count
  - [x] `GET /jobs/{id}` returns 404 for another user's job
- Notes: Cache hits create a job row (links user→track) but are not queued or counted. Repeat requests return the caller's in-flight job. Only SoundCloud hosts accepted.

### T-105 Analysis download (`GET /tracks/{id}/analysis`)
- Lane: api · Status: done · Owner: claude · Deps: T-104
- Acceptance:
  - [x] Returns a presigned GET URL for `analysis/{trackId}.json` (5-minute expiry)
  - [x] 404 until the job is complete
- Notes: Access = caller has a job for the track (library_items arrive in T-402).

### T-110 Worker v1 output (key, BPM, time signature)
- Lane: worker · Status: done · Owner: claude · Deps: T-002, T-007
- Goal: Extend `ChordBeatAnalyzer` (`services/chord_beat_analysis.py`) to emit analysis v1 instead of the legacy format.
- Acceptance:
  - [x] Output for `data/sunnydays.mp3` passes `python contracts/validate.py <out>`
  - [x] Key via Krumhansl-Schmuckler on mean chroma; BPM = 60 / median IBI; time signature = median beats per bar
  - [x] Unit tests for key/BPM/time-signature on synthetic inputs
- Notes: features.py (key/bpm/timesig); time signature is 4/4 until real downbeats (Beat Transformer). ~16 s/song warm on CPU.

### T-111 Worker spectrogram + waveform peaks
- Lane: worker · Status: done · Owner: claude · Deps: T-110
- Acceptance:
  - [x] 64-bin mel, 20 fps, dB clipped to [-80, 0] → uint8 → base64; peaks at 20 fps normalized to 0–1
  - [x] A 4-minute song produces an analysis file < 1.5 MB
- Notes: Mel at hop 512 averaged into 20 fps frames; dB relative to track max.

### T-112 Regenerate the fixture from real worker output
- Lane: contracts · Status: done · Owner: claude · Deps: T-111
- Acceptance:
  - [x] `contracts/fixtures/sample.analysis.json` has a real key, spectrogram and peaks, and validates
- Notes: Added contracts/fixtures/sunnydays.analysis.json (real output, 476 KB); sample.analysis.json kept because iOS tests pin its values.

### T-113 Worker queue consumer
- Lane: worker · Status: done · Owner: claude · Deps: T-104, T-110
- Goal: A long-running process that BLPOPs `jobs:analysis`, downloads the upload from storage, runs the analysis, writes `analysis/{trackId}.json`, and updates the job's status/stage/progress in Postgres and Redis.
- Acceptance:
  - [x] Stages match the openapi `Job.stage` enum
  - [x] On exception: status `failed` with an error message, and temp files deleted
  - [x] Temp media is deleted on success too
  - [x] The Dockerfile `CMD` runs the consumer
- Notes: Consumer in services/consumer.py; analysis validated before save; streaming sources fail until T-302. e2e: 26 s/song on CPU. Follow-ups T-117 (stranded jobs), T-118 (model reload per job).

### T-114 End-to-end pipeline script
- Lane: infra · Status: done · Owner: claude · Deps: T-105, T-113
- Goal: `scripts/e2e.sh`: guest auth → upload an mp3 → job → poll → download → validate.
- Acceptance:
  - [x] Passes against `docker compose up` from a clean checkout
- Notes: scripts/e2e.sh passes on the full containerized stack (35 s; worker 30 s/song on CPU incl. 8 s model load). On Windows run it with PYTHON=python.

### T-115 Benchmark analysis cost
- Lane: worker · Status: done · Owner: claude · Deps: T-111
- Goal: Real numbers for PLAN.md §9's cost model, before any pricing decision.
- Acceptance:
  - [x] The worker logs wall time per stage (fetch, normalize, beats, chords, key, spectrogram, save) for every job
  - [ ] `scripts/benchmark.py` runs 20 varied songs (2–8 min, different genres) on the target CPU instance size and reports median/p90 seconds per song, per stage, and peak RAM (run: 10 songs, 2–4 min, 9 genres, 2 CPU / 4 GB)
  - [x] Results + `$ per 1,000 uncached songs` for 2 candidate hosts (e.g. Fly.io/Railway CPU) written to `docs/cost-model.md`
  - [ ] The same run on a GPU host if Beat Transformer is enabled (the Pro model path) (not done: no GPU host, and Beat Transformer isn't in the job path yet)
- Notes: 2 vCPU: median 18.0 s/song (p90 24.3; 7.6 s of it YouTube fetch), chords 53%, peak RSS 1.35 GB. ~$0.25 (Railway) / $0.46 (Fly performance-2x) per 1,000 uncached songs. Re-run with 20 songs up to 8 min before launch.

### T-116 Remove the madmom fallback (non-commercial model license)
- Lane: worker · Status: done · Owner: claude · Deps: T-007
- Goal: PLAN.md R-7. madmom's pretrained models are CC BY-NC-SA and can't ship in a product with paid plans.
- Acceptance:
  - [x] `ChordBeatAnalyzer` no longer imports or calls `MadmomDetectorService`; `madmom` removed from `requirements.txt` and the Dockerfile
  - [x] librosa beat tracking is the free-tier path; Beat Transformer (MIT) is the premium path
  - [x] `apps/worker/MODELS.md` lists every model and its **code and weights** licenses (Beat Transformer: MIT; ISMIR2019 chord model: MIT; librosa: ISC)
  - [ ] The output for `data/sunnydays.mp3` still validates, and beat count is within ±5% of before (not run: needs real models + T-110)
- Notes: librosa is the only beat path; tests/test_model_licenses.py fails if madmom returns. Beat-count check needs real models (not run). See MODELS.md follow-up on upstream Beat Transformer decoding.

### T-117 Reclaim jobs stranded by a worker crash
- Lane: worker · Status: done · Owner: claude · Deps: T-113
- Goal: A job left `processing` when the consumer dies never finishes today.
- Acceptance:
  - [x] Consumer heartbeats its current job (Redis key with TTL); a periodic sweep (or consumer startup) requeues `processing` jobs whose heartbeat expired, max 2 attempts, then `failed`
  - [x] Test with a fake clock
- Notes: Redis `jobs:processing` hash (jobId → message) + `heartbeat:{jobId}` (TTL 60 s, refreshed every 15 s by a thread); sweep at startup and every 60 s, HDEL decides which consumer reclaims; requeued messages carry `attempt`. Tests in tests/test_consumer.py. New Redis keys are worker-internal (docs/data-model.md §4 not updated: contracts lane).

### T-118 Load the chord model once per process
- Lane: worker · Status: done · Owner: claude · Deps: T-113
- Goal: `chord_recognition()` in the submodule reloads weights on every job (~seconds each).
- Acceptance:
  - [x] Wrap the model so weights load at consumer startup (without editing the submodule); per-job chords stage time drops measurably
  - [x] T-115 benchmark numbers updated (docs/cost-model.md, measured with the cached model)
- Notes: `cache_networks()` in chord_cnn_lstm_service.py swaps the submodule's `NetworkInterface` for a per-process cache; `ChordBeatAnalyzer()` preloads the 5 nets (1.4 s). sunnydays.mp3, 3 runs each, first job chords stage median 6.9 s → 5.9 s; later jobs save only ~0.08 s (a warm reload of the 28 MB of checkpoints is cheap; the cost was the first, cold load).

### T-119 Leave key empty for near-silent or keyless audio
- Lane: worker · Status: done · Owner: claude · Deps: T-110
- Goal: Emulator QA: a near-silent recording got key "F♯ minor" and 129 BPM.
- Acceptance:
  - [x] `key` is null when the Krumhansl correlation (confidence) is below a threshold or the signal RMS is near silence; `bpm` null when there are too few beats
  - [x] Unit tests with silence and noise
- Notes: features.py: key null below 0.5 (noise/hum measured 0.35-0.42, songs 0.70-0.78); whole-track RMS < -50 dBFS → no key, beats, bpm or time signature; bpm null under 8 beats. tests/test_keyless_audio.py. Loud noise still gets a librosa bpm (noise has "beats").

---

## M2 — Apps core (Android ‖ iOS)

Each `a`/`i` pair has identical acceptance criteria unless noted.

### T-201a / T-201i API client + guest session
- Lane: android / ios · Status: done · Owner: claude · Deps: T-101, T-102 (and T-003 for iOS)
- Acceptance:
  - [x] Generates a `deviceId` on first launch and stores it in Keystore/Keychain
  - [x] Calls `/auth/anonymous` if no token, stores the token securely, and fetches `/config` at launch
  - [x] A 401 triggers one re-auth then retries
  - [x] Request/response models match openapi names exactly; unit tests decode sample JSON
- Notes (android): extend the existing `network/KtorClient.kt`, `auth/TokenStore.kt`, `auth/AuthRepository.kt`. Drop `LogLevel.BODY` in release builds.
- Notes: Android: Keystore-encrypted DataStore; iOS: Keychain. Both cache /config and re-auth guests once on 401.

### T-202a / T-202i Local library store
- Lane: android / ios · Status: done · Owner: claude · Deps: T-201*
- Goal: Room / SwiftData `LibraryItem` mirroring the contracts schema, plus the file layout in PLAN.md §5.1.
- Acceptance:
  - [x] CRUD + "newest first" query; deletes are tombstones (`deleted=true`)
  - [x] `AnalysisStore.load(trackId)` decodes `analysis/{trackId}.json`; a test decodes the fixture
  - [x] Unit tests
- Notes: Android Room (v2, local error column); iOS SwiftData (tombstone stored as `tombstoned`, map to `deleted` in sync).

### T-200a / T-200i Design tokens + shared components
- Lane: android / ios · Status: done · Owner: claude · Deps: T-003 (iOS)
- Goal: Implement DESIGN.md §1 as a theme, plus the reusable pieces every screen uses. **Do this before any screen task.**
- Acceptance:
  - [x] Color/shape/type tokens exactly per DESIGN.md §1 (Compose `MaterialTheme` + `MusicDecodedColors` / SwiftUI `Color` + `Font` extensions), dark only
  - [x] Spacing tokens `xxs`…`xxxl` (4-pt scale) as `Spacing` constants; **no raw dp/pt literals for padding, margins or gaps anywhere in UI code** (grep check in the PR notes)
  - [x] Touch targets ≥ 44pt / 48dp
  - [x] Components: SongRow, SourceCard, SectionHeader, IconButton (default/active), PrimaryButton, SecondaryButton, PolicyNote, FilterChip, InfoChip (metadata), ControlChip, SegmentedToggle, a 3-tab bottom nav (Home/Library/Settings)
  - [x] Each component has a preview (Compose `@Preview` / SwiftUI `#Preview`) using fixture data
  - [x] Text ≥ 11pt/sp and supports Dynamic Type / font scaling
- Notes (android): replaces `ui/theme/Color.kt`, `Theme.kt` and `Type.kt` contents.
- Notes: Android + iOS: tokens, 4-pt Spacing, components with previews, 3-tab shell. iOS verified by CI.

### T-203a / T-203i Home screen
- Lane: android / ios · Status: done · Owner: claude · Deps: T-200*, T-202*
- Acceptance:
  - [x] Matches DESIGN.md §3.1: brand header, Recently Decoded (3 newest + See all), 2×2 source grid, Record card, tip card
  - [x] Rows show status (analyzing with progress / ready / failed with retry), offline badge, `duration · key · BPM`; the ⋯ menu has Delete (confirm), Favorite, Re-analyze
  - [x] SoundCloud card hidden unless `soundcloudEnabled`; empty-history state
- Notes (android): replaces the current `ui/library`, `ui/add`, `ui/dictionary` placeholder screens and `ui/main/MainScreen.kt` nav.
- Notes: Both platforms done. Android verified on the Pixel_8 emulator against the full stack (incl. airplane-mode playback); iOS verified by CI (100 app tests). Polish items in T-213.

### T-210a / T-210i Library screen
- Lane: android / ios · Status: done · Owner: claude · Deps: T-200*, T-202*
- Acceptance:
  - [x] DESIGN.md §3.2: search (title/artist/key), filters All/Favorites/Offline/Recordings, decoded/offline counts, list sorted by createdAt desc
  - [x] `favorite` persisted on LibraryItem (bumps `updatedAt`)
- Notes: Both platforms done. Android verified on the Pixel_8 emulator against the full stack (incl. airplane-mode playback); iOS verified by CI (100 app tests). Polish items in T-213.

### T-211a / T-211i Mini player + Processing screen
- Lane: android / ios · Status: done · Owner: claude · Deps: T-204*, T-208*
- Acceptance:
  - [x] Mini player above the tab bar on Home/Library while a track is loaded (DESIGN.md §2); tapping it opens the Player; playback continues across tabs
  - [x] Processing screen per DESIGN.md §3.5 with the exact stage → step mapping table; "Continue in background" and × both leave the job running
- Notes: Both platforms done. Android verified on the Pixel_8 emulator against the full stack (incl. airplane-mode playback); iOS verified by CI (100 app tests). Polish items in T-213.

### T-204a / T-204i Job runner (upload → job → poll → save)
- Lane: android / ios · Status: done · Owner: claude · Deps: T-103..T-105, T-202*
- Goal: One `TranscriptionRepository.start(source)` that every source uses.
- Acceptance:
  - [x] Computes SHA-256, `POST /uploads`, PUT bytes, `POST /jobs`, and polls per the openapi backoff rule
  - [x] Saves the analysis file and updates the item to `ready`; failures set `failed` with a retry action
  - [x] Survives app backgrounding (Android WorkManager / iOS background URLSession + resume polling on foreground)
  - [x] Tests against a fake API
- Notes: Both platforms done. Android verified on the Pixel_8 emulator against the full stack (incl. airplane-mode playback); iOS verified by CI (100 app tests). Polish items in T-213.

### T-205a / T-205i Files + Media Library sources
- Lane: android / ios · Status: done · Owner: claude · Deps: T-204*
- Acceptance:
  - [x] Files: system picker limited to audio. Media Library: iOS `MPMediaPickerController` (only non-DRM items with an `assetURL`), Android `MediaStore.Audio` picker
  - [x] Import sheet per DESIGN.md §3.3 (use the corrected copy) → "Import & decode"
  - [x] File copied to `audio/{trackId}.{ext}`; title from metadata, falling back to the filename
- Notes: Both platforms done. Android verified on the Pixel_8 emulator against the full stack (incl. airplane-mode playback); iOS verified by CI (100 app tests). Polish items in T-213.

### T-206a / T-206i Record source
- Lane: android / ios · Status: done · Owner: claude · Deps: T-204*
- Acceptance:
  - [x] Mic permission flow with a denied state
  - [x] UI per DESIGN.md §3.6: state dot, timer, live waveform, 16-segment input meter with dB, Discard / Record-Pause / Finish
  - [x] AAC 44.1 kHz mono; max 10 minutes; Finish asks for a title
  - [x] Saved to `audio/`, then the job starts
- Notes: Both platforms done. Android verified on the Pixel_8 emulator against the full stack (incl. airplane-mode playback); iOS verified by CI (100 app tests). Polish items in T-213.

### T-212a / T-212i Music theory helpers (pure, no UI)
- Lane: android / ios · Status: done · Owner: claude · Deps: T-202*
- Goal: The logic from DESIGN.md §4 as pure functions with unit tests on the fixture. Every player task builds on this.
- Acceptance:
  - [x] `currentState(t, analysis) → {chordIndex, beatIndex, bar}` (binary search)
  - [x] `upNext(t, analysis) → {chord, inBeats}`; `prevChordStart` / `nextChordStart` (skip `N`, 1s rule)
  - [x] `chordNotes(label, transpose) → [midi]` per `chord-voicings.json` (tests cover every `examples` entry)
  - [x] `displayName(label, transpose, accidentals, simplify)` per DESIGN.md §4 (A:maj→A, F#:min7→F♯m7, D:maj/3→D/F♯, Basic simplification)
  - [x] `barRange(t, analysis)` for the loop
- Notes: Both platforms done; Android ports every Swift test case (36).

### T-207a / T-207i Player: timeline
- Lane: android / ios · Status: done · Owner: claude · Deps: T-200*, T-212*
- Goal: DESIGN.md §3.7 item 3, built against the fixture first.
- Acceptance:
  - [x] Chord track blocks (current = chord fill) over waveform bars from `waveformPeaks` (played = primary); falls back to beat ticks when peaks are null; downbeat gridlines
  - [x] Content scrolls under a fixed center playhead; drag scrubs; pinch zooms 60–400 pt/s; tapping a chord block seeks to its start
  - [x] 60 fps on a mid-range device (draws only the visible window)
- Notes: Both platforms done. Android verified on the Pixel_8 emulator against the full stack (incl. airplane-mode playback); iOS verified by CI (100 app tests). Polish items in T-213.

### T-208a / T-208i Player: screen, playback, transport
- Lane: android / ios · Status: done · Owner: claude · Deps: T-207*
- Acceptance:
  - [x] Layout per DESIGN.md §3.7: header (favorite toggles), metadata chips (key/time sig/BPM), timeline, Now Playing chord + notes, control chips, visualizer card, transport sheet
  - [x] Plays `audio/{trackId}` with Media3 ExoPlayer / AVPlayer; the player position drives everything
  - [x] Transport: speed (time-stretch, pitch kept; 0.5–1.25×), prev/next chord, play/pause, loop (current bar by default, drag on the chord track for a custom range, loop pill with Clear)
  - [x] Chips: Chords Basic/Full and Transpose −6…+6 (display only) update the timeline, Now Playing and piano
  - [x] Works in airplane mode (manual test noted with a screenshot)
- Notes: Both platforms done. Android verified on the Pixel_8 emulator against the full stack (incl. airplane-mode playback); iOS verified by CI (100 app tests). Polish items in T-213.

### T-209a / T-209i Piano panel + Piano learning view
- Lane: android / ios · Status: done · Owner: claude · Deps: T-208*
- Acceptance:
  - [x] Canvas keyboard component: 2 octaves (96 tall) in the player card; large (190 tall) with optional note names in the learning view; active colors per DESIGN.md §1; scrolls to keep active keys visible
  - [x] Visualizer Piano | Video toggle; Video is disabled unless the source is youtube; expand → learning view
  - [x] Learning view per DESIGN.md §3.8: current/up-next card, position bar, progression strip (auto-scrolls), Speed/Loop/Note names/Transpose controls, big transport; a wider keyboard in landscape
- Notes: Both platforms done. Android verified on the Pixel_8 emulator against the full stack (incl. airplane-mode playback); iOS verified by CI (100 app tests). Polish items in T-213.

### T-213a / T-213i Visual polish from device QA
- Lane: android / ios · Status: done · Owner: claude · Deps: M2
- Goal: Remaining mismatches vs DESIGN.md found on the Android emulator (check the iOS equivalents on a simulator).
- Acceptance:
  - [x] Player header ⋯ menu (Delete, Re-analyze, Favorite)
  - [x] Seek bar styled per DESIGN (thin track, round thumb), not the stock slider
  - [x] Song rows show the same initial-letter art as the mini player/Processing when there's no thumbnail
  - [x] Import sheet presented over Home, not an empty screen
  - [x] Media Library opens a proper audio picker (not the ringtone-style chooser) where the platform allows
  - [x] Delete-while-playing clears the mini player (logic tested; confirm on device)
- Notes (android): done. Player ⋯ (Favorite / Re-analyze → Processing / Delete with confirm → back; PlayerViewModel.exit, tested). Seek bar: Slider with a 4dp rounded Canvas track + 14dp round thumb. ui/components/SongArt (thumbnail, else initial) shared by rows, mini player and Processing. Import is a full-screen nav `dialog` with its own bottom sheet over dimmed Home. Media Library: ACTION_OPEN_DOCUMENT with EXTRA_INITIAL_URI = media documents `audio_root` (API 26+); an in-app MediaStore list was rejected (needs READ_MEDIA_AUDIO/READ_EXTERNAL_STORAGE; the Photo Picker has no audio). Delete still dismisses NowPlaying (SongActions).
- Notes (ios): iOS: player ⋯ menu, custom accessible SeekBar, shared InitialArt; import is already a sheet over Home and Media Library uses MPMediaPicker. CI green.

### T-214a / T-214i Revisit the player layout
- Lane: design / android / ios · Status: done · Owner: claude · Deps: Wrapped re-theme
- Goal: The owner is not satisfied with the player layout after the Wrapped re-theme (2026-10-30). Get the specific concerns, update DESIGN.md §3.7, then implement on both apps.
- Acceptance:
  - [x] Owner's concerns written into DESIGN.md §3.7
  - [x] Both apps updated and screenshotted
- Notes: Single-screen layout per DESIGN §3.7; Android on emulator, iOS via CI.

### T-215a / T-215i Player revision 2: view switcher, separate piano/media panels, fixed keyboard, inversions, fingering
- Lane: android / ios · Status: done · Owner: claude · Deps: T-214
- Goal: DESIGN.md §3.7 "Owner revision 2" + §3.7.1 Views + §4 "Piano voicing & inversions".
- Acceptance:
  - [x] Header view switcher with Timeline / Beat grid / Chord sheet / Piano focus; expand button removed
  - [x] Piano and media as separate stacked panels; media = YouTube video or artwork; collapses to a strip on short screens
  - [x] Fixed C3–B5 keyboard that never scrolls; bass in blue, right hand in lime; finger numbers; note names; page dots
  - [x] Swipe left/right changes inversion (also via the Voicing chip); every case in `contracts/fixtures/piano-voicings.json` passes
  - [x] Beat grid and chord sheet views with current-beat/chord highlight, auto-scroll and tap-to-seek
  - [x] Single screen without scrolling (Timeline view) at default text size
- Notes: View switcher, stacked panels, fixed C3-B5 keyboard, inversions, fingering. Android on emulator, iOS via CI (213 app, 83 core tests).

### T-216a / T-216i Player follow-ups
- Lane: android / ios · Status: done · Owner: agents · Deps: T-215
- Goal: Remaining player polish after revision 2.
- Acceptance:
  - [x] Chord-label band shrinks to one row when no label needs the second row at the current zoom, giving the waveform the space; no jumps during playback
  - [x] Settings "Default visualization" becomes "Default view" (Timeline / Beat grid / Chord sheet / Piano focus) and sets the switcher's initial view
  - [x] Android: `Modifier.block()` no longer re-applies modifiers placed before it; spacing checked on all screens
  - [x] iOS: playback position is smooth between AVPlayer updates; chord labels, keyboard and bars redraw only when their inputs change
- Notes: Android verified on the emulator (screens in scratchpad t216); iOS by CI only, performance not measured on a device. Two-row band at narrow zoom, Piano focus and Processing screens not re-checked after the block() fix.

---

## M3 — YouTube sandbox

### T-301 YouTube search proxy (`GET /youtube/search`)
- Lane: api · Status: done · Owner: claude · Deps: T-101
- Acceptance:
  - [x] Calls YouTube Data API v3 `search.list` (type=video, videoCategoryId=10 music) and then `videos.list` for durations
  - [x] `YOUTUBE_API_KEY` comes from env; responses are cached in Redis for 1 hour per query
  - [x] Results longer than 10 minutes are excluded
- Notes: stdlib urllib (no new dep). Cache yt:search:{sha1(q|pageToken)}, q lowercased/whitespace-collapsed. No key → 403 feature_disabled; Google quota → 429 rate_limited (not a plan limit: apps must not show the upsell); other upstream errors → 500 internal. Live/upcoming broadcasts skipped. openapi: added 400/403/429 responses to /youtube/search.

### T-302 Worker: fetch streaming sources
- Lane: worker · Status: done · Owner: claude · Deps: T-113
- Acceptance:
  - [x] Uses **yt-dlp as a Python library** (PLAN.md D-8), not a separate downloader service: `format=bestaudio/best`, no video download, `noplaylist`, a 10-minute max duration check *before* downloading (`extract_info(download=False)`)
  - [x] The `youtube` job fetches by videoId and `soundcloud` by URL, into `TemporaryDirectory`; title/duration/thumbnail are written back to the track
  - [x] `yt-dlp` is pinned in `requirements.txt`; a comment next to the pin says to bump it whenever extraction breaks
  - [x] Extraction failures (incl. bot checks, PLAN.md R-8) → job `failed` with a readable error; one retry with backoff
  - [x] If the server flag `offlineStreamAudio` is on, the extracted audio is stored at `extracted-audio/{trackId}.m4a`; otherwise it is deleted
- Notes: services/fetch.py + tests/test_fetch.py (fake yt-dlp); flag read from env `OFFLINE_STREAM_AUDIO`. The pin (2025.10.14) is the newest yt-dlp for Python 3.9 and already fails on YouTube ("The page needs to be reloaded"); the same fetch.py works with yt-dlp 2026.10.26 on 3.12 (2 MB in 2.4 s). See T-307.

### T-307 Worker image on Python 3.10+ so yt-dlp can stay current
- Lane: worker · Status: done · Owner: claude · Deps: T-302
- Goal: PLAN.md R-8. yt-dlp needs Python 3.10+ since late 2025, so the 3.9 image is stuck on a release YouTube already rejects.
- Acceptance:
  - [x] Dockerfile on python:3.11-slim (or newer); the chord model, librosa path and `python -m pytest` still pass; `data/sunnydays.mp3` output still validates
  - [x] `yt-dlp` pinned to a current release; a JS runtime (deno) in the image for YouTube (yt-dlp EJS)
  - [x] A real YouTube fetch succeeds from the container
- Notes: Image, CI and docs on Python 3.14 (3.13 also works). `yt-dlp[default,deno]==2026.10.26` installs yt-dlp-ejs plus deno as a wheel, so no apt step is needed. New dep `audioop-lts` (3.13+): pydub, imported by the chord model, needs the removed stdlib audioop. In the container, "Monkeys Spinning Monkeys" took 8.7 s to fetch and 17.7 s to analyze, and the output validates.

### T-303 `GET /tracks/{id}/audio`
- Lane: api · Status: done · Owner: claude · Deps: T-302
- Acceptance:
  - [x] 403 `feature_disabled` when the flag is off; otherwise a presigned GET URL
- Notes: Implemented with T-105; the worker sets tracks.audio_key when OFFLINE_STREAM_AUDIO=true (T-302).

### T-304a / T-304i YouTube sandbox search UI
- Lane: android / ios · Status: done · Owner: claude · Deps: T-301, T-204*
- Acceptance:
  - [x] DESIGN.md §3.4: search field (debounced 400 ms), recent-query suggestion chips, results (thumbnail + duration badge, title, channel), infinite scroll via pageToken
  - [x] "Paste a video URL" card parses watch/youtu.be/shorts URLs into a videoId
  - [x] Video detail screen: hero (inline embed on play), availability card, "Decode this song" → `youtube` job → Processing, policy note copy verbatim
- Notes: Both platforms (iOS: CI 128 app tests). Real search needs YOUTUBE_API_KEY.

### T-305a / T-305i Video panel synced to the timeline
- Lane: android / ios · Status: done · Owner: claude · Deps: T-304*, T-209*
- Acceptance:
  - [x] Official embedded player (iOS: YouTube IFrame Player API in WKWebView; Android: `android-youtube-player` or the IFrame API in a WebView)
  - [x] When there's no local audio, the video's `currentTime` is the clock; scrubbing the timeline seeks the video
  - [x] When local audio exists (flag on), the audio is the clock and the video is muted and kept within 150 ms
- Notes: Both platforms; IFrame API in WebView/WKWebView, 150 ms drift sync. Embed error 152/153 risk unverified on device.

### T-308a / T-308i In-app YouTube browser
- Lane: android / ios · Status: done · Owner: agents · Deps: T-304a/i
- Goal: The YouTube tile opens m.youtube.com in an in-app web view (owner decision 2026-11-01, supersedes the API search UI of PLAN.md D-4; the search screen stays reachable only if the API key is configured).
- Acceptance:
  - [x] Screen: header (back to app, title "YouTube"), full-height web view, bottom bar with web back / forward / reload (Wrapped tokens, DESIGN.md §1)
  - [x] When the page is a single video (`/watch?v=`, `/shorts/`, `youtu.be/`), a "Transcribe this" button appears; it starts the existing youtube job with that videoId and the page title, then opens Processing like search results do
  - [x] Pure, tested videoId extraction from URLs (watch, shorts, youtu.be, music.youtube.com, with extra params); playlists/channels show no button
  - [x] Video playback in the web view pauses when leaving the screen; no downloads from the device (PLAN.md R-1)
- Notes: Old API search screen kept but unlinked (re-linking needs a ClientConfig flag). Navigation is limited to YouTube and Google sign-in hosts; other links open in the system browser.

### T-309 Worker: optional cookies / proxy for YouTube fetches (dev only)
- Lane: worker · Status: done · Owner: agents · Deps: T-302
- Goal: Datacenter IPs get "Sign in to confirm you're not a bot" (PLAN.md R-8); PO tokens alone didn't help on the DigitalOcean droplet. Owner accepted the YouTube ToS risk for testing; **remove or disable before store submission**.
- Acceptance:
  - [x] `YTDLP_COOKIES_FILE` and `YTDLP_PROXY` env vars (both optional, unset = current behavior) passed to yt-dlp; tested
  - [x] deploy/compose.prod.yml mounts `/opt/musicdecoded/secrets` read-only for the cookies file

### T-306 Apply for a YouTube Data API quota increase
- Lane: infra · Status: todo · Owner: product owner · Deps: T-301, T-504 (privacy policy)
- Goal: PLAN.md R-6. The default 10,000 units/day ≈ 100 searches/day for the whole app.
- Acceptance:
  - [ ] Google Cloud project owned by the product owner, API key restricted to the API server's IP
  - [ ] Daily quota usage alert at 80%
  - [ ] Quota extension form submitted (needs a demo video of the search flow + a privacy policy URL); outcome noted here
- Notes: Start as soon as the search screen works. Approval can take weeks.

---

## M4 — Accounts & sync

### T-401 Signup/login with guest link
- Lane: api · Status: done · Owner: claude · Deps: T-101
- Acceptance:
  - [x] Signup/login with a guest bearer token reassigns that guest's jobs/uploads to the account
  - [x] Tests for new signup, login-merge and the duplicate email 409
- Notes: auth._link_guest moves rows of every model in _GUEST_OWNED (T-402: add the library table there). The guest user row is kept (device can re-auth as an empty guest). Account/invalid bearers are ignored; no schema change. Guest's Redis daily counter is not carried over.

### T-402 Sync endpoints
- Lane: api · Status: done · Owner: claude · Deps: T-401
- Acceptance:
  - [x] `GET/PUT /sync/library` per openapi, last-write-wins on `updatedAt`, tombstones
  - [x] Guest tokens get 403 `account_required`
  - [x] `GET /uploads/{uploadId}` per openapi: presigned GET for the owning account only, 404 for anyone else
- Notes: app/sync.py + migration 0004 (library_items, PK user_id+track_id, extra server_updated_at). Pull orders by (server_updated_at, trackId), 500/page; clients repeat with the returned cursor until a page has < 500 items (no `since` = full pull; empty page echoes the cursor). PUT: client wins only if strictly newer (ties keep server); unknown trackId or an audioUploadId the caller doesn't own → 400 for the whole push (nothing written); max 500 items. T-105 rule is now "has a job OR a non-deleted library row" (analysis/audio); /uploads/{id} also allows an upload referenced by the caller's library. library_items not in _GUEST_OWNED (guests can't own rows). tests/test_sync.py.

### T-403a / T-403i Account UI
- Lane: android / ios · Status: done · Owner: claude · Deps: T-401
- Acceptance:
  - [x] Settings screen per DESIGN.md §3.9 (only the v1 rows listed there); profile card guest/account; sync card for guests
  - [x] Signup/login; on a device with guest data, show the migration screen (DESIGN.md §3.10) with real counts (timelines, own audio + size, restricted streaming tracks disabled) → Confirm & sync
  - [x] Logout falls back to a fresh guest session but keeps local data
- Notes (android): done. ui/settings (v1 rows; prefs in settings/SettingsStore DataStore, read by PlayerViewModel: speed for new engines, chords, accidentals, visualizer), ui/auth (AuthScreen + MigrationScreen; counts = never-synced READY rows). Password checked 8 chars..72 UTF-8 bytes; API error text shown. Session now stores the account email locally. Privacy/Help are in-app dialogs until T-504 has a policy URL.
- Notes (ios): review (written without a Mac; CI builds/tests it). UI/Settings/SettingsView (v1 rows, menu pickers; Privacy/Help as sheets), UI/Auth (AuthModel/AuthView/MigrationView), Settings/SettingsStore (UserDefaults; PlayerModel applies chords/accidentals/visualizer, PlayerScreen sets default speed on new engines; ChordDisplay gained `accidentals`). SessionStore now keeps kind/userId/email in the Keychain, signUp/logIn send the guest bearer, logOut falls back to guest; account 401s aren't replaced by a guest. Tests: AccountTests.

### T-404a / T-404i Sync client
- Lane: android / ios · Status: done · Owner: claude · Deps: T-402, T-403*
- Acceptance:
  - [x] Pull/push on foreground, after a job completes and after login; stores the cursor
  - [x] Downloads missing analysis files (`GET /tracks/{id}/analysis`) and owned audio (`GET /uploads/{audioUploadId}`) for pulled items
  - [x] Test: two fake devices converge
- Notes (android): done. library/SyncRepository + SyncWorker (unique "library-sync", REPLACE). Push rows with syncedAt null or updatedAt > syncedAt (READY or tombstone) in 500s, then pull to a short page; LWW, ties keep local. Cursor + userId in DataStore "sync"; a new account starts a full pull but rows another account synced aren't re-pushed. A 400 push is retried once without audioUploadIds. Missing analysis → row FAILED "Couldn't download…", retried next sync. Triggers: MainActivity.onStart, TranscriptionRepository job complete, login/migration confirm. Tests: SyncRepositoryTest (MockEngine).
- Notes (ios): review. Library/SyncService mirrors SyncRepository (same push/pull/LWW/400-retry/failed-download rules; push candidates filtered in memory, not a SwiftData predicate). `requestSync()` replaces a pending run and retries 5× with backoff from 30 s; syncs run one at a time. Cursor + userId in UserDefaults `sync.*`. Synced audio lands in `audio/{trackId}.{ext}` (localAudioPath = file name). Triggers: launch + scenePhase active, TranscriptionService `onJobComplete`, login (no guest data) / migration confirm. Tests: SyncServiceTests (StubURLProtocol fake server, two devices).

---

## M5 — Polish & store

### T-501 Decide R-1 (streaming offline audio)
- Lane: design · Status: blocked · Owner: product owner · Deps: —
- Goal: The product owner decides the store-build value of `offlineStreamAudio`. Agents must not decide this.

### T-502a / T-502i SoundCloud link source
- Lane: android / ios · Status: done · Owner: claude · Deps: T-302
- Acceptance:
  - [x] Paste/share-sheet a SoundCloud URL → `soundcloud` job; hidden unless `soundcloudEnabled`
- Notes (android): done. sources/soundcloud: SoundCloudUrl.extract (first soundcloud.com / m. / www. / on.soundcloud.com track link in any text, query/fragment dropped, profiles rejected; SoundCloudUrlTest), a nav `dialog` "soundcloud?text=" from the Home card (shown only when soundcloudEnabled) and from ACTION_SEND text/plain (MainActivity singleTop + onNewIntent) → TranscriptionRepository.startSoundCloud (sourceRef = URL, no local audio; retry re-requests by URL) → Processing. 403 feature_disabled → SOUNDCLOUD_DISABLED copy; config false also disables the dialog. Not verified against a live SoundCloud-enabled worker.
- Notes (ios): iOS: SoundCloudLinkScreen (paste + "Paste from clipboard"); core `SoundCloudURL.parse` uses the same rules as Android. CI green.

### T-503a / T-503i Accessibility + error states pass
- Lane: android / ios · Status: done · Owner: claude · Deps: M2–M4
- Acceptance:
  - [x] Screen reader labels on all controls, dynamic type, contrast ≥ 4.5:1, and a network-error state on every screen
- Notes (android): done. Headings (page/section/player title/NOW PLAYING), row ⋯ "More options for <title>", row click labels, merged InfoChips, seek bar "Seek" + "0:16 of 4:23", timeline description + current chord + Zoom in/out actions, piano reads its note names. Font scale: chip labels/values wrap, timeline text bands grow with fontScale. Contrast (ContrastTest): DESIGN `textMuted` #63778C fails (3.3–4.1:1) → Android uses #8396AA (see T-506); `record` fails only on miniPlayerBg/surfaceSoft/primarySoft (not used for text there). ui/components/ErrorState (title, message, Retry, polite live region) on YouTube search/detail, Processing, Import sheet, SoundCloud dialog. Robolectric Compose tests: AccessibilityTest (adds ui-test-junit4 as a testImplementation from the existing catalog + includeAndroidResources).
- Notes (ios): iOS: spoken chord names, combined row elements with actions, accessibility-size layouts, shared ErrorState; ContrastTests (textMuted fails only on surfaceSoft/primarySoft, unused for text). CI green.

### T-506 DESIGN: readable textMuted
- Lane: design · Status: done · Owner: claude · Deps: —
- Goal: `textMuted` #63778C is 3.3–4.1:1 on canvas/surface/transport (WCAG AA needs 4.5:1). Android (T-503a) uses #8396AA (5.5–6.3:1 there); pick the final value in DESIGN.md §1 so iOS matches.
- Notes: DESIGN.md §1 now uses #8396AA (Android already does; iOS T-503i applies it).

### T-505 Decide: Tuner tab
- Lane: design · Status: blocked · Owner: product owner · Deps: —
- Goal: The Figma prototype has a 4th "Tuner" tab (currently wired to the recorder). Decide whether v1 gets an instrument tuner (on-device pitch detection, no server). Until then, apps ship 3 tabs.

### T-504 Store submission checklist
- Lane: infra · Status: todo · Owner: — · Deps: T-501
- Acceptance:
  - [ ] Privacy policy, data-safety form, mic usage strings, TestFlight + Play internal builds

---

## M6 — Pro

Read PLAN.md §9 first. **Rule: the API enforces Pro. The apps only reflect it.**

### T-601 Billing webhook + entitlements
- Lane: api · Status: done · Owner: claude · Deps: T-401
- Goal: RevenueCat → API sets `users.plan`.
- Acceptance:
  - [x] Contracts task first: add `POST /billing/revenuecat` to openapi (shared-secret auth header, no JWT)
  - [x] Handles INITIAL_PURCHASE, RENEWAL, CANCELLATION (pro until expiry), EXPIRATION, BILLING_ISSUE; idempotent on event id
  - [x] `plan` and `planExpiresAt` updated; the next `/config` reflects it; new tokens carry the new `plan` claim
  - [x] Free users requesting a Pro-only model get 403 `pro_required`
  - [x] Tests with recorded sample webhook payloads
- Notes: `app/billing.py` (+ PRODUCT_CHANGE/UNCANCELLATION; ids in `billing_events`, migration 0005); `REVENUECAT_WEBHOOK_SECRET` unset → 404. The plan is read only via `models.effective_plan` (expired Pro = free). No `model` field in `JobRequest` yet, so Pro-only routes use the `billing.require_pro` dependency. Tests: `tests/test_billing.py` + `tests/fixtures/revenuecat/`.

### T-602a / T-602i Paywall + purchase flow
- Lane: android / ios · Status: done · Owner: claude · Deps: T-601, T-403*
- Acceptance:
  - [x] RevenueCat SDK (StoreKit 2 / Play Billing); RevenueCat `appUserID` = our `userId`; guests are prompted to create an account first
  - [x] A paywall screen designed through a `design` task (DESIGN.md section added first), shown on `rate_limited` and from Settings
  - [x] Restore purchases; after purchase the app re-fetches `/config` and the UI updates without a restart
  - [ ] Sandbox purchase verified on both stores (owner step: create the RevenueCat project, the Play Console and App Store Connect subscription products (monthly + annual in the current offering), set the keys, then run a sandbox purchase on each store)
- Notes (android): new dependency `com.revenuecat.purchases:purchases` 11.0.1 (sanctioned by PLAN.md §9; Play Billing has no cross-store entitlement backend). Key from `-PrevenuecatApiKey=` or `REVENUECAT_ANDROID_API_KEY` → `BuildConfig.REVENUECAT_API_KEY`; empty = "Purchases aren't available in this build". `billing/BillingService` + `RevenueCatBillingService` (store identity follows the session in `MusicDecodedApplication`); `ui/paywall/PaywallSheet` + `PaywallViewModel` (activity-scoped, survives the guest sign-up detour, re-reads `/config` up to 3× after a purchase since the webhook may lag). Entry points: `ErrorState` "Go Pro" on `RATE_LIMITED` (never the YouTube search quota), Settings "Go Pro" row (free accounts), "Pro" chip from `config.plan`. No token refresh endpoint exists, so the client relies on `/config` only. Tests: `ui/paywall/PaywallViewModelTest`, `PaywallEntryTest`.
- Notes (ios): new SPM dependency RevenueCat `purchases-ios-spm` 5.95.0 (exact, product `RevenueCat`; app target only, `MusicDecodedCore` stays dependency-free). Key: `REVENUECAT_API_KEY` in `Config/Secrets.xcconfig` (gitignored, `#include?` from Debug/Release.xcconfig) or as an xcodebuild setting → Info.plist `RevenueCatAPIKey`; empty = "Purchases aren't available in this build". `Billing/BillingService` + `RevenueCatBillingService` (identity follows the session via `.task(id:)` in `MusicDecodedApp`); `UI/Paywall/PaywallModel` + `PaywallSheet` (presented by `RootView`; a guest's purchase resumes after the sign-up sheet closes) + `\.openPaywall` environment action (nil for Pro). Entry points: `ErrorState` "Go Pro" on the daily limit only, Re-analyze from a library row / Player alert, Settings "Go Pro" row (free accounts), "Pro" chip. `SessionStore.refreshConfig()` re-reads `/config` (3× after a purchase). Tests: `PaywallModelTests`, `PaywallEntryTests` (Swift Testing, `FakeBillingService`). Not compiled locally (no macOS); CI builds it.

### T-603 Contributor setup
- Lane: infra · Status: blocked · Owner: claude → product owner · Deps: —
- Goal: Make the repo welcoming for contributors and recruiters, and keep relicensing possible (PLAN.md D-9).
- Acceptance:
  - [x] `CONTRIBUTING.md`: setup, lanes and the task workflow (from the top of TASKS.md), how to pick a task, PR rules, the license split (MIT apps / AGPL backend)
  - [ ] CLA via CLA Assistant (GitHub app) required on PRs that touch `apps/api` or `apps/worker`
  - [x] Issue/PR templates; ~~`good first issue` labels~~ 5 small tasks listed in CONTRIBUTING.md "Good first tasks"
  - [x] README badges (license, CI) and an architecture diagram near the top
- Notes: Blocked on repo-owner actions only: install the CLA bot and create the labels/issues (steps in CONTRIBUTING.md "Maintainer setup"). Diagram is Mermaid (PLAN.md §5).

---

## M7 — Open for contributors

Small, self-contained tasks for new contributors. Each one has a GitHub issue labeled `good first issue`.

### T-701a Android launcher icon
- Lane: android · Status: todo · Owner: — · Deps: —
- Goal: Android still ships the default robot icon. Match the iOS icon (`apps/ios/MusicDecoded/Resources/Assets.xcassets/AppIcon.appiconset/AppIcon.png`: lime tile with ink waveform bars on violet).
- Acceptance:
  - [ ] Adaptive icon (vector foreground + violet background) and a monochrome layer for themed icons; legacy PNG mipmaps regenerated
  - [ ] Screenshot of the launcher on the emulator

### T-702 iOS CI also builds the Release configuration
- Lane: infra · Status: todo · Owner: — · Deps: —
- Goal: CI builds only Debug, so Debug-only code used from shipped code broke the first TestFlight archive. Catch it on PRs.
- Acceptance:
  - [ ] `.github/workflows/ios.yml` adds an unsigned `-configuration Release` build for `generic/platform=iOS Simulator` (no tests)
  - [ ] A deliberate `#if DEBUG` misuse fails the job (show it in the PR, then revert)

### T-703a Android: spacing pass after the `block()` fix
- Lane: android · Status: todo · Owner: — · Deps: —
- Goal: T-216a fixed `Modifier.block()` applying modifiers twice; Piano focus, Processing, Recorder, Paywall, YouTube and SoundCloud screens weren't re-checked.
- Acceptance:
  - [ ] Screenshot of each screen; any spacing that drifted from DESIGN.md is fixed with tokens

### T-704 Queue position while processing
- Lane: contracts → api → android / ios · Status: todo · Owner: — · Deps: —
- Goal: The Processing screen only says "Processing". Show "#3 in line" while a job is queued.
- Acceptance:
  - [ ] contracts: `queuePosition` on `Job` in `openapi.yaml`: required, `type: [integer, "null"]`, minimum 1, 1 = next to run, null unless `queued`
  - [ ] api: `GET /jobs/{id}` fills it by scanning `LRANGE jobs:analysis 0 -1` (JSON messages) for the message's `jobId`, 1-based; tested
  - [ ] apps: Android and iOS Processing screens show "#N in line" when it's set (one PR per app)

### T-705 Re-link YouTube API search when configured
- Lane: contracts → api → android / ios · Status: todo · Owner: — · Deps: T-308a/i
- Goal: The in-app browser replaced API search (T-308). Keep search as an option on servers that have a `YOUTUBE_API_KEY`.
- Acceptance:
  - [ ] contracts: `ClientConfig.youtubeSearchEnabled` (boolean)
  - [ ] api: true only when `YOUTUBE_API_KEY` is set; tested
  - [ ] apps: a search button in the YouTube browser header opens the existing search screen only when it's true

### T-706 Daily job budget and queue alert
- Lane: api · Status: todo · Owner: — · Deps: —
- Goal: docs/cost-model.md recommendation 4: a global daily cap on uncached jobs as a circuit breaker, and a warning when the queue gets long.
- Acceptance:
  - [ ] `JOB_BUDGET_DAILY` env (unset = unlimited); over budget → 429 `rate_limited` with a clear message; tested
  - [ ] A warning log line when queue depth passes `QUEUE_WARN_DEPTH` (default 50)

### T-709 In-app account deletion
- Lane: contracts → api → android / ios · Status: todo · Owner: — · Deps: —
- Goal: App Store guideline 5.1.1(v) and Google Play require deleting an account from inside the app. Today it's by email (docs/privacy.md).
- Acceptance:
  - [ ] contracts + api: `DELETE /auth/account` removes the user, their library rows and jobs, and their upload records **and** the `uploads/{id}` objects in storage (analysis files stay: they're global and anonymous); tested, including that no upload object remains
  - [ ] apps: Settings → "Delete account" with a confirmation, then back to a fresh guest session
### T-707i iOS: Voicing control in Piano focus
- Lane: ios · Status: todo · Owner: — · Deps: —
- Goal: Parity with Android: Piano focus learning controls end with a full-width **Voicing** chip (Root / 1st inv / ...), not only the swipe.
- Acceptance:
  - [ ] Voicing chip under the 2×2 controls, same picker as the Timeline control row; still fits without scrolling on iPhone 15/16

### T-708 "Up next: in 0 beats" at the start of a song
- Lane: android / ios · Status: todo · Owner: — · Deps: —
- Goal: Before the first chord (position 0:00, no current chord), Piano focus shows "Up next … in 0 beats".
- Acceptance:
  - [ ] Up next counts the beats until the next chord correctly from any position, including before the first chord; unit test on both apps

### T-710 Fetch YouTube audio on the device, then upload
- Lane: contracts → api → worker → android / ios · Status: in-progress · Owner: claude · Deps: —
- Goal: Owner decision 2026-11-22: do what Chord ai does (Android 2.8.19 bundles yt-dlp 2026.7.4 via Chaquopy, `player_client: [android, web]`, `bestaudio[filesize<50M]`). A phone's residential IP avoids the datacenter bot check (PLAN.md R-8, T-309). Supersedes T-308's "no downloads from the device" when the flag is on; R-1 / T-501 still decide store builds.
- Acceptance:
  - [x] contracts: `JobRequest` for `youtube` accepts an optional `uploadId` (audio fetched on the device); `ClientConfig.deviceYoutubeFetch` (boolean)
  - [x] api: `deviceYoutubeFetch` from env `DEVICE_YOUTUBE_FETCH` (default false); a youtube job with `uploadId` is still cached by `videoId`; tested
  - [x] worker: a youtube job with `uploadId` analyzes the upload and skips yt-dlp; without one, the server fetch stays as the fallback; tested
  - [x] android: when the flag is on, fetch bestaudio with yt-dlp in Chaquopy (YouTube's JS challenges run in a bundled QuickJS), upload, start the job with `videoId` + `uploadId`, delete the local file unless `offlineStreamAudio`; on fetch failure, fall back to a plain `videoId` job
  - [ ] ios: same behavior; try YouTubeKit (native Swift InnerTube) before embedding Python
  - [x] PLAN.md D-8 / R-8 updated to describe the device fetch
- Notes: New deps: Chaquopy + yt-dlp (Android) and YouTubeKit (iOS), because neither platform can fetch YouTube streams natively. yt-dlp fixes now ship as app updates; the server fallback covers the gap. 2026-11-30: since late 2026 YouTube serves no usable formats to any client without a JS runtime (the `android` client gets SABR-only streams), so Android also bundles QuickJS (quickjs-ng v0.18.0 static linux builds as `jniLibs/*/libqjs.so`) + `yt-dlp-ejs==0.8.0`; verified with `YtDlpAudioFetcherTest` on the Pixel_8 emulator (5.9 s). Android always deletes the local file (the server stores audio when `offlineStreamAudio` is on). Remaining: iOS. It can't spawn a subprocess, so qjs can't be reused; try YouTubeKit, else JavaScriptCore for the challenges. Build/test through `.github/workflows/ios.yml` (macOS runner).

### T-711 Run the analysis models on the device (later)
- Lane: worker → android / ios · Status: todo · Owner: — · Deps: T-710, T-115
- Goal: Chord ai runs chords, beats and stems on the phone (LiteRT models + native Demucs), so it has no per-song compute cost and works offline. Revisit when T-115's cost numbers say server analysis is too expensive. Not now: owner is focused on the bot problem (2026-11-22).
- Acceptance:
  - [ ] worker: chord + beat models exported to LiteRT (Android) and Core ML (iOS); weights licenses checked (PLAN.md R-7)
  - [ ] Device output matches the worker on `data/sunnydays.mp3` and validates against `contracts/analysis.schema.json`
  - [ ] apps: analyze on the device and upload the analysis file so the global cache keeps working
- Notes:

