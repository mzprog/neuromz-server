# Changelog

All notable changes to neuromz-server. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The protocol it
speaks has its own number (protocol 1,
[neuromz-protocol](https://github.com/mzprog/neuromz-protocol)).

## 2.3.0 — unreleased

### Added

- Before a training job trains, the server checks that it fits in the memory
  of its device and logs the estimate by part (`message=memory`: need,
  available, free, the reserve, and the weights, gradients, optimizer state,
  tensors, work space, best epoch's copy, kept results, and the GPU memory
  taken beyond the library's count). After a GPU job's training, a
  `message=memory_used` line gives what it held, the device's free memory,
  and the memory the GPU lost beyond the library's count (now, and at most),
  to compare with the estimate.
- `[compute] gpu_reserve_mb` (64): the GPU memory left free, which the check
  now counts as taken. `[compute] gpu_uncounted_mb` (0): the least GPU memory
  to count for what the driver takes beyond the library's count, to set from
  the `uncounted_peak_mb` of a measured run.
- A job goes on after a sudden stop (a power cut, the process killed, a
  restart of the system) from exactly where its last checkpoint left it. The
  checkpoint file itself holds the job, the epoch and the mini-batch with the
  weights (and, inside an epoch, the library's position), written in one
  atomic replace, so there is no moment at which the weights and the position
  disagree. The resumed run ends with the same model, bit for bit, and the
  same loss and accuracy as a run that never stopped. A stop after a stage
  saved its result but before its end was recorded no longer trains the stage
  again: the model's file names the job and holds its result, and the job
  ends with it.
- `[jobs] checkpoint_batches` (0) and the request key `checkpoint_batches`:
  a checkpoint every N mini-batches, beside `checkpoint_every` (epochs) and
  `checkpoint_minutes`.
- `[storage] sync_writes` (true): each file the server writes (models,
  checkpoints, metadata, jobs) is flushed to the disk before it replaces the
  old one, and on Linux and macOS the folder's entry after it, so a power cut
  leaves the old file or the new one, never an empty or torn one. Before,
  nothing was flushed: after a power cut a renamed file could be empty.
- At start-up the server removes the temporary files of writes a stop cut
  short, and when a model's file is not the one its metadata describes (the
  stop came between the two writes) it describes the file again; a version
  saved by a job its metadata does not name yet becomes the next version,
  that job's. The metadata keeps the file's size and time for this
  (`file_size`, `file_stamp`); metadata without them is read as before.
- Capabilities `checkpoint-batches` and `plan-pause-failed`.
- Sizes past 2^31 − 1 (PROTOCOL.md §4.5, capability `wide-sizes`): every
  size of data the server keeps, reads or sends is 64-bit — shapes, rows,
  samples, parameters, mini-batches, a window's size, stride and horizon,
  a generation's length and context, sample indices, a job's `limit` and
  `sample` — and read whole from a request (a shape past what its bytes hold
  is refused as the shape it is, before anything is allocated for it). A
  client says `"wide_sizes": true` in its HELLO when it reads such sizes
  whole; to a client that does not (NeuroMZ 2.2 and older 2.3.0-dev
  programs), an answer, a stream's head or END, or an event that would
  carry one is refused instead with `payload_too_large`, naming the size
  and what the client lacks ("the client's HELLO did not say wide_sizes";
  round 5c's text said it needed NeuroMZ 2.3 or later, which read wrongly
  from a 2.3.0-dev client; a subscription ends with it). A request that changes something (`models.create`, `set`, `step`,
  `grow`, `import`, a job, a setting, …) from such a client is refused
  before it changes anything when it carries such a size itself or when
  its answer would: a refused request leaves the server as it was.
  Everything within 32 bits works as before with every 2.x client.
- `tests/compat_2_2.sh`: a data folder made by a 2.2.0 server (models with
  saved versions and checkpoints, a grown model, datasets, plans paused and
  stopped in the middle, failed and cancelled jobs) read by this one: listed
  as before, the same predictions, the files unchanged, the plans run to
  their end. The integration test's `--only crash_resume` stops the server
  at each point of a checkpoint's and a result's write and checks the run
  against one that never stopped (`NMZS_IT_DEVICE=cuda` for a GPU).
- New keys for what were fixed numbers, with those numbers as defaults:
  `[network] listen_backlog` (128) and `shutdown_wait_s` (15), `[auth]
  max_lockout_s` (86400, the longest lockout) and `failure_records` (1024),
  `[compute] idle_check_s` (10), `[storage] sweep_s` (60) and
  `partial_upload_hours` (24), `[jobs] stop_wait_s` (10).

- (round 5e) A plan's parts are cut when their stage runs (capability
  `split-on-demand`): the server cuts a stage's part from its dataset just
  before the stage reads its data and deletes it once read, so a split
  dataset takes its own size and one part on the disk (it took twice its
  size: the file and every part). The parts are cut where they were (line
  ends, CSV rows with the header in each part). A stage stopped in the middle
  cuts its part again when it runs again; one read ahead into memory for the
  next stage is not cut twice. Plans and parts made by an older server
  (`NAME.p001`) run as they were made. Replacing a dataset whose parts a
  plan's stages still have to cut is `conflict`.
- (round 5e) `datasets.delete` takes several names and patterns (`names`,
  `NAME*`: every dataset whose name starts with NAME; `*` alone is refused,
  and so is a pattern whose datasets belong to more than one model) or models
  (`models`: the datasets that trained or validated them; one another model
  uses is kept and unlinked). A dataset deleted takes its old parts with it,
  and only a waiting or running job that reads one blocks. `datasets.truncate`
  deletes every dataset of a project when no job of it waits or runs. A
  dataset says the models it trained (`models`), linked as jobs train and
  once from the kept job records at the first start.
- (round 5e) Deletes say what they really free (capability `delete-preview`):
  `models.delete`, `datasets.delete` and `datasets.truncate` answer `listed`,
  `freed` (measured on the disk: a file with a second name, a parsed copy
  another dataset shares, a file registered by its path free nothing) and
  `kept`, why bytes stay. `dry_run` deletes nothing and says what would go
  and which jobs would stop it. `models.delete --latest` says that it frees
  little: the model becomes a copy of its newest version, which stays. A file
  that could not be removed (another program holds it open, on Windows) is
  tried again at every sweep and counted in `server.info`'s
  `storage.left_bytes`.
- (round 5e) Older versions keep their weights only (capability
  `weights-only-versions`, `[storage] version_optimizer_state`, `newest` by
  default, or `every`): when a newer version is saved, the older ones (not
  the model, its newest version or `MODEL@checkpoint`, and never one a
  waiting or running job names) are rewritten without the optimizer's state,
  a third of their size with Adam. A model of 5 versions (66,561 weights,
  Adam) takes 2.55 MiB instead of 4.59 MiB. A job that trains from such a
  file starts the optimizer from zero and says so (`optimizer_state`,
  `notes`, a `note` event, the log).
- (round 5e) `[limits] max_payload_values` (262144) and `max_payload_depth`
  (32): what one request may hold, said in WELCOME (capability
  `payload-limits`). An answer stays within what the client's HELLO says it
  reads, the old 262144 values and depth 32 when it says nothing.

- (round 6a) Messages past the limits are split (capability `split-messages`,
  PROTOCOL §8.4): to a client whose HELLO says `split`, a request, answer or
  event larger than the other side's payload limits goes as a head, DATA
  frames and an END with its size and SHA-256, and is joined on the other
  side. `jobs.list` of a job that holds more than a payload no longer fails.
  The joined message is bounded only by the memory check and `max_depth`. A
  client without `split` (round 4a and older) gets `payload_too_large` as
  before.
- (round 6a) `models.tokenize` (capability `tokenize`): how the model's
  tokenizer cuts a text, each token's id, bytes and label, and the count.
- (round 6a) The vocabulary's review (capability `vocab-review`):
  `models.vocab` lists a model's tokens by pages (its id, text, parts,
  whether required or special, the rules and the dataset it was learned
  from, and whether it can still change), and `models.vocab_remove` removes
  tokens (with those built on them), fills the places with the next merges
  from the same data and saves a new version; `dry_run` lists what would go.
  It is refused, saying why, for a model that has trained.
- (round 6a) `models.list` and `models.describe` give each model's `kind`, and
  a text sequence model's `context` (capability `model-summary`). Models of
  an older store are described again in the background at start.
- (round 6a) `batches.pause` and `batches.resume` (capability `batch-pause`):
  a plan pauses after its running stage and waits until resumed; a batch
  gives its `paused` count. A plan's items give their whole `version`
  (`model@stage1`).
- (round 6a) Projects give their use by kind (`usage_detail`: models,
  datasets, the rest), `last_used` and a `description`, set by
  `projects.create` or `projects.set` (capability `project-info`).
- (round 6a) A job that validates on several datasets gives each one's loss
  and accuracy (`val_losses`, `val_accuracies`) in its epoch events, progress,
  result, history and record (capability `val-per-file`).
- (round 6a) Fixed counts are options (capability `count-options`): predict's
  `top` (10), test's `confusion_max` (100), and a training job's
  `health_rows`, with `[jobs] health_rows` (256) as its default.
- (round 6b) Step-by-step generation (capability `predict-ids`):
  `models.predict` takes a text model's sequence as `ids` (a bin of int32)
  instead of `text`, so a client sends the prime once and then the ids it got
  back with the chosen unit appended. A text model's answer carries the
  sequence used (`ids`) and each next unit's `id`, raw `bytes` and visible
  `label`; `special` reads a special token's text as that token. The list is
  the library's (`nmz_net_next_units`), the same as a program's own model
  gives; `top` has no bound but the vocabulary. An empty text or sequence
  begins after the model's end of a text (`nmz_net_end_unit`), as generation
  begins from an empty prime, so a client need not download the model to
  find it; a model with none refuses it in a sentence. An id outside the
  vocabulary and ids that are not whole int32 values are refused in a
  sentence. Every `models.predict` answer carries the stored model's
  `revision` (an opaque str of its creation, its version and the store's
  write count, all kept in its metadata), which every write of the model
  changes, so a client building a text step by step sees the model change.
- (round 6d) Retrieval (capability `collections`): `models.embed` (a text's
  embedding from a text model, mean or last pooled, length 1, on the request's
  device) and collections of texts and their vectors in a project, kept as
  datasets are: `collections.create`, `.list`, `.describe`, `.sources`,
  `.items`, `.add` (texts embedded at once), `.upload` with `.upload_offset`
  (a resumable upload whose `collect` job cuts the file into chunks of the
  model's tokens, embeds a batch of `[collections] batch_tokens` together
  (the library's batched passes) and adds it as one write, with progress in
  bytes; a cancel keeps what it added, the server's stop interrupts it and it
  goes on after the restart from its last recorded place, no chunk twice; the
  file stays with the job until it succeeds, so a retry goes on too; its
  object says `done`/`total` bytes, `chunks` and `added` so far, and its live
  `batch` events the same — the live `batch` events of predict and importance
  jobs now carry their `done`, `total` and `unit` too, not a train's keys at 0;
  each batch is checked against the quota of the collection's owner and
  project first, as `collections.add` is, with the texts' and sources' bytes
  and the index nodes counted),
  `.remove` (ids, or a source), `.search` (cosine similarity, exact below
  `[collections] hnsw_min_items`, through the library's HNSW index from it on,
  `exact` to ask; the index is built, rebuilt after removals and loaded from
  its file by a thread of its own that holds the collection's lock only to
  begin and to swap it in, so searches go on, exact meanwhile (the old index
  during a rebuild), adds go on and are put in before the swap; one
  collection's index at a time, linked by the library's threads, `[server]
  cpu_threads`; a collection's `index_building` says it) and `.delete` (patterns, `dry_run`; owner, project owner or
  admin; `conflict` while a collect job writes one). Each collection is its
  model's: adding or searching with the model once it makes other vectors
  (another size or tokenizer) is refused in a sentence. Files live in
  `[collections] dir` (default `datasets_dir/.collections`), one folder per
  project: NAME.nmzc, its index NAME.nmzc.hnsw and NAME.meta.json (the counts,
  so a listing opens none); an open collection is kept (a reader-writer lock:
  searches run together, a write alone) and closed after `idle_minutes`
  unused. They count in the quotas, `storage.usage` (`collections`, the part
  of `datasets` they take, so `used` stays the sum a round-4a client adds up)
  and a project's `usage_detail`; a project with one is not empty, and its
  forced delete deletes them. New settings `[collections]`: dir,
  hnsw_min_items, hnsw_m, hnsw_ef_construction, hnsw_ef_search,
  hnsw_rebuild_removed, compact_removed, chunk_tokens, chunk_overlap,
  search_k, batch_tokens, idle_minutes; `server.info` says them. `models.set` takes a text
  model's RAG layout (`context_layout`, `context_item`, `context_k`), stored
  in its file.
- (round 6c) The network explorer (capability `explore`, read permission):
  `models.stages` lists the model as stages (the library's, read from the
  model's structure), `models.stage_weights` sends one slice of a stage's
  weights and biases, read from the model's file at its place (only the
  slice's bytes are read: a model of many gigabytes is never read whole for
  it), and `models.stage_values` runs one pass over a text, its ids or an
  input on the request's device and sends only the asked units' Input, Z and
  A at one position. Each answer carries the model's `revision`, as
  `models.predict`'s. What an answer holds is checked against the memory
  first, and the pass has the library's check.

### Changed

- (round 6d) `models.stage_values` answers the position it read for every
  model: a numeric model's `pos` −1 came back as −1. Each item of `values`
  says its `pos` too (the library's `nmz_net_stage_values_at`).
- (round 6c) A 0x00 byte is kept where texts are read, as it is where they are
  written: a training job's `sample` prime (in the job, its record on disk, and
  after a restart), `models.generate`'s `prime` and its `new_only` check of
  whether the model or its dataset already knows an item (compared with the
  text's length: a text was cut at its first 0x00 byte), a chat turn's `prime`
  (a bin with a 0x00 byte was refused; it is the conversation, read whole) and
  `models.predict`'s `text`.

- (round 6b) Generated text keeps its bytes past a 0x00 byte (a byte-level
  BPE model can write one): `models.generate`'s texts and items, and a
  training job's samples (its events, `jobs.status` and its record on disk)
  are written with their lengths, not cut where `strlen` stopped.
  `models.generate_stream` and chat turns sent every byte already.
- (round 6b) A text model's `models.predict` reads the last context window of
  a text longer than the model's context (it fed the whole text, which a
  Transformer could not read past its window), and its probabilities are the
  softmax of the last position's logits at temperature 1, the same as the
  program's own models give (the server's own top-N code is gone).
- (round 5e) `[limits] max_page` may be less than 1000, and the server starts
  with it: a list's `limit` above it gets a page of `max_page` items with
  `next` (it was refused, "limit is 1 to N"), and `server.info` says it as
  `limits.max_page`. A client of round 4a or older (its HELLO without
  `wide_sizes`) keeps its page of 1000. A `limit` below 1 is refused as
  before.
- (round 5e) A waiting job's `after` names the waiting job just before it on
  its model, else the one running (it named the running one first). Every
  stage of a plan named the stage running then, and a client that followed a
  stage by its events kept that name: stages 67 and 68 said "after j1804"
  while j1808 (stage 66) ran.
- A training job that fails while training jobs wait behind it on its model
  (the rest of a plan) is paused with the failure as its reason ("paused: it
  failed (internal): … (`jobs resume ID` runs it again, `jobs cancel ID`
  cancels it and the jobs after it)") instead of failing and cancelling every
  later stage, so one failure no longer loses the plan. `jobs resume` runs it
  again, from its last checkpoint when it has one (or ends it with its result,
  when that was saved before the failure); `jobs cancel` cancels it and the
  jobs after it. A job with nothing behind it fails as before.
- A checkpoint by the clock (`checkpoint_minutes`) or by the mini-batches is
  no longer written after a job's last epoch, where the job's own save
  follows at once (`checkpoint_every` still writes one there).

- A training job that does not fit, while training jobs wait behind it on
  its model (the rest of a plan), is not failed any more: it waits paused,
  saying what it needs and what is available ("paused: it needs 1234.5 MiB
  of the GPU's memory and 1000.0 MiB is available (`jobs resume ID` runs it
  again)"), and the jobs after it wait behind it, as they were. Before, it
  failed and every later stage of its plan was cancelled. `jobs resume` runs
  it again; `jobs cancel` cancels it and them. The same holds for a job that
  runs out of memory while it trains. A job with nothing behind it still fails
  with `out_of_memory`, with the same message. Beside other GPU jobs, a job
  out of GPU memory still waits for the GPU to be free and runs once more.

- A training job of one epoch, such as each stage of a plan with
  `--epochs 1`, does less work. It makes no second pass over its training
  data to measure the loss and accuracy: they are measured as it trains, and
  its result says so (`measured_in_training`, in the result and the epoch
  event). With validation files it keeps no copy of the best epoch's weights,
  because its only epoch is the best one. The saved model, the checkpoint and
  the validation are the same as before. In the job's file the key is written
  only for such jobs, so other jobs are stored exactly as before, and older
  files read as before. Jobs of more epochs are unchanged.
- The log's timing line for a training job also gives `evaluating_s` and
  `validating_s`, the time of the passes that measure its epochs, and
  `train_host_mb`, the library's host memory the training took at its peak.
- No fixed limits beyond the protocol's and the formats': the keys lost their
  upper bounds but an int's (`max_frame_mb` keeps 4095, a 32-bit frame
  length; `upload_zstd_window_mb` 2048, zstd's window), and a request's
  window size, stride and horizon, generation length, top_k and context,
  test and predict sample indices, diffusion steps, a predicted text's
  length, `options` and `args` (any number, any length), a batch's label,
  datasets.derive's columns (were 4096), an image of an images.upload (up to
  the call's 256 MiB) and a stage's number have none but an int's.
  `[storage] dataset_roots`, `bind` and the retention keys take any length; a
  config line any length. Paths up to 4096 bytes (Linux's `PATH_MAX`; were
  1024) are refused when longer, never cut.
- (2.3.0, 64-bit sizes) The size keys are 64-bit and have no upper bound:
  `max_message_mb` (was at most 4096), `max_ram_mb`, `max_vram_mb`,
  `gpu_reserve_mb`, `gpu_uncounted_mb`, `model_cache_mb`,
  `dataset_cache_mb`, `quota_per_user_mb`, `checkpoint_batches`,
  `split_mb`, `split_rows` and `[trace] max_events`; the request keys
  `checkpoint_batches` (was at most 10^9), `models.parameters`'
  `max_columns` (was 10^9), `models.set`'s `length` (was 10^8), a job's
  `limit` and `sample` (were 2×10^9) and `models.survival`'s ids (were an
  int's count) have none. `models.parameters`' stream keeps its u32
  layout while every number fits; with a dimension of 2^32 or more it
  carries rank, shape and columns kept as u64 and its head says
  `"wide": true`, and `models.survival`'s `n_keep` is int64 with
  `"wide": true` past 2^31 − 1 units (PROTOCOL §4.5), for a client with
  `wide_sizes` only. The
  files the server writes (jobs, events, metadata, model program data) keep
  their format: numbers are written as they are, so a 2.2 or an older 2.3.0
  server reads them while the sizes fit 32 bits.
- (2.3.0, no fixed limits, round 5c; capability `no-fixed-limits`) Tags,
  validation datasets and an import's files have no fixed number, and names,
  tags, a version's label and the HELLO's client name and version no fixed
  length (they were 4 tags of 24 characters, 1-64 validations, 1-16 files,
  names of 1-64 characters, a label of 24, 64 and 32 bytes). A name that
  becomes a file name (a model, a dataset, `MODEL@LABEL`, a project, a user)
  is bounded by the file system's limit for a file name in its folder, less
  what the server adds to it, and a longer one is `invalid_name`, saying how
  long it is and how long it may be there. Also gone: `checkpoint_every` and
  `checkpoint_minutes` (100000), `sample` and `sample_length` (4000),
  importance `repeats` (1000), `models.test` `batch` (10^6), the 100000
  samples of `models.predict`, and a view's ints (10^9): the memory check is
  the only guard. Data folders of older servers read as before; the token
  names, the job's tags and the client's name are text of any length in
  memory. Counts, page limits, event ids, versions and sequence numbers are
  `int64_t` (`long` is 32-bit on Windows).
- (2.3.0, no fixed limits, round 5d) The rest of the fixed limits: a list's
  page is `[limits] max_page` (1000, as before, and at least 1000: older
  2.x clients ask for 1000 items in one request and some read one page
  only, so the server does not start with less, saying why; the client
  reads a page within a payload's 262144 values), the sample texts a job keeps `[jobs]
  kept_samples` (10; 0 = every one), how long a batch announced with its
  number of jobs keeps its room `[jobs] batch_reserve_s` (600 s), and the
  tries of a names model for distinct items `[limits] generate_attempts` (50
  an item). Gone (the memory check is the only guard): the 10000 datasets of
  a job, the 100000 jobs of `batches.create`, an import path's depth of 4,
  the 10000 images and 256 MiB of an `images.upload` (it now reads one image
  at a time, each checked against the memory available) and of an
  `images.missing`, the 1024 images of a diffusion model's `models.generate`
  (`max_generate_count` is its limit), the 16 stop texts of a generation
  (the library takes any number), `repetition_penalty` at most 100 and a
  diffusion `guidance` at most 100 (any finite value from 1, and from 0), an
  image model's `noise` at most 255 (any finite sigma above 0), `temperature` at most 1000 (any finite
  float above 0), and the 32 owners a pass of the held jobs remembered as
  not fitting (past them, each was asked again). A plan's header rule reads
  a CSV field of any length, as the library's (a number of 64 characters or
  more made a first row of data a header). A user's name of any length is
  whole in a `forbidden` message (it was cut at 300 bytes) and a size's key
  in a `payload_too_large` one (it was cut at 39). An older server still
  refuses past those limits.
- A running job's progress (each epoch, each sample text) is written to its
  `ID.progress` without waiting for the disk; `ID.json` is synced at every
  change of state and with every checkpoint, as before. A job of many short
  epochs no longer waits for the disk after each one (5 000 epochs of 4 rows:
  10.9 s before, 0.8 s now on the laptop). After a crash the newer of the two is read (a count of writes
  says which; an older server's `ID.json` has none and is read alone), and
  the checkpoint, which holds the job's position itself, is where it
  resumes.
- The systemd unit, the README and the waits' help say how to give systemd
  more time to stop the server than `TimeoutStopSec`'s 60 s when
  `shutdown_wait_s` and `stop_wait_s` are made longer (a drop-in from
  `systemctl edit`).

- (round 6a) Error messages are plain sentences: no error names, op names or
  PROTOCOL references (bad_request still names the request's keys).

### Fixed

- (round 6d) A round-4a client lost capabilities it knows: it keeps the
  first 1023 bytes of the list (joined by commas), and the capabilities added
  since (round 5e on) were written in the middle of it, so the ones after
  them (generate-settings, chat, users, projects and more) fell off its end
  and, for one, `generate` of a round-4a CLI was refused ("no capability
  generate-settings"). Round 4a's capabilities come first again, in their
  order (1009 bytes), the newer ones after them; `server_it --only round6d`
  checks it.
- (round 6a) A BPE model's `--sample` broke `jobs.list` as a whole: a text
  that stops inside a character (the model's tokens are bytes) went out as a
  str that is not UTF-8, and a client refused the whole answer, the job's
  sample events and its progress. Every str the server sends is valid UTF-8
  now (the protocol's writer puts U+FFFD for each bad sequence), and so are
  its records, events, logs and models' descriptions; the records, events,
  results and descriptions an older server kept with bad bytes are read and
  sent repaired.

- (round 6a) Scheduling grew with the queue: each worker's pass asked, of
  every queued job, which earlier job on its model it waits for, by a pass
  over every job (n^2 under the jobs' lock, which held back the submits),
  and so did `jobs.list` for each job's `after`. With 2000 queued jobs a
  submit took 75 ms (Release) and up to 600 ms (sanitizer build), and the
  queue took minutes to start. Now each pass works that out for every job at
  once (sorted, n log n), reads each user's and project's running jobs once,
  and takes the held jobs oldest first from one sort (the reasons stay the
  same): a submit takes about 7 ms whatever the queue holds.

- (round 5e) A fresh start hung: the links' backfill took the jobs' lock
  that the start held (a build of this round only).
- (round 5e) `jobs.retry` of a job of several datasets kept the content's
  hash of the first one only.
- (round 5d) An `ID.progress` left in the jobs folder by an older server
  (which deleted its job and kept the file) was read at the next start as a
  later job given the same id, when that job ended before it wrote its own
  progress: after a restart it showed as the deleted job (another model,
  another state). The start now uses `ID.progress` only when it is the same
  job as `ID.json` (the same id, sequence number, creation time, type,
  project, owner and model) and removes one that is not, and a new job
  removes an `ID.progress` of its id before it writes its record. README:
  what to do when going back to an older server (delete the jobs folder's
  `*.progress` with the server stopped, before the older one starts).
  `tests/downgrade.sh` runs a job, stops this server suddenly and cleanly,
  deletes the job on an older one, and checks both.

- With several jobs training at once, each one's `train_host_mb` log line
  gave the highest host memory of all of them together (one counter for the
  process). Each job now counts its own.
- A finished job's loss and accuracy read back after a restart were rounded
  to a float (0.6 came back as 0.600000024). The job's file now keeps every
  digit of its result, and reads both kinds of file as written.
- With queued GPU steps, a checkpoint inside an epoch held the weights one
  mini-batch ahead of the position it recorded (the library's fix).
- After a restart that followed a clean stop in the middle of a plan's
  stage, the stage queued after it failed with "model … is being trained by
  job …" (2.2.0 too): the stopped stage now goes back to the queue first,
  and the stages after it wait for it. This is the stop before an upgrade.
- After a restart, a plan whose first waiting stage had not started (paused,
  or waiting its turn) failed that stage with "model … is being trained by
  job …" and cancelled the rest, because its last stage claimed the model
  first. The first waiting job of each model now claims it first.
- A paused job stays paused after a restart. The job's file kept the pause,
  but the server did not read it back, so the job started.
- The integration test's crash tests failed on a machine with a GPU (4
  checks of the stage that fails in the middle): a job of the fuzz test (a
  `jobs.train` of 5 000 epochs, device auto, tens of seconds on the GPU)
  still ran beside them, and its mini-batches counted in `NMZS_TEST_FAIL`'s
  point, which is the server's, not a job's. The crash tests now first
  cancel every job that has not ended and check that none is queued or
  running.
- Cancelling a training job (or its failing) cancelled every later training
  job on its model, also another user's that the one cancelling may not
  cancel. Only the same owner's later training jobs on the model go with it
  now (the rest of a plan, a curriculum); other users' jobs run on the model
  as it is.
- `models.grow` takes any `add` of 1 or more (it stopped at 1000): the
  memory the new blocks take is the only bound.
- `models.rename` gave each record of the model its own time, one after the
  other. When a second ended meanwhile, an older saved version could come
  out newer than the newest, and `models.delete` with `latest` then went on
  from it. All the records of a rename get one time now. (Seen in NeuroMZ
  Lab's tests about 1 run in 10.)
- The server is built with the same commit of neuromz-protocol (f28f91f) as
  the program and the layer.
- Text the server cut at a buffer's size is whole: error messages (700
  bytes; a long one is shortened only to fit the client's frame, where it was
  not sent at all), a job's reasons and its configuration line (a long
  `lr_steps` was cut at 599 bytes, and an `options` value of 63 bytes or more
  refused), `models.set`'s settings, the HELLO's client name (40 bytes), an
  unknown operation's name (47; one of 48 bytes or more was called a missing
  "op"), the log's quoted values (511), layer descriptions, token labels,
  datasets.derive's column names (255, so long names alike in their first
  255 were "repeated"), config errors and warnings (past 4 KiB they were
  dropped). A CSV header longer than 64 KiB is whole in every part of a
  split. `--create-admin` reads the whole password (it was cut at 511 bytes,
  and the account then had another password), `--set` takes any number of
  keys (past 64 it exited without a word), and chat counts a user of a
  64-character name as that user (the name was cut at 63). Files are read
  whole (jobs, events, batches, metadata, accounts, tokens, the config, a
  `new_only` list), a registered dataset of 4 GiB or more gets its SHA-256
  (it is hashed as a stream), output accuracies past 256 outputs are given,
  and a directory's entries with paths over 1100 bytes are no longer skipped.
- To a client before 2.3 (no `wide_sizes`), `jobs.list` refused the whole
  list when one job had a size past 2^31-1; it lists every job now, that one
  without the sizes it cannot read (PROTOCOL §4.5). `jobs.retry` refused a
  job whose last run went past 2^31-1 mini-batches though the retried job,
  from the start, fits: it checks the job as the retry makes it.
- A plan's first stage could start, and be refused for memory, before its
  later stages were queued; it then failed alone, and the plan was
  cancelled, where it should wait paused with the stages behind it (seen as
  a flaky `t_memory_plan` under the sanitizers). No stage of a plan starts
  now until all its stages are queued.

### Tests

- (round 6d) `server_it --only round6d`: `models.embed` as a reader equal to
  the library's vector on the downloaded model (both pools); collections
  created, added to (a 0x00 byte kept, a bad byte as U+FFFD in the answer),
  searched (the library's scores, best first), a file collected (the
  library's chunks exactly, progress in bytes), its items and sources; a
  resumable upload cut in the middle and resumed (`upload_offset` says what
  the server holds; the job reads the whole file); a
  restart with collections present and an index from 50 items on (searches
  exact while its builder runs, then through it, `index_building` false; the
  same nearest as exact); a collect job stopped by the server's stop going on
  after the restart with each chunk once; a model grown since refused;
  remove, storage usage (the project's `usage_detail.collections` the sum of
  the listed collections' sizes before and right after an add, `usage` the sum
  of its parts, a quota the collections fill refusing an add), a collect job's
  progress between its start and end in its status and its subscription's
  `batch` events, delete with a dry run; a numeric model's
  `stage_values` pos; generate's `new_only` with a 0x00 byte in an item of the
  dataset. With `--conformance` the suite runs after it on the same server
  (round 4a's suite passes with the collections and collect jobs there).
- (round 6c) `server_it --only round6c`: the explorer's three operations as a
  reader (the stages, a weights slice and a text's values equal to the
  library's on the downloaded model), a training job's sample prime with a
  0x00 byte whole in the job and after a restart, and a chat turn's prime with
  one. The test's tokens file carries the reader of a 250-character name only
  for the runs that use it (the whole run and `--only no_fixed_limits`), so
  `--only conformance` starts a round-4a server, which refuses a name that
  long. The unit labels and bytes that `models.tokenize`, `models.vocab`,
  `models.predict` and `models.stage_values` send come from one copy of their
  helpers (the library's `nmz_net_unit_bytes`).
- Sizes past 2^31 and 2^32: the configuration's 64-bit keys, the sizes an
  answer notes and the refusal (unit test); a mini-batch of 2^32 + 5 rows
  read whole and answered to a client with `wide_sizes`, refused with
  `payload_too_large` to one without (and what fits in 32 bits answered on
  the same connection), sample indices past 2^31 and 2^32 never cut, and a
  job whose file holds sizes past 2^32 read whole after a restart, its status
  and subscription refused to a client without `wide_sizes` (integration).
- No fixed limits: 100 tags of 300 characters, an `as` of 100, 200
  validation datasets, an import of 40 files, a model's name of 200
  characters, and one of 300 refused with its reason (conformance); a
  HELLO's client name of 300 bytes and version of 200, logged whole
  (integration). `jobs.list` and `jobs.retry` to a client without
  `wide_sizes` with jobs past 2^31-1 mini-batches. A job of 5 000 epochs
  whose server would end at the 40th synced write of the running job's file
  (`NMZS_TEST_CRASH=job_sync:40`) ends, and reads back after a restart. The
  plan of `t_memory_plan` made with 1.5 s between its stages
  (`NMZS_TEST_PAUSE=plan_stage:1500`). The systemd unit's `TimeoutStopSec`
  against the example's waits (`service_timeout`). `--only` runs
  `epoch_sync`, `no_fixed_limits`, `wide_sizes` and `memory_plan` alone.
- `NMZS_TEST_PAUSE=POINT:MS` waits MS milliseconds each time the server
  reaches POINT (tests only, as `NMZS_TEST_CRASH`, `NMZS_TEST_FAIL` and
  `NMZS_TEST_STOP`); the rename test pauses at each record it writes.

## 2.2.0 — 2026-12-21

### Release notes

**New**

- Diffusion (text-to-image), image-output (denoising) and image-text
  models; PNG images kept by SHA-256 (`images.missing`, `images.upload`);
  `resize` fits an image of another size instead of refusing it.
- Training plans: data larger than `jobs.split_mb` (10) or
  `jobs.split_rows` (10000) is cut into parts and trained as a chain of
  stages with one learning-rate schedule.
- `--accumulate N`, a sample after each epoch, checkpoints every
  `jobs.checkpoint_minutes` (30) also within an epoch, a running job's
  phase and a waiting job's `after`.
- `models.grow`, `models.copy`, `jobs.prune`, `models.test` `batch`, and a
  block's attention mode (`W:attn=causal|full|prefix`).
- `[limits] max_generate_count` (64): the most texts or images one
  `models.generate` may ask for.

**Changed**

- A job interrupted by a stop or a crash goes on from its checkpoint; a
  training job running when the server stops resumes when it starts
  again.
- Training always updates the model it trains, as a new version,
  whatever `save` says: no more `NAME.jID` copies. `output_model` trains a
  copy.
- With validation the best epoch's weights are kept.
- Class labels are matched by name to the model's classes; an unknown
  label fails the job with its name.
- Importance jobs run a group at a time; a cancelled job keeps the groups
  finished.

**Fixed**

- After a restart, a job that was running takes its model back before
  the jobs queued behind it.
- A failed or cancelled GPU job gives its device memory back; the memory
  pre-check counts data kept on the device.
- A predict job without `targets` ignores the columns that are not
  inputs.

**Upgrading**

- The protocol is 1.2: 2.2 programs and servers say "1.2" to each other,
  "1.1" with 2.1 and "1.0" with 2.0; what 2.2 adds is announced as
  capabilities.
- Training a model updates it as a new version, whatever `save` says;
  `NAME.jID` copies are no longer made, and `output_model` trains a copy.
- An interrupted job goes on from its checkpoint; `jobs.retry` still runs
  it from the start.
- New configuration keys, with their defaults: `[limits]
  max_generate_count = 64`, and in `[jobs]` `split_mb = 10`,
  `split_rows = 10000` and `checkpoint_minutes = 30`. A `models.generate`
  `count` above `max_generate_count` is refused at once.

### Every change

#### Changed

- A job interrupted by a stop or a crash goes on from its checkpoint, not
  from its start (`jobs.retry` still runs it from the start).
- Training always updates the model it trains, as a new version, whatever
  `save` says: no more `NAME.jID` copies, and a plan of stages on a stored
  model with `save=client` chains. `output_model` trains a copy.
- With validation the best epoch's weights are kept.
- Class labels are matched by name to the model's classes for every job and
  `models.test` (a file numbers its labels as they first appear in it); an
  unknown label fails it with its name (capability `class-match`).
- Importance jobs run a group at a time with all its repeats; a cancelled
  job keeps the groups finished (capability `importance-groups`).
- `models.test` gives no confusion matrix for several bce outputs.

#### Added

- `[limits] max_generate_count` (default 64): the most texts or images one
  `models.generate` may ask for. A larger `count` is refused at once
  (`invalid_argument`: "count 65 is more than this server allows
  (max_generate_count 64): use a smaller --count"); generation runs while the
  request waits, on one of the server's threads. Generation as a job is for
  2.3.
- Diffusion models (capability `diffusion`): a `text,image` csv, each row
  read with a random step and noise drawn from `noise_seed`; `models.test`
  the mse of the predicted noise; `models.describe` `diffusion`;
  `models.generate` `prime`, `steps`, `guidance`, `seed` and `count` return
  the images as PNGs (`kind` `images`). Such a model trains without `noise`.
- Image-output models (capability `image-output`): `noise` and `noise_seed`
  where their data is read (training, validation, `models.test`), PSNR in
  epoch events and job results, `models.test` `psnr` and `input_psnr`,
  `models.describe` `image_output`, `models.generate` returns a PNG. A
  `jobs.train` without `noise` is refused when it is submitted, with the
  CLI's message (`--noise N`), not when the job starts.
- Image models (capability `image-text`): `images.missing` and
  `images.upload` keep a project's PNG images by SHA-256 (checked against
  it); an image model's CSV names them `sha256:HEX` and trains, tests and
  validates on them; `models.describe` `image`; `models.generate`,
  `generate_stream` and `chat.turn` take `image` (a PNG's bytes). `resize`
  (in the train, test, predict and generate requests): an image of another
  size fitted instead of refused.
- A block's attention mode (`W:attn=causal|full|prefix` in `models.create`):
  saved with the model and shown in its description and `line`; a model
  with `attn=full` blocks refuses `models.generate`, chat and a training
  job's `sample` (`invalid_argument`, naming the blocks).
- `models.grow`: Transformer blocks added to a model, its outputs unchanged
  and its optimizer state kept: a new version, or a new model with
  `new_name` (capability `model-grow`).
- Training plans (`train-plans`): `jobs.train` `stages` and `split`. Data
  larger than `jobs.split_mb` (10) or `jobs.split_rows` (10000) is cut into
  parts (`NAME.p01` ...) and trained as a chain of stages, one batch; the
  stages share one learning-rate schedule; stage numbers go on from the
  model's last `@stageN`.
- A training job running when the server stops resumes from its checkpoint
  when it starts again (`resumed` in the job).
- `--accumulate N`; a training result's `batch_size` and `accumulate`.
- `jobs.train` `sample`: a short continuation after each epoch, kept with
  the job and sent as `sample` events.
- A waiting job's `after`: the earlier job on its model it runs after.
- `models.copy`: a model or a saved version as a new, writable model.
- `models.test` `batch`: the rows evaluated in a pass; without it, passes
  that fit the memory (the confusion matrix's too).
- A running job's phase: training, evaluating, validating, saving.
- Checkpoints every `jobs.checkpoint_minutes` (default 30), also within an
  epoch.
- Jobs of a model deleted or replaced since are marked `model_gone`.
- Generation stops on ABORT and says when it goes past the window.
- `jobs.prune`: finished jobs deleted now, by model, tag, state or age, and
  the batches they leave empty; `dry_run` (capability `jobs-prune`).
- A running importance job's `partial`: the groups finished so far.
- `val_output_accuracy` in epoch events and `output_accuracy` in
  `models.test` (capability `output-accuracy`).

#### Fixed

- After a restart, a job that was running takes its model back before the
  jobs queued behind it: the next stage of a plan could take it first, run
  on the older weights, and leave the interrupted one for `jobs.retry`.
- A failed or cancelled GPU job gives its device memory back.
- The memory pre-check counts data kept on the device.
- A predict job without `targets` failed on a file with more columns than
  its inputs: they were taken as targets. They are ignored now.
- The integration test's label buffer is large enough for gcc's
  `-Wformat-truncation` at `-O1` (the sanitizer build stopped there).

## 2.1.0 — 2026-12-13

### Release notes

**New**

- Chat sessions, imports (GGUF, PyTorch, ONNX, safetensors), model renames
  and saved versions, job tags, several validation datasets, dataset
  derivation, and the attention and gate views computed on the server.
- Requests and answers of any size (protocol 1.1).
- Uploads stream to disk as they arrive, and downloads stream from the
  file: the server's memory no longer grows with a model or a dataset.

**Changed**

- No fixed memory limits: a model, a job or a view that does not fit is
  refused before it starts, after the server gives back what it keeps
  idle. `[limits] max_layer_size`, `max_dataset_memory_mb` and
  `max_upload_mb` and `[storage] max_model_mb` are gone; the storage quota
  is the only limit on what is stored.
- Nothing is deleted by default: retention is `keep` and finished jobs stay
  until deleted.
- Presets are the program's: the server takes a preset's arguments.
- New models start from random weights.

**Fixed**

- Uploads to a busy disk no longer look like a lost connection to a 2.1
  client; the teaching views compute as the program's do.
- WELCOME, `health`, `server.info` and `server.capabilities` say the
  protocol version the connection speaks (1.1 with a 2.1 client, 1.0 with
  a 2.0 one); they said "1.0" to every client.

**Upgrading**

- Transformer blocks of width 128 or more written without `heads=` now
  get more heads, one per 64 of the width (256 → 4); the parameter count
  is the same, and stored models keep the heads they were saved with.
- 2.0 programs and servers can still stall on uploads to a busy disk:
  the fix needs both sides at 2.1.
- The protocol is 1.1: 2.0 and 2.1 programs and servers still talk to
  each other, and what 2.1 adds is announced as capabilities.
- A configuration that still sets a removed key starts, with one log line
  for each saying why; remove them.

### Every change

- **The protocol version of a connection:** the handshake's minor is 1
  (protocol 1.1, neuromz-protocol's `NMZP_PROTOCOL`); a connection speaks
  the smaller of the client's minor and the server's (PROTOCOL §5.4), and
  WELCOME, `health`, `server.info` and `server.capabilities` give that
  version (`conn_protocol`). The integration test `t_protocol_version`
  checks a 1.0 HELLO (answered "1.0"), a later minor (answered at the
  server's) and this client ("1.1").
- **The unit test leaves nothing behind:** its stores (`test_unit_store`,
  `test_unit_settings-*`, each with accounts, datasets, models and a job
  queue) stayed in the build folder after every run, one more per run;
  they are removed at the end and the test checks that they are gone
  (`plat_remove_tree`: a folder and everything in it, links not followed).
- **The sanitizer build at `-O1`:** `NMZS_SANITIZE` compiles with `-O1 -g` and
  the frame pointers, as the library does there.
- **A training job's `config` is the schedule it follows:** its warm-up
  in batches and its end rate worked out for the job's rate and updates
  (the library's `nmz_train_resolve`), as a local `train --verbose`
  prints it; an epoch's batches are counted by the library
  (`nmz_train_batches`), no longer by a copy of its rules. A model whose
  end rate and warm-up are shares of the run (a Transformer from `new`,
  `--min-lr 10%`, `--warmup 5%`) follows the job's `lr`.
- **`models.rename` (capability `model-rename`):** a model and every saved
  version of it under a new name (`NAME@LABEL` becomes `NEW@LABEL`), kept
  where `save` says: a client model renamed with `"save": "server"` moves
  into the server's store. All or nothing, under the store's lock: each
  record is checked first (owner, a training claim, a model of the new
  name), then the files are moved (copied and removed across file
  systems), each moved back if a later one fails; the version numbers, the
  owner and each version's job stay. `conflict` while a job uses any of
  them. An admin's rename is audited (`model_renamed`).
- **A server's own idle memory no longer causes a refusal:** before the
  library refuses a pass for memory, the server gives back what it keeps
  idle and the library looks again: on the GPU the per-thread states of
  requests that ended (the library's) and the GPU copies of the cached
  models no request uses (their host copies stay: the next GPU request
  uploads again), on the host those cached models. An open chat session's
  model and cache and a running job's net are never the cache's: they
  stay, and a pass that does not fit beside them is refused as before.
  Logged as `event=memory message=reclaimed memory=gpu|host need_mb=...
  available_mb=... cached_models=N freed_mb=...`. Under a GPU cap of
  791 MiB, `compare` on SmolLM-135M after a `generate` of the same model
  was refused (169.9 MiB available beside the cached copy); it now gives
  the cached copy's 617.1 MiB back and runs, and the same on the CPU under
  `max_ram_mb` (516.4 MiB given back).
- **Requests and answers larger than a frame (protocol 1.1, capability
  `large-messages`):** a request over `max_frame_mb` arrives as a stream of
  its map and an answer over the client's frame leaves as one, up to
  `[limits] max_message_mb` (256 by default; 0 turns the capability off).
  The request's size is checked against that and against the memory
  available before its first byte (twice its size: the bytes and their
  decoded map), and its map's `op` must be the one its first frame named.
  A trace of a long text, a prediction of more than a million inputs, a
  generation prime or a `models.gates` text past 4 MiB, and an answer past
  it, worked locally and were refused here.
- **A view's target as classes:** `models.trace` and `models.step` take
  `t` as `{"shape", "ids": bin (i32)}` and make the one-hot rows here; a
  SmolLM trace of 132 tokens sends 528 bytes of targets instead of 26.0 MB.
  `models.survival` takes its `ids` and answers its numbers as binary
  arrays, without the cap of 100,000 ids.
- **Predict jobs of a model whose output has several rows** (a dense layer
  on `[H, W]` inputs) wrote numbers from uninitialised memory after the
  first samples of each chunk: the library's batch prediction, in 2.0.0
  too, fixed by the library pinned here. `models.predict` was right.
- **The views for every text model:** `models.attention`, `models.gates`,
  `models.trace`, `models.step` and `models.survival` take a model that
  reads BPE tokens (SmolLM, GPT-2): the text goes through its tokenizer and
  the count is answered as `tokens`; the views name tokens. Before, they
  refused such a model ("not a text model with a character vocabulary").
  `models.step`, `models.gradcheck` and `models.trace` take its `text`
  through the tokenizer too, and `models.predict` with `text` answers the
  ten most likely next tokens (`token`, `id`, `p`).
- **A model kept between requests holds its weights only:** training's
  gradients and optimizer state are allocated by the job that trains it and
  given back after; a model file's optimizer state is read from the file
  when training resumes.
- **Every training pass is checked first:** `models.step`,
  `models.gradcheck` and `models.trace` take the up-front memory check of a
  training job, on the CPU and the GPU, under `compute.max_ram_mb` and
  `compute.max_vram_mb` too; a trace counts what it records as well. With
  SmolLM-135M over 15 positions under 1,200 MB: "a traced training pass
  (…) needs 2.2 GiB of memory; 683.9 MiB is available" where it ended in
  "trace: out of memory".
- **`models.trace` and `models.step` record what they answer:** the pass
  keeps the values its view prints (of each weight's update, the rows its
  table shows; all of them with `full`) and nothing more; the lines are
  the same. SmolLM-135M's trace over 15 positions: a peak of 2,961 MiB
  instead of 7,256 MiB on the CPU (2,983 instead of 7,278 on the GPU), in
  7.1 s instead of 46 s; the up-front check asks 2.2 GiB instead of 5.7.
- **An upload's named SHA-256 is checked for every whole upload**, not only
  a compressed one: a dataset whose bytes are not the file it names is
  `integrity_error`, nothing stored.
- **Uploads are checked as they arrive, not loaded:** `models.upload` reads
  the file once — its layout, every size, its checksum — without holding its
  values, and keeps it as it was sent; it is loaded when it is used. A
  broken file is still refused, saying why. Uploading GPT-2: a peak of 8 MB
  instead of 1.9 GB.
- **An upload on a busy disk is not a lost connection:** while a frame
  holds a connection's reader (an upload's bytes written to a disk that
  holds back writes, a file checked at END), the server sends PING every
  second (protocol 1.1, §10). Before, the reader read nothing while a write
  waited on the disk (up to 23 s on this machine's, during a save), the
  client's send waited and the client gave up after 10 s. A 2.1 client
  waits while the server pings; a 2.0 client can still give up.
- **A model's structure and its slim file without loading it:**
  `models.download` with `parameters: false` (every remote `show`) or
  `optimizer: false` (`save --no-optimizer`) copies the stored file without
  the values or the optimizer's state; describing stored files and restoring
  a version do too. GPT-2: a peak of 5 MB instead of 1.9 GB each time.
- **`[compute] max_ram_mb`:** the host memory the library may hold for all
  jobs together (0: what the system has available).
- **Training that does not fit is refused before it starts:** the library
  works out a job's memory exactly (each layer's buffers, the activations,
  the backend's work space); the job fails with `out_of_memory`, saying what
  it needs and what is available, the model's file is unchanged and the
  server keeps running.

- **Trace views made here** (capability `trace-views`): `models.trace` and
  `models.step` with `view` make the program's pass from its sample and
  answer the lines its views print (the library's `nmz_explain_trace`), not
  every recorded value: a 256-unit LSTM over 4 characters went from 49.7 MB
  to 18 KB, a 256-unit dense net from 6.8 MB to 20 KB.
  `models.survival` answers a comparison's numbers for one model (570 bytes
  for two models, instead of 87 MB of traces).
- **Fixed: the teaching views compute as the program's do.** `models.trace`,
  `models.step`, `models.gradcheck` and `models.survival` use the library's
  reference CPU loops whatever `cpu_kernels` says, as the program does
  locally and as the design said: a `step` on the server's CPU gives the same
  weights as the program's, where 472 of a small Transformer's values
  differed in their last digits. A Transformer's numbers in these views
  differ from server 2.0.0's in the last digits: the library's reference
  attention gradients now round a score row once (its changelog).
- **No fixed memory limits:** `[limits] max_layer_size` and
  `max_dataset_memory_mb` are removed (a configuration that still sets them
  starts, saying why). The library measures a model, training and a dataset
  before anything is allocated, against the memory available; what does not
  fit is `out_of_memory` with what it needs and what is available.
  `server.info`'s limits give `memory_available_mb`, `server.capabilities`'
  `datasets` `available_mb` (instead of `limit_mb`).
- **Downloads stream from the file:** `models.download` and `jobs.model`
  hash the file and send it in pieces read from disk, so the server's memory
  does not grow with the model (GPT-2's 476 MB: a peak of 7.4 MB); a resumed
  download (`offset`) reads from there. The request log's `bytes` include a
  download's streamed bytes.
- **`models.gates` and `models.attention`** (capability `model-inspect`):
  a character text model's gate activity and attention patterns over a
  text, or without one over its training data (the dataset of the job that
  trained it), computed on the server's device with the library's
  statistics; the answer is the numbers, never the model.
- **One storage limit: the quota.** `[storage] max_model_mb` and `[limits]
  max_upload_mb` are removed, with the setting `max_upload_mb` (a
  configuration that still sets them starts, with one line each saying
  why; a stored user or project value is ignored). Everything a user
  stores counts against their `quota_mb` and the project's: models with
  every version, client models, uploaded datasets, jobs' files, unfinished
  uploads and the files kept for an import; with no quota, the disk is the
  limit. An upload of known size is refused before its first byte when it
  does not fit (`quota_exceeded`, with the size, the use and what is
  free). Uploads are written to disk as they arrive instead of being held
  in memory. `storage.usage` adds `client_models`, `uploads`, `imports` and
  `disk_free`, and its items the kinds `client_model`, `upload` and
  `import`; `server.info`'s limits no longer list `max_upload_mb` and
  `max_model_mb`.
- **A model too big for the machine is refused with a clear message:** a
  model file larger than the memory free now before it is read, a training
  job whose gradients and optimizer state do not fit in the server's
  memory (or the GPU's, on the GPU) before its first step, each with what
  it needs and what is free.
- **Imports** (capability `model-import`): `models.import_upload` takes a
  checkpoint's files by content, resumable as a dataset
  (`models.import_offset`), and `models.import` places them at the
  program's relative paths and imports them with the library, storing the
  model; a failed import keeps the files for another try.
- **Nothing is deleted by itself unless a setting says so:** `[storage]
  client_model_hours` is removed (an empty `client_model_retention` meant
  `ttl:client_model_hours`; write `ttl:24` instead; a configuration that
  still sets the key starts with a warning). The retention policies are
  checked when the server starts, as one that could not be read acted as
  `keep` silently. `server.info`'s limits no longer list
  `client_model_hours`.
- **Chat sessions** (capability `chat`): `chat.open` loads a text model
  for the connection with its attention cache, `chat.turn` streams an
  answer and keeps the cache, so a turn encodes only its new text;
  `chat.close`, the connection's end or `[chat] idle_minutes` (15) end a
  session; `[chat] sessions_per_user` (4; 0 = none) bounds them. A
  session computes on `device` (`chat.open`'s, else the server's default:
  the GPU where there is one), where its model and cache stay between
  turns; a session on the GPU holds it, so the idle release waits for the
  last one to end (`holding.sessions` counts them; `server.release` is
  `conflict` meanwhile). `models.set` stores the chat format
  (`chat_user`, `chat_agent`). SmolLM-135M, three turns of 128 tokens on a
  GTX 1660 Ti: 116 to 120 tokens/s per turn, 3.6 s in all, against 27.4 to
  27.9 tokens/s and 14.1 s on the server's CPU (an Intel Core i5-8500),
  which no longer slows down from turn to turn (the library at 216f03e).
- **Long generations on the GPU keep their speed** for models whose query
  heads share key/value heads (SmolLM, the Llama family): the library
  reads the shared heads in the cache instead of copying them out for
  every token (the library at 9313156). SmolLM-135M `generate` of 2,040
  tokens on a GTX 1660 Ti: 135.0 to 140.9 tokens/s at the end instead of
  62.7 to 64.3, 14.6 to 16.2 s instead of 23.2 to 24.9 s, with 848 to
  850 MiB of GPU memory instead of 1,223 to 1,230 MiB; 512 tokens in 3.7 to
  3.9 s instead of 4.1 to 4.4 s, a three-turn chat in 6.3 to 6.4 s instead
  of 6.8 to 7.0 s. The greedy text is the CPU's, byte for byte.
- **`models.set` takes the training settings by name** (capability
  `training-settings`): `settings`, `{"lr": "0.005", "shuffle": "off"}`,
  each checked by the library and all or nothing; the reply's `training`
  lists every setting.
- **No presets on the server:** they are files of the program, which sends
  their arguments; `models.create` with `preset` (or `--preset` in `args`)
  is refused with a message that says so, and `server.capabilities` no
  longer lists them.
- **New models start from random weights:** `models.create` without `seed`
  gives each model a seed of its own (the library's default now), and
  `models.reinit` without `seed` draws one and returns it (it used 42).
- **Docs: `.nmzd` for large series:** the README recommends uploading large
  series as `.nmzd` (`neuromz pack --f64-columns auto`), which the server
  reads without parsing: 864,000 rows of six price columns, 45 MB of CSV
  parsed in 1.0 s, 41 MB of `.nmzd` read in 0.09 s, the same windows.
- **The next training stage's data are made while a stage trains:** besides
  parsing the next job's tables into the dataset cache, the thread that looks
  ahead makes its datasets as the job will make them, with a windowed
  dataset's per-window scales (the library's `nmz_dataset_window_scales`),
  within `max_dataset_memory_mb`; the worker that runs the job next takes
  them (timing `data=prepared`). Between the stages of a windowed forecaster
  (864,000 windows a stage) on a GTX 1660 Ti, the GPU's idle stretches went
  from 221 ms and 156 ms to 34 ms each; the weights are those of stages run
  one at a time.
- **Training on the GPU waits less for the device** (the library's queued
  steps and evaluation and prediction graphs): an epoch of the forecaster
  above over 60 monthly series in 2.38 s instead of 3.31 s, a predicted
  window in 0.31 µs instead of 0.48 µs, the same numbers.
- **Training stages follow each other without an idle GPU:** when training
  jobs are queued on one model (`train --stages`), the next stage starts from
  the net the stage before left in memory, still on the GPU, instead of
  reading the file it saved and uploading the weights again, and its datasets
  are read into the dataset cache while the stage before trains. The result is
  the same as stages run one at a time. Between three stages of a windowed
  forecaster on a GTX 1660 Ti the GPU's idle time went from about 1.3 s to
  0.14–0.22 s. The timing line says where the net came from (`model=file` or
  `model=memory`).
- **Predict jobs keep their inputs on the GPU:** they run the library's
  `nmz_net_predict_dataset`, which cuts a windowed dataset's windows on the
  device and waits for it once per 16,384 rows, with the same numbers as
  before. 863,951 windows of a small forecaster on a GTX 1660 Ti: 0.80 s a
  job instead of 1.27 s (the output file included).
- **A text model's length, temperature and end text** are stored with it
  (`models.create`, `models.set`) and used by `models.generate`, whose own
  fields apply to one request; a request with no length for a model with none
  is refused (the old defaults are gone); `end` is a text; `models.create`
  answers the text model's one `line` and builds the library's new text
  syntax (capability `generate-settings`).
- **The same model file is not uploaded twice:** a model uploaded with
  `models.upload` keeps its file's SHA-256 (`upload_sha256`, capability
  `model-dedupe`), so `neuromz -m FILE` no longer makes a new version of an
  unchanged file at every command.
- **`server.info` has the caller's `role` and `usage`**, for the
  program's short `show server`.
- **`models.step`, `models.gradcheck`, `models.set`, `models.reinit`**
  (capability `model-ops`): the program's `step`, `gradcheck`, `set`
  and `reinit` on a stored model. A step and a set change the current
  version in place, a reinit makes a new one, and all three wait (with
  `conflict`) while a training job of the model is queued or running;
  `models.trace` takes `last_only` for `compare`.
- **Job tags:** `tags` in job requests and objects, `jobs.list` `tag`.
- **Saved versions:** `jobs.train` `as` also stores the result as the
  read-only model `MODEL@AS`; reading operations and jobs take `NAME@LABEL`.
- **`datasets.derive`:** a new CSV dataset from an existing one with columns added or replaced by name; the old one unchanged.
- **Training jobs warn of collapse** (dead relu units, a constant output, a huge pre-activation): `warnings` in epoch events and job objects.
- **Held jobs are limited per user** (`[jobs] max_held_per_user`, 100) and
  count against `max_queued_jobs` for jobs outside a batch; `batches.create`
  `jobs` refuses a batch whole when its jobs do not fit, saying how many do.
- **Fixed:** a job the server's stop found preparing ended `failed` instead
  of `interrupted`, so it did not run again after the restart.
- **Several validation datasets:** `jobs.train` `validations`, joined in order.
- **Deleting a model deletes its saved versions** (`models.delete NAME`);
  `latest` deletes only the current model, which goes back to its newest
  version; nothing a job uses is deleted (`conflict`).
- **The queue is managed:** `jobs.pause`, `jobs.resume` and `jobs.move`
  (before a job, or first); a waiting job's `order` and `paused`.
- **Metrics and checkpoints:** epoch events carry `val_auc` for bce outputs;
  `jobs.status` `history` returns every epoch; `checkpoint_every` (and the
  `jobs.checkpoint_every` setting) saves `MODEL@checkpoint`.
- **Nothing is deleted by default:** `jobs.keep_finished_hours` is 0 (until
  `jobs.delete`) and `client_model_retention` is `keep`; `storage.usage`
  shows a user's models, datasets and jobs against the quota, and
  `datasets.list` takes `sha256`.
- **Importance:** `sample`, each target's 95% interval, and a cancelled job
  keeps the repeats it finished.
- **Downloads resume** from an `offset`, with the whole file's SHA-256 in the
  head; a model names the job that made it.
- **Cancel:** read-only jobs queued behind a cancelled or failed training job
  run; a job asked to stop says `cancelling`; the setup stops between its
  datasets.
- **`show device` keeps the compute capability after a release**.
- **Job progress:** the mini-batches of an epoch are known from the start;
  counts are 64-bit (big jobs on Windows showed `0/?`); a train job's
  result has `norm_fit_rows` and the samples.
- **A text model trains on a csv dataset of input,output rows**
  (capability `text-rows`), each row from position 0 with only the
  output counted; a train job's result says how many samples trained and
  validated.

## 2.0.0 — 2026-12-02

The first release of `neuromz-server` (NeuroMZ 1.0 of 2017 had no
server): it holds models and datasets and runs training and inference jobs
for the `neuromz` program over the NeuroMZ protocol 1, on the CPU or an
NVIDIA GPU.

- **Jobs:** a queue of training, test, prediction and generation jobs with
  progress pushed to the client, detached jobs and batches, and a model
  cache that keeps hot models in memory.
- **Accounts:** tokens with permissions, or users with passwords, projects
  and permissions; quotas, limits and retention; every file it writes is its own
  (0600 / 0700 on POSIX, private ACLs on Windows).
- **Data:** datasets parsed once and kept by content hash; windows cut
  from series without materialising them.
- **One program for the CPU and the GPU:** the CUDA module is loaded at
  run time when it is there; `[compute]` picks the device and its memory.
- **Operations:** a systemd unit and a Windows service, structured logs,
  `server.conf` with every setting documented.

The version numbers 0.1.0 and 0.2.0 in the entries below were development
snapshots, withdrawn on 2026-11-28 (no releases or version tags until the
project is ready): 0.1 was the HTTP server, 0.2 the first server of the NeuroMZ
protocol. The entries dated after that are the development of this release.

### One package per system — 2026-12-02

- `[compute] cuda_module`'s help (and `dist/server.conf.example`): the
  NeuroMZ package puts the module next to the server; without it, or
  without a usable GPU, the server computes on the CPU, and its log and
  `show device` give the library's reason: one short note where there is
  no GPU, what to do for an old GPU or driver.

### The Linux check of the CUDA module — 2026-12-02

- The library at d256498: GCC builds the CUDA loader again and
  `libneuromz_cuda.so` exports its two entry points
  only. The Linux packages carry the server
  with the program, and its systemd unit for `/opt/neuromz`.
- CI's failure details work under macOS's bash 3.2; the README badge shows
  `master`, the release branch.

### One server for the CPU and the GPU; the Windows check of the last items — 2026-12-01

- **The server links nothing of CUDA**:
  `neuromz-server` is one file; `-DNMZ_CUDA=ON` also builds the library's
  CUDA module next to it. The server loads the module when it first uses
  the GPU, from next to itself or from the new `[compute] cuda_module`
  (its file or its folder). Without it the server computes on the CPU and
  `show device` (and the log's start line) says what is missing and how to
  add it.
- **What the server creates on Windows is its own from the start**:
  a directory the server creates gets the protected
  DACL at once (its account, SYSTEM, Administrators), so everything made
  in it inherits it, and so does a file `plat_fopen` creates. Before, they
  inherited the parent folder's entries (in a fresh state under `C:\dev`,
  every local user could read the models, data and job events) until the
  next restart's fix. The integration test checks the DACLs on Windows.
- **The GPU test checks a job's own GPU memory peak**: two jobs in a
  row, a large one and a small one, each report their own peak.
- **A GPU job's lazy windows are cut on the GPU**: the same weights, an epoch of 29,801 windows of 200 × 72 in 0.29 s
  instead of 4.29 s on a GTX 1660 Ti.

### The model cache on the GPU, the Windows check — 2026-12-01

- **A job on the GPU has the card**: when a job starts on the GPU,
  the model cache gives back its models' GPU copies (their host copies
  stay; the next GPU request uploads them again without reading the
  file), and while a job computes on the GPU a model given back by a GPU
  request keeps no GPU copy. Before, GPT-2 small cached on the GPU held
  482.6 MiB of `max_vram_mb` for up to 30 minutes, and a job that needed
  most of the card failed with `out_of_memory`. The job's log line says
  how many models and MiB went. Tested by the GPU test's `t_gpu_cache`,
  which also checks the model cache on a real GPU (the release frees a cached model's
  GPU copy, the next request is a hit with the same outputs). Measured:
  a job needing 4,769 MiB of the 5,000 failed beside a cached GPT-2 and
  now runs.
- **The GPU's release is a release again with GPT-2 cached**: 0.2 MiB of GPT-2's unused head bias kept the
  CUDA context (68.8 MiB of the card) through every release; now nothing
  stays. The release also counts the cached copies it gives back
  (`freed_mb`: 487.1 MiB with GPT-2, where it said 4.0) and logs
  `cached_mb`, and it warns if anything is still held.
- **Windows: paths beyond MAX_PATH**: an upload's partial file has a
  name of 100 characters and more, so a server (or its tests) in a deep
  directory could not write it ("cannot write the upload's bytes"). Long
  paths now get Windows' extended-length prefix.
- **Windows:** `--install-service` now says `sc.exe start NeuroMZServer`
  (in Windows PowerShell `sc` is `Set-Content`), and the README's
  `sc stop` is `sc.exe stop`. The README gives the `icacls` line that keeps
  the tokens file to SYSTEM, the Administrators and the server's account
  (the server does not change permissions, and `%ProgramData%` is
  readable by every local user).

### Lazy windows, a validation mask — 2026-12-01

- **Windows are cut per batch**: one copy
  of the series in memory, each mini-batch's windows cut when needed,
  everywhere windows are used (training on one file or several,
  validation, test, `test --out`, predict jobs, importance, samples), with
  the numbers of windows made at once. `max_dataset_memory_mb` bounds the
  series and targets; `server.capabilities` reports `datasets` (held now)
  and the limit.
- **`window.val_rows`**: the validation dataset's own column of
  window ends, so one bar file holds both splits.

### Private files and the last 2.0.0 fixes — 2026-12-01

- **The server's files are its own**: tokens, accounts, the audit log
  and the log, job files, models, datasets and the cache are created 0600
  (directories 0700) on POSIX, and with a protected access list (the
  server's account, SYSTEM, Administrators) on Windows; a rewrite or an
  atomic replace keeps that, and at start-up whatever was left readable by
  others is made private with a warning. Before, the tokens file and
  `accounts.json` were 0644.
- **A model described without its weights**:
  `models.download` with `"parameters": false` sends the structure,
  `models.parameters` chosen values; a remote `show` of GPT-2 small
  receives 1.1 MiB instead of 476. `dataset_formats` lists `nmzd`.
- **A refused request leaves its model cached**: `generate` on a
  model of items (the program asks for a stream first, refused) always
  missed the model cache.
- **Wording**: "1 job is waiting already" (not "1 jobs are"), "the job
  j3 has succeeded" (not "is succeeded"), and the other counts of jobs and
  rows that can be one.
- **A job's GPU memory peak is its own** (it was the server's highest
  since it started), and **a released GPU says why**
  (`release_reason`, `released_s` in `holding`).
- Test `test_long_paths` no longer shadows `user` (GCC `-Wshadow`); the
  integration test's `log_has` now finds a line right after another match.

### The source layout — 2026-12-01

- **The queue in four files**: `jobs.c` (2,525 lines) split into
  `jobs.c`, `jobs_files.c`, `jobs_run.c` and `jobs_batches.c`, whole
  sections unchanged, with `jobs_internal.h`. No change in behaviour.

### The model cache — 2026-11-30

- **Models stay loaded for inference** (capability `model-cache`): `predict`, `test`, `generate` and `generate_stream` take
  a recently used model from memory instead of reading its file (GPT-2
  small: the first token after 0.14–0.16 s instead of 4.3–4.5 s on the
  laptop's CPU). New keys `[compute] model_cache_mb` (2048; 0 = off) and
  `model_cache_idle_minutes` (30). A model is read again after any write
  (upload, overwrite, training), never served stale or across projects;
  cached nets keep their parameters only (GPT-2 small: 482.6 MiB); the
  GPU's idle release gives back their GPU copies too. Answers say
  `model_cache` (hit, miss, off) and `load_s`; `server.capabilities` has a
  `model_cache` map (`show server` prints it).

### The Windows check of the 2.0.0 items — 2026-11-30

- **A released GPU still says its driver and cuDNN**: after an idle
  release `server.capabilities` left out the cuda backend's `gpu_driver`,
  `cudnn`, `cudnn_reason` and `cudnn_convs`, so `show device` had no
  driver line while the GPU was released. They are now the configured
  driver and cuDNN as last seen, without starting the GPU.

### 2.0.0 items — 2026-11-30

- **Generation streamed**: `models.generate_stream` sends the
  text as it is produced; `models.generate` takes BPE models (GPT-2) and
  `top_p`, `stop` (a list), `repetition_penalty`, `end`. Capabilities
  `generate-2`, `generate-stream`.
- **Compressed uploads** (capability `upload-zstd`): a dataset
  upload may be one zstd frame (`"encoding": "zstd"`), decoded as it
  arrives into what a plain upload keeps (resumable too, by original
  bytes). Bounded by the announced size and `[limits]
  upload_zstd_window_mb` (128; 0 = plain uploads only).
- **Float64 columns** (capability `nmzd-f64`): uploads of `.nmzd`
  version 2 (float64 columns) are read; a CSV's prices are kept in double
  precision in the parsed copy (now `SHA.f64.nmzd`; a float32 copy from
  before is replaced), and windows are scaled from the double values, so a
  CSV and its float64 `.nmzd` train to the same result, bit for bit.

- **Held jobs join the queue as soon as a restart restores it**: the
  restore ends by promoting held jobs into any room the restart left (a
  raised `queue_size` or `max_queued_jobs`), oldest first, and the start-up
  line `the queue after the restart` says how many (`promoted=`). Before,
  the workers' first scheduling pass did it (0.24 s after a restart,
  measured), not the restore itself.

### The Linux check of the Windows commits — 2026-11-30

- **GCC builds again**: the held-job reason (`held_text`) failed
  GCC's `-Wformat-truncation` under `-Werror`; the limit's text is now cut
  to what fits in `waiting` around the fixed words, with a bound GCC can
  see. The reason reads the same.
- **The build id of a tree inside another repository**: stamped with
  the enclosing repository's commit; now `unknown`.

### Fixes; the Windows check — 2026-11-30

- **`[compute] cpu_threads` takes effect**. It set `OMP_NUM_THREADS` after the OpenMP runtime had read it, so
  a server configured for 5 threads computed with 6. The server now sets
  the library's count (`nmz_threads_set`), and `server.capabilities`
  reports it as the cpu backend's `threads`. With 0, OpenMP's default
  applies, as before.
- **A batch is accepted whole**: a batch's job past the queue's
  limits (`queue_size`, `max_queued_jobs`) is `held`, its `waiting` naming
  the limit, and joins the queue in order as places free; `[jobs]
  max_held` (1000; 0 = refuse as before) bounds what is held. A held job
  cancels at once; a batch's cancel takes its held jobs too; a restart
  keeps them held. Capability `queue-hold`.
- **Build ids**: `--version`, the start-up log line,
  `server.info` and `server.capabilities` name the server's build ("SHA
  DATE": git short SHA, `-dirty` for a modified tree, the build date) and
  the library's. Capability `build-id`.
- **The GPU driver**: `[compute] gpu_driver = native | cudnn`
  (native by default) and `cudnn_path`; a request's or job's `gpu_driver`
  chooses for it; the cuda backend in `server.capabilities` says the
  default, cuDNN's version (or why it is missing) and cuDNN's call count.
  Capability `gpu-driver`.
- Windows: a taken-over upload removes its partial file even while the old
  connection still holds it (`FILE_SHARE_DELETE`); the GPU test waits
  through `preparing`; `plat_file_mtime` builds under MSVC `/W4 /WX`.

### The remaining gaps of a study — 2026-11-29

- **The fast CPU kernels**: `[compute] cpu_kernels = fast` (default)
  or `reference`; OpenMP threads by default (`cpu_threads`); the kernels
  in `server.capabilities`. `dist/server.conf.example` lists every key again.
- **Jobs on one model queue in order**: a later job waits for the
  earlier ones ("waiting for j124") instead of being refused, other models'
  jobs run around it, and a failed or cancelled job cancels the model's
  later jobs with a reason naming it.
- **The job state `preparing`**: a job reads its model and data
  before it runs, with the time so far (`setup_s`) in its record and
  events; the GPU budget's clock starts when it computes, not before the
  model is read. Predict jobs count rows (in chunks, the same numbers),
  importance jobs passes over the data, instead of `0/?`.
- **`jobs.delete` and `batches.delete`**: finished jobs and batches
  go at once; running ones are refused (`conflict`); trainers delete their
  own, a project's owner every one, readers none.
- **Resumable uploads**: `datasets.upload_offset`; a resumable
  upload's bytes are kept as they arrive (24 hours) and a resumed upload
  takes over from a connection not yet known to be gone; the whole file is
  checked against its SHA-256.
- **Importance over overlapping groups**, with a seed per repeat and each
  target's term in the result; an empty group
  fails the job.
- **Window options**: `scale_range`, `scale_only`, a `scale_targets` mode
  per target, `rows`; `shuffle_files_from` for a curriculum;
  `early_stopped` and `target_loss` in a training result.
- Capabilities `jobs-delete`, `job-preparing`, `upload-resume`,
  `importance-outputs`, `data-windows-2`, `train-curriculum`.

### Where a call's time goes — 2026-11-29

- **A timing line per training job**: `event=job message=timing`
  with `model_s`, `data_s` and where the table came from (`data=memory`,
  `disk` for the `.nmzd` copy, `parsed`, `nmzd`), `train_s`, `save_s` and
  `cleanup_s`. On a dataset of 3,500 × 2,005 (60 MB) a job on
  a known dataset spends 5–13 ms on its data and ~0.07 s on the epoch of a
  tiny model; the first job parses for ~1.1 s.
- **The per-call figure, measured again and stated exactly**: a whole call
  (`neuromz -m M train FILE --epochs 1`, a 2000-2-5 model) on a known
  60 MB CSV takes 0.08–0.09 s against a server on the same machine, of
  which 0.07 s is the epoch; 0.09–0.32 s against the GPU server over the
  LAN (the link and the epoch vary). It was given as "0.10–0.15 s" without
  saying that it includes the epoch. A Windows client measured 0.46–0.52 s
  on a known 68 MB CSV: its trace (the program's `NEUROMZ_TIMING=1`) is
  the way to tell whether its hash cache missed (fixed for Windows in the
  program on the same day) or the network or the GPU took the time.
- `show device` after a release keeps the GPU's compute capability (from
  the last look, like its total memory).

### The GPU's per-thread states — 2026-11-29

- **Fixed (with the library): the GPU filled up request by
  request on Windows.** Each request thread left ~8.5 MiB of CUDA state on
  the card; after ~700 requests the card was full, Windows paged it to
  system memory (11 GB "shared GPU memory" in production) and an epoch
  took up to 28 times longer. The states are pooled now: 2,800 requests
  leave the server's GPU memory where it was.
- **`show device` and `server.capabilities`**: `thread_states`,
  `thread_states_busy`, `thread_states_mb` per GPU; a log line
  `event=gpu message=held` after every GPU job and when the count changes;
  the release's line says `message=released` (it repeated `event=`).
- **The GPU test**: 500 requests and jobs from separate connections and
  threads, the memory flat and the epoch time near its reference.
- **Windows: the command line in UTF-8** (`plat_utf8_args`): a path on the
  command line in a folder named outside the ANSI code page (Arabic, say)
  could not be opened.

### Data and jobs for real studies — 2026-11-29

- **Datasets parsed once**: tables cached by content in memory
  (`[storage] dataset_cache_mb`) and as `.nmzd` in `cache_dir`; a whole call
  on a known 60 MB CSV, one epoch included: 1.35 s → 0.08–0.15 s (with the
  program's hash cache; measured precisely in "Where a call's time goes").
  Uploads in `nmzd`. Data errors name the dataset, not the server's file.
- **Columns and windows** on `jobs.train`, `jobs.predict`,
  `jobs.importance` and `models.test`; `[limits] max_dataset_memory_mb`.
- **`jobs.train` over several datasets** (`datasets`, `shuffle_files`,
  `seed`), `normalize_from`, `normalize_groups`, the option `lr_steps`.
- **`jobs.predict`, `jobs.output`, `jobs.importance`**: the job's
  `type`.
- **The GPU's idle release**: `[compute] gpu_idle_release_minutes`
  (default 5), `keep_alive` on requests and jobs within the setting
  `max_keep_alive_minutes`, `server.release` (admin), `holding` in the
  devices list.
- New capabilities: `datasets-nmzd`, `data-columns`, `data-windows`,
  `train-datasets`, `predict-jobs`, `importance-jobs`, `gpu-release`.
- Tests: the cache (the copy written, used and removed, both runs timed),
  the fuzzer's new requests; the protocol's conformance parts for each.

### Windows fixes — 2026-11-29

- **The server builds with MSVC again**: two locals that MSVC's C4701
  took for possibly uninitialized (`op_users_passwd`, `load_events`) made
  the default `/WX` build fail; they start at 0.
- **`--create-admin` on a Windows console** read the password in the
  console's code page (720, 1252, ...): a password with a letter beyond
  ASCII got a verifier that no client sending UTF-8 could match. It is
  read as UTF-16 (`ReadConsoleW`) and kept as UTF-8, as everywhere else.
- **The `accounts` test on Windows**: its 2 MiB upload is off the stack
  (Windows gives 1 MiB), and its conformance check accepts `\r\n`.

### Fixes — 2026-11-29

- **Downloads without the optimizer state**: `models.download` and
  `jobs.model` take `"optimizer": false` (protocol §12.2); the server
  loads the model, saves it without the state to a temporary file
  (removed after the download) and sends that, the same bytes as the
  program's `save --no-optimizer`. The RESPONSE says `optimizer`. A slim
  download does not count as a whole download for the `downloaded`
  retention, so the training state is never deleted by it.
- **No confusion matrix for regression** in `models.test`: it is nil when
  the library's accuracy is not defined (targets that are not classes),
  as the program does locally.

### Users, projects, settings and a persistent queue — 2026-11-29

- **`[auth] mode = tokens | users | both`**: `tokens` is the server
  as before; `users` has user accounts with passwords (PBKDF2, the
  protocol's challenge and response) and their API tokens; `both` takes
  the tokens file too. `--create-admin NAME` makes the first admin (the
  password from the terminal or standard input, never argv). Accounts,
  API tokens, projects, members and settings are in `accounts_file`.
- **Migration**: in users or both mode the tokens file is imported
  once — each token a user of the same name, its token still working, a
  member of the project `default`, which is the existing store as it is.
- **Projects and roles**: models, datasets, jobs and batches live in
  projects (`.projects/NAME/`, `default` = the old directories); reader,
  trainer, owner; isolation between users (a project not yours is
  `not_found`).
- **Settings**: quotas, concurrent and queued jobs, epochs, upload
  size, GPU minutes per day, retention — system → user → project, only
  ever tightened; quotas per project and per user.
- **Retention**: `keep`, `ttl:HOURS`, `downloaded`,
  `delete_after_training`; **client models survive restarts** (they were
  deleted at every start) and go by their retention.
- **The queue survives restarts**: one file per job in `[jobs] dir`;
  a job that was running resumes by itself when its model and data are
  unchanged, else it is `interrupted` until `jobs.retry`; a clean stop
  interrupts instead of cancelling. Batches. Progress in `done`/`total`
  batches.
- **Fair scheduling**: round robin between users, within the
  settings; the GPU budget (`auto` falls back to the CPU).
- **Paged lists** (`jobs.list` no longer outgrows a payload), the
  heartbeat (`heartbeat_s`), errors naming their job, a lockout after
  repeated failures, an **audit log** (`audit_file`) of logins and admin
  actions; `server.capabilities` shows the authentication and the
  settings in force.
- New configuration keys: `[network] heartbeat_s`, `[auth] mode`,
  `accounts_file`, `password_iterations`, `max_failures`, `lockout_s`,
  `ip_max_failures`, `[storage] dataset_retention`, `model_retention`,
  `client_model_retention`, `[jobs] dir`, `resume_interrupted`,
  `gpu_minutes_per_day`, `[logging] audit_file`.
- Tests: the unit test (117 checks: settings, retention, quotas, the
  queue across a restart), a new integration test `accounts` (users mode,
  migration, isolation, lockout, 2 000 jobs in pages, crash and clean
  restart mid-queue, the heartbeat, conformance with a password login,
  fuzzing the new handshake); every test keeps its state files in its
  own directory. The README has an admin's guide and the migration from
  tokens mode, step by step.

### GCC 12 and Clang warnings, linux-check.sh — 2026-11-28

- **Warning fixed in `src/config.c`** (GCC 12 `-Wformat-truncation`): the
  name of a configuration file read is bounded to `CFG_PATH - 1` bytes, as
  the places searched already were (it is only shown by
  `--print-config`).
- **Warnings fixed in `src/api.c`** (GCC 12 at `-O2`/`-O3`, fifteen
  `-Wmaybe-uninitialized`, errors with `NMZS_WERROR`: the server did not
  build in Release): `name_arg` and `job_id` set their result on every
  path, as `flag_arg` already did. A false positive (`api_fail` always
  returns -1); no change in behaviour.
- **Docs: a rule shared by every repository**: before any push,
  `linux-check.sh` passes on Linux.

### Versions and branches — 2026-11-28

- **Version `2.0.0-dev`** (`SERVER_VERSION`; CMake's `project(VERSION)`
  2.0.0 with the full string in `NMZS_VERSION_STRING` next to it, checked
  against `server.h` when configuring). `--version` prints
  `neuromz-server 2.0.0-dev (library 2.0.0-dev, wire protocol 2)`.
- **The library and the protocol are pinned by full commit SHA** on their
  `2.0.0-dev` branches (`NMZ_LIBRARY_REF`, `NMZP_REF`; they were the tags
  `NMZ_LIBRARY_TAG`, `NMZP_TAG`), fetched with history since a SHA cannot
  be fetched shallowly; a branch or tag still can be, to try one.
- The configuration warnings, the store's log line and the tests name the
  HTTP server (protocol 1) or "an older store" instead of withdrawn
  version numbers.
- **Development on the branch `2.0.0-dev`**, the default branch; CI runs on
  pushes to it and to `master` and on pull requests.
- **No releases and no version tags** until the project is ready.

### Portability layer, protocol 1, port 6769 — 2026-11-28

- **The default places** (the state directory, the tokens file, the
  configuration files) and the service options of `--help` moved from
  `config.c` and `main.c` into `plat.c`, the portability layer.
- **`--version`** prints `neuromz-server 2.0.0-dev (library 2.0.0-dev,
  protocol 1.0.0-dev)`: the protocol library's version.
- **Port 6769** by default (N-R-M-Z on a phone keypad), instead of 8470;
  `dist/server.conf.example` follows.
- The messages say "the NeuroMZ protocol" (protocol 1); the HTTP stage of
  early development never counts as a protocol version.
- The library and the protocol are pinned at their new commits (the
  protocol on its `1.0.0-dev`); the rules shared by every repository are
  restated. The CI file (kept for the badge) reads NVIDIA's index with
  `jq` instead of Python.

### Fixed — 2026-11-28

- The integration test's concurrent jobs run on the CPU. In a CUDA build
  on a machine with a GPU they ran there, about 100 s each at batch 1, and
  the test gave up after 60 s; the `gpu` test covers GPU jobs.

### 0.2.0 — development snapshot, 2026-11-27 (withdrawn)

The server of the NeuroMZ protocol **2.0** (neuromz-protocol 2.0.0), on
the NeuroMZ library 2.2.0. **HTTP is removed completely**: the server's
only listener is protocol 2, a binary protocol of its own over TCP; it
answers an HTTP client with a protocol error and closes. Clients must speak
protocol 2 (`neuromz` 2.3.0 or later). Design: [`docs/DESIGN.md`](docs/DESIGN.md).

#### Added
- **The protocol 2.0, all of it**: the greeting (magic, version, nonce,
  capabilities), the HELLO checked by its HMAC-SHA256 proof against the
  tokens file's SHA-256 keys, and the server's own proof in WELCOME;
  frames read and checked from their header; a thread per request, so a
  connection carries several requests at once and gets their answers in
  any order; uploads collected from DATA frames and checked against their
  END (size and SHA-256), the size refused before the first byte when it is
  too large; downloads and traces in DATA frames with their END;
  subscriptions to jobs (numbered events replayed with `after`, live batch
  events, PING when quiet, ABORT to unsubscribe); ABORT of uploads and
  downloads; PING and PONG; idle and handshake timeouts; errors with the
  protocol's numeric codes.
- Inputs as raw float32 (`bin`) for `models.predict` and `models.trace`;
  outputs as float32 with their shape.
- Configuration: `[network] max_connections`, `idle_timeout_s`,
  `handshake_timeout_s`; `[limits] max_frame_mb`,
  `max_inflight_per_connection`.
- Tests: the integration test drives the server with protocol 2 —
  malformed frames, HTTP, a slow handshake, a 4 GiB frame, eight requests
  in flight on one connection, a 0.1 store's metadata, mutated frames;
  the conformance suite (25 areas) runs against it.

#### Changed
- The tokens file is unchanged, but it is now the secret of the handshake
  (its hashes are the keys): keep it readable by the server only.
- Times in answers are ints (seconds since 1970); the store's metadata
  keeps the model descriptions encoded (`desc_mp`); a 0.1 store is
  described afresh once at the first start.
- `[network] max_clients` is now `max_connections` (the old name still
  works).
- The log has a line per connection (its session, user, permissions,
  client, or why it was refused) and request lines with the operation and
  its result.

#### Removed
- HTTP/1.1, CORS, Server-Sent Events, bearer tokens on requests.
- `[network] keep_alive_s`, `cors_origins`, `[limits] max_json_kb`,
  `header_timeout_s`, `body_timeout_s` (reported and ignored when a 0.1
  file still has them).

### 0.1.0 — development snapshot, 2026-11-27 (withdrawn)

The first version: the reference server of the NeuroMZ protocol 1.0.0, on
the NeuroMZ library 2.2.0. Design: [`docs/DESIGN.md`](docs/DESIGN.md).

#### Added
- **The protocol 1.0.0, all of it**:
  - server information, health and capabilities (devices, GPU memory,
    presets, save policy, limits);
  - models: built from the program's description, uploaded and downloaded
    as files, listed and deleted;
  - datasets: uploaded, or registered under allowed roots;
  - training jobs with progress as Server-Sent Events and cancellation;
  - predict, test, generate and trace;
  - `save=server|client` within the configured policy.
- **An embedded HTTP/1.1 server** on the protocol's own parser, with no
  third-party code: keep-alive, chunked bodies, CORS for configured
  origins, a time limit for heads and bodies, and `max_clients`.
- **Jobs**:
  - a queue (`queue_size`) with `max_concurrent` worker threads, each on
    its job's device (CPU or CUDA);
  - GPU memory shared under `max_vram_mb`: a job that runs out beside
    others runs again alone, and fails cleanly if it still does not fit;
  - a cancel stops a job after its current batch;
  - finished jobs are kept for `keep_finished_hours` (in memory only).
- **Storage**: models and datasets on disk with metadata and atomic
  writes. Models survive restarts. Client models are temporary. Quotas per
  user.
- **Configuration**:
  - an INI file with environment variables and flags on top
    (defaults < file < environment < flags);
  - the default paths of each system, including systemd's StateDirectory;
  - `--print-config`, which shows where every value came from;
  - `--example-config` and [`dist/server.conf.example`](dist/server.conf.example).
- **Security**:
  - bearer tokens stored as SHA-256 hashes and compared in constant time;
    permissions `read`, `train` and `admin`;
  - `--new-token`; a first admin token is created only on a terminal;
  - strict size and time limits, including `max_layer_size` and
    `max_model_mb` for model descriptions;
  - names checked before they become file names;
  - binds to 127.0.0.1 by default; TLS through a reverse proxy, as
    documented.
- **Running it**: a foreground mode; a systemd unit
  ([`dist/neuromz-server.service`](dist/neuromz-server.service)); a native
  Windows service (`--install-service`, `--uninstall-service`).
- **Logs**: logfmt, with one line per request and one per job event.
- **Tests**:
  - unit tests;
  - an integration test that runs the protocol's conformance suite against
    the live server, plus malformed HTTP, oversized models, concurrent
    clients and jobs, cancellation, the save policy, restart persistence,
    the log and a fuzz phase;
  - GPU jobs (ctest label `gpu`).
- **CI**: GCC, Clang and MSVC with warnings as errors; ASan + UBSan on
  Linux; CUDA builds on Linux and Windows.
