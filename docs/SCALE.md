# Prism at scale

A full map of one prompt costs one forward pass per patched cell: every layer × position for the residual stream,
every layer × head for attention. That is L·T + L·H passes (e.g. 24 × 15 + 24 × 14 = 696 on Qwen2.5-0.5B), and it
grows with model depth, prompt length and the number of prompts. `prism.scale` treats it as a data-parallel job: the map
is cut into shards, the shards go on a message log, any number of workers compute them, and the results land in an
append-only columnar store from which the map is assembled.

```
 prism scale submit ──► log topic "prism.work"  (8 partitions, key = shard id)
                          │            │            │
                       worker 0     worker 1  …  worker N      (each holds the model and the clean run's cache)
                          │            │            │
                          ▼            ▼            ▼
                    Parquet store   run=<id>/kind=resid|heads/<shard>-<worker>-<ts>.parquet
                          │
                          └──► prism scale assemble  ──►  the same grids as activation_patching / head_patching
                    (every worker also writes a done record to "prism.done": progress and lag)
```

## Pieces

| Piece | File | What it is |
|---|---|---|
| Plan | `prism/scale/work.py` `plan` | Cuts the map into shards of `layers_per_unit` layers × all positions (resid) or × all heads (heads). A run's id is a hash of its spec, so resubmitting the same map is the same run. |
| Log | `prism/scale/bus.py` | Three backends behind one interface (`produce`, `consumer(group, …).poll/commit`, `lag`): **FileLog** (Kafka semantics on local files: partitions, consumer groups, committed offsets; no server), **RedisStreams** (streams with consumer groups, `XACK`, and `XAUTOCLAIM` to take over a dead worker's shards; a dependency-free RESP client), **KafkaLog** (kafka-python, optional). `open_bus("file://…" \| "redis://host:port" \| "kafka://host:port")`. |
| Worker | `prism/scale/worker.py` `serve` | Polls a shard, loads the model once, caches the clean run per map, computes the shard in batches, writes it to the store, **then** commits the offset and emits a done record. |
| Store | `prism/scale/store.py` `ParquetStore` | One immutable Parquet file per shard result, partitioned `run=/kind=`, written by temp file and rename. Reads keep the newest row per cell. |
| Assemble | `prism/scale/work.py` `assemble` | Reads the store into the L × T and L × H grids, with counts of cells done and which workers did them. |

## Guarantees

- **At-least-once.** A shard is committed only after its result file exists. A worker that dies mid-shard leaves it
  uncommitted; the next poll (FileLog: the next consumer of that partition; Redis: `XAUTOCLAIM` after the idle
  window) hands it out again.
- **Idempotent results.** A shard computed twice writes two files with identical values; reading keeps one. So
  at-least-once delivery gives exactly-once results.
- **Same numbers as one process.** The workers run the same maths as `activation_patching` and `head_patching`
  (clean run, corrupted run, the patched cell, normalised by clean − corrupted). `tests/test_scale.py` checks that three
  workers reproduce the single-process grids, that a crashed worker's shard is redone (one extra file, same map), and
  the same crash on a real `redis-server`.

## Running it

```bash
# one machine, no server: a file-backed log
prism scale submit --model gpt2 --prompt "When Mary and John went to the store, John gave a drink to" \
    --corrupt "When Mary and John went to the store, Mary gave a drink to" --target " Mary" --contrast " John"
prism scale worker --member 0 --members 2 &      # start as many as you have cores or GPUs
prism scale worker --member 1 --members 2 &
prism scale status                                # cells done / total, per worker
prism scale assemble -o map.json

# many machines: Redis Streams or Kafka as the log, a shared or object-store path for the Parquet store
prism scale submit --bus redis://queue:6379 --store /mnt/shared/prism ...
prism scale worker --bus redis://queue:6379 --store /mnt/shared/prism          # on each GPU box
prism scale worker --bus kafka://broker:9092 --store /mnt/shared/prism         # pip install kafka-python
```

With the file log, `--member/--members` statically assigns partitions (like a Kafka group with a fixed assignment).
With Redis and Kafka the group balances by itself; start and stop workers at any time.

## Measured

`scripts/maintenance/bench_scale.py` times one full map with 1, 2 and 4 Redis workers against the single-process methods, on the
same 4 CPU threads in every setting, and checks the grids match. Results: `web/bundles/scale_bench.json` (shown in the
Models tab, last panel).

| Model | Cells | One process | 1 worker | 2 workers | 4 workers | Largest difference |
|---|---|---|---|---|---|---|
| GPT-2 | 324 | 18.7 s | 6.4 s | 6.3 s | 6.7 s | 0.001 |
| Qwen2.5-0.5B | 672 | 32.9 s | 36.8 s | 33.8 s | 37.4 s | 0.001 |

Every distributed map equals the single-process map (to the 3 stored decimals). Workers patch 64 cells per forward
pass, the single-process methods one; that is why one worker beats one process on GPT-2, whose passes are small and
overhead-bound, and not on Qwen2.5-0.5B, which is compute-bound. More workers on the same 4 threads add nothing: on one
box the cores are the cap. The gain from more workers needs more cores or GPUs, which this benchmark did not have.
