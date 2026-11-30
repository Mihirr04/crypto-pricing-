# Plan: always-on cloud collector (not built)

Status: **not adopted (decision 2026-11-30): the laptop stays the collector and quote gaps are
accepted.** Kept as a future option only. Proposal written 2026-11-29; re-sized 2026-11-30 after
live futures moved to 1s bars. Motivation: the laptop slept from 08:50 to 22:10 UTC on 2026-11-29
and 178 quote slots are permanently lost (data_notes.md, Decision 2).

## What runs in the cloud

Since 2026-11-30 the live collector stores futures and perpetual trades only as 1s bars (raw option
trades are still stored). That makes the trades job cheap enough to keep on the VM, so the VM runs
the whole live collector unchanged.

**Measured daily growth of the live collector (bytes/row from the current tables incl. indexes;
row rates from 2026-11-28/29 runs and the last backfilled week, 2026-11-21 to 27):**

| Table | Rows/day | Bytes/row | MB/day |
|---|---|---|---|
| option_quotes | ~493,000 | 267 | ~132 |
| future_quotes | ~8,000 | 247 | ~2 |
| trades (options only) | ~16,600 | 266 | ~4 |
| futures_bars_1s (dated + perpetual) | ~123,000 | 118 | ~15 |
| index_prices, collector_runs | ~2,300 | | < 1 |
| **Total** | | | **~153 MB/day (~4.6 GB/month, ~56 GB/year)** |

Before the change it was ~300 MB/day (raw perpetual trades alone ~160 MB/day). option_quotes is
now 86% of growth. It scales with the number of listed options (~1,700 per snapshot), not with
trading activity. Bars scale with activity: a further doubling of perpetual activity adds
~10 MB/day.

The laptop still runs the daily backfill of the previous UTC day. It replaces the live bars of that
day with history-built ones and repairs any truncated live window.

**Retention on the VM:** keep 30 days after a row is confirmed synced, then delete. VM data stays
around 5 GB (30 x 153 MB), under ~8 GB with WAL and index bloat. The laptop database remains the complete copy.

## Options compared

Prices and terms checked 2026-11-29 on the providers' pages unless marked unverified.

| | Oracle Always Free (A1) | Google Cloud free e2-micro | Paid small VPS |
|---|---|---|---|
| Cost | $0 | $0 compute; IPv4 and egress over 1 GB/month may be billed (unverified) | DigitalOcean $6/mo (1 vCPU, 1 GiB, 25 GiB SSD, 1,000 GiB transfer, IPv4 included); $4/mo plan has 512 MiB and 10 GiB |
| CPU / RAM | 2 OCPU, 12 GB total (1,500 OCPU-h, 9,000 GB-h per month) | 2 shared vCPU, 1 GB (unverified) | as above |
| Disk | 200 GB total, boot + block (boot min 47 to 50 GB) | 30 GB standard PD (HDD) only (unverified) | 25 GiB; DO Volumes $0.10/GiB-month |
| Egress | 10 TB/month | 1 GB/month from North America (unverified); sync is ~4.6 GB/month | 1,000 GiB/month |
| Disk runway at 153 MB/day, no pruning | ~150 GB after boot volume: ~2.7 years | ~20 GB after OS: ~4 months | $6 plan ~20 GiB after OS: ~4 months; $4 plan ~1 month. With 30-day pruning all are indefinite |
| RAM for Postgres + collector | ample | 1 GB: workable with small shared_buffers | $6: 1 GiB workable; $4: 512 MiB tight, not recommended |
| Main reliability risk | **Idle reclamation:** an instance can be reclaimed if over 7 days its CPU p95 < 20%, network < 20% and memory < 20% (A1). This collector is light, so it plausibly meets all three. The docs do not say pay-as-you-go accounts are exempt. Also "out of host capacity" when creating A1 instances. | Low: no idle reclamation in the terms seen. Free only in us-west1, us-central1, us-east1. | Lowest: paid service, no reclamation, standard SLA |
| Setup effort | Highest: card verification, VCN and security lists, capacity retries, ARM (aarch64) | Medium: billing account, firewall rules, avoiding paid add-ons | Lowest: create droplet, SSH key, done |

Hetzner: the cheapest EU plan (CPX02, 1 vCPU, 1 GB, 20 GB NVMe) is €5.49 to €6.49/month excl. VAT,
but its create button showed "currently unavailable", and the cheapest US plan is €17.99. Vultr's
pricing page could not be fetched (HTTP 403); third-party listings show a $5 plan with 1 GB and
25 GB NVMe (unverified).

## Recommendation

**A paid ~$6/month VPS (DigitalOcean 1 GiB / 25 GiB, or Vultr/Hetzner equivalent), running the
whole live collector, with 30-day retention.**
- The data it collects is irreplaceable. $72/year buys freedom from reclamation and capacity risk,
  and from egress or IPv4 billing surprises.
- 25 GiB holds about 4 months unpruned at 153 MB/day, so even a broken sync leaves months of slack.
- Oracle is the free fallback. It has the most resources, but its idle-reclamation rule targets
  exactly this kind of lightweight workload. Keeping utilisation above 20% artificially is fragile
  and against the spirit of the terms.
- GCP's free e2-micro is viable only with pruning (30 GB HDD) and may cost ~$4/month anyway if
  external IPv4 is billed (unverified).

## Architecture

```
VM (Ubuntu LTS)                                     Laptop
  systemd timer, every 5 min -> collector             daily: backfill previous UTC day (trades, bars)
     all jobs (trades -> option rows + 1s bars)       on wake + hourly: sync.py pulls from VM
  Postgres 16+, listens on localhost only     <-- SSH tunnel (key auth) --
  systemd timer, 15 min -> health.py               health.py (laptop) checks sync freshness
     alert: push/email (Windows toast not available)
  external dead-man's switch pinged each pass
```

- **Collector:** same code, all jobs, run by a
  systemd timer with `Persistent=true`. Time zone UTC. NTP on (recv_ts_ms depends on the VM clock).
- **Postgres:** bound to 127.0.0.1, never exposed. DATABASE_URL in a root-only env file.
  Nightly `pg_dump` of the last 2 days to the VM disk (cheap insurance until the sync runs).
- **Alerting:** health.py on the VM cannot raise a Windows toast. Use a push channel (email, or a
  service like ntfy) for "no quotes in 15 min". For "the VM itself is down", use an external
  dead-man's-switch service pinged after each pass. Free tiers of such services exist; terms not
  verified yet.

## Sync script (laptop pulls)

The laptop initiates because it is the machine that is sometimes off. It opens an SSH tunnel and
copies new rows in FK order, inside one transaction per batch:

1. `instruments`: upsert rows with `last_seen_ts_ms` > last synced value (same upsert as the
   collector, no key columns in SET).
2. `collector_runs`: rows with run_id > watermark and a finished status. Running rows wait for
   the next sync.
3. `option_quotes`, `future_quotes`, `index_prices`, `trades` (options): rows whose run_id was
   copied in step 2. `INSERT ... ON CONFLICT DO NOTHING`, so a re-run after a crash is harmless.
   `futures_bars_1s`: rows whose run_id was copied, with `ON CONFLICT DO UPDATE`. A later pass
   overwrites a bar with a newer run_id, so the last copy wins, as on the VM. The laptop's own
   backfill rebuilds whole days after that, and its bars are authoritative.
4. Record the new watermark in a `sync_state` table on the laptop. The VM deletes rows older
   than 30 days only if their run_id is at or below the watermark the laptop reported back.

**Key decision: run_id collisions.** run_id is an identity column on both databases, and the
laptop keeps creating runs (backfills). Fix: start the VM's identity at 10^12 (`ALTER TABLE
collector_runs ALTER COLUMN run_id RESTART WITH 1000000000000`), so VM runs can never collide with
laptop runs. Alternative: add a `source` column to collector_runs (cleaner, but changes keys).
**Cutover:** stop the laptop's live collector the same day the VM starts, so both never collect
the same slot (the UNIQUE (job, currency, scheduled_ts_ms) would reject the second copy anyway).
The laptop keeps only the backfill and sync tasks.

Volume: ~153 MB/day of rows means a few MB per hourly sync; a 2-week catch-up is ~2 GB.
Use COPY (psycopg `copy`) rather than row-by-row inserts.

## Checks before building
1. Deribit public API reachable from the VM's region (some exchanges geo-block cloud IP ranges;
   test with one `get_book_summary_by_currency` call before migrating).
2. Clock: compare VM `recv_ts_ms` against Deribit `exchange_ts_ms` for a day.
3. Run the VM collector alongside the laptop for 1 to 2 days (VM writing to its own DB), then
   compare row counts per slot before cutover.
4. Bars sync conflict: a live bar for day D synced after the laptop's backfill of D would
   overwrite a history-built bar. Rule: the sync skips bars older than the latest backfilled day.

## Open items for you
- Budget: paid VPS (~$6/month, recommended) vs Oracle free with reclamation risk.
- Region: Deribit's matching engine is in London (Equinix LD4, not verified here). Latency does not
  matter for 5-minute snapshots, so the choice is about price and availability, not proximity.
- Push channel for alerts (email vs a push service).
