# Current state — 2026-10-25 PT

**VM restarted by the user at `lei1liu@89.169.110.239` (2026-10-25 PT).**
The new IP's ED25519 and RSA public keys match the previously trusted `195.242.10.14` keys.
BF16 H28 revalidated exact H16/B1: 9/9 tests, 30/30 scored shapes, `1.247486×`
(H26 `1.2467×`); all six load drifts are within the preregistered 5% guard. GPU work may resume
through the single ready-queue worker and `run.sh --lock`.
MoE H26–H33 are complete. H31 preserves a `1.016125×` combinable local winner; no new candidate meets the full promotion gate.
This file is a dated snapshot. Per-problem Backlogs/results and live jobs take precedence over copied ranks.

## Last measured status

Speedups are geometric means over loads vs SGLang. The five 2026-10-25 promotion jobs all passed without flags and **no judge job is queued**. Every problem now has a scored row. The overall leaderboard reports four counted problems and rank **#209**, up from #689 before this promotion wave.

The recorded H100 endpoint is `lei1liu@195.242.10.14`, with identity `/Users/cokeice/.ssh/nebius_personal`. Before the user stopped it, the rebuilt VM passed BF16 H26 calibration: 9/9 tests, 30/30 scored shapes and `1.2467×`, only `0.36%` below H19. The architecture round completed attention H21–H24, prefill H30–H31, BF16 H27 and decode H28. The subsequent MoE H26–H33 round preserved a small candidate but produced no score-ready promotion or new judge job.

| Problem | Judge best | On the board | Current top-10 cutoff | Authoritative locked H100 candidate | Exact candidate state |
|---|---|---|---|---|---|
| muse_bf16_proj | S01 `1.2426×` (`af689c18`) | rank #353, `1.2426×` | `1.5406×` | H16/H19 `1.2512×`, 9/9 tests and 30/30 shapes | scored `dev/versions/h16_b1_flat.py`; H27 runtime X-pack closed at its absolute floor |
| muse_attention_decode | S02 `1.5362×` (`4c7efa8a`) | rank #361, `1.5362×` | `2.5379×` | H08/H12 `1.6268×`, 16/16 tests | current `submission.py` = `dev/h08.py`; H21-H24 producer/cluster families closed |
| muse_moe_w4a16 | S02 `1.8059×` (`277e5082`) | rank #231, `1.8059×` | `2.3724×` | E04/H14 `1.6473×`, 5/5 tests plus 6 quick guards | `submission.py` = `dev/versions/submission_e04.py`; H30 closes measured persistent-X core; H31 retained at `1.016125×` vs E04; H32/H33 below promotion |
| muse_decode_layer | S01 `1.6059×` (`fce21c66`) | rank #209, `1.6059×` | `2.1665×` | H23/H24 `1.5853×`, 13/13 tests | scored `dev/versions/submission_h23_attn_h08.py`; H28 resident-boundary family closed |
| muse_prefill_layer | S01 `1.3130×` (`e0e22db3`) | rank #224, `1.3130×` | `1.8132×` | E04/H24 `1.2841×`, 5/5 tests | current `submission.py` = `dev/versions/e04_submission.py`; H30 multi-WG and H31 dual-stream routes closed |


## Next work

- No score-ready candidate. MoE H26 measured the previously unmeasured traffic/handoff floor at `124.416 µs`, below its necessary ceiling. H27/H28 were invalid probes; H29 corrected the selected-expert count. H30's valid G1-only core took `493.088 µs`, exceeding the complete-candidate `152.956 µs` ceiling and closing that measured implementation.
- Preserve MoE H31's conditional fused-finalize candidate: three seeds over six loads gave `1.016125×` vs exact E04, with no load over 1% slower. It is a measured combinable gain, below the `1.02×` full-candidate promotion gate. H32/H33 yielded only `1.014333×`/`1.012929×`; seek an independent GEMM gain rather than more route/finalize variants. Keep `submission.py` unchanged.
- `python3 tools/h100/ready_queue.py status` is the queue authority. Queue state is machine-local in the common Git directory; this dated snapshot and exported H26–H33 evidence do not establish a new machine's live queue. Do not dispatch while the VM is stopped.
- On a restarted/replaced node, coordinate one exact, versioned incumbent revalidation with a preregistered tolerance and SHA-256 before new GPU experiments. Do not replay an incumbent just to fill idle time.
- Current endpoint, when restarted: `lei1liu@195.242.10.14`, identity `/Users/cokeice/.ssh/nebius_personal`. Host-key changes require independent confirmation; never disable host checking.
