# Current state — 2026-10-25 PT

**VM stopped by the user. Do not reconnect or start GPU work until the user restarts it.**
H26 MoE is preregistered in its experiment log; it has no result yet. It is not an automatically queued task.
This file is a dated snapshot. Per-problem Backlogs/results and live jobs take precedence over copied ranks.

## Last measured status

Speedups are geometric means over loads vs SGLang. The five 2026-10-25 promotion jobs all passed without flags and **no judge job is queued**. Every problem now has a scored row. The overall leaderboard reports four counted problems and rank **#209**, up from #689 before this promotion wave.

The current H100 endpoint is `lei1liu@195.242.10.14`; use the explicit identity `/Users/cokeice/.ssh/nebius_personal`. The fresh VM was rebuilt with `tools/h100/setup.sh` and BF16 H26 passed 9/9 tests, 30/30 scored shapes and `1.2467x`, only `0.36%` below H19. The replacement node is calibrated. The first resumed architecture round is complete: attention H21-H24, prefill H30-H31, MoE H24-H25, BF16 H27 and decode H28 all produced valid stop decisions; none yielded a score-ready candidate, so no new judge job is queued.

| Problem | Judge best | On the board | Current top-10 cutoff | Authoritative locked H100 candidate | Exact candidate state |
|---|---|---|---|---|---|
| muse_bf16_proj | S01 `1.2426×` (`af689c18`) | rank #353, `1.2426×` | `1.5406×` | H16/H19 `1.2512×`, 9/9 tests and 30/30 shapes | scored `dev/versions/h16_b1_flat.py`; H27 runtime X-pack closed at its absolute floor |
| muse_attention_decode | S02 `1.5362×` (`4c7efa8a`) | rank #361, `1.5362×` | `2.5379×` | H08/H12 `1.6268×`, 16/16 tests | current `submission.py` = `dev/h08.py`; H21-H24 producer/cluster families closed |
| muse_moe_w4a16 | S02 `1.8059×` (`277e5082`) | rank #231, `1.8059×` | `2.3724×` | E04/H14 `1.6473×`, 5/5 tests plus 6 quick guards | current `submission.py` = `dev/versions/submission_e04.py`; H24 compression and H25 persistent-X gates closed |
| muse_decode_layer | S01 `1.6059×` (`fce21c66`) | rank #209, `1.6059×` | `2.1665×` | H23/H24 `1.5853×`, 13/13 tests | scored `dev/versions/submission_h23_attn_h08.py`; H28 resident-boundary family closed |
| muse_prefill_layer | S01 `1.3130×` (`e0e22db3`) | rank #224, `1.3130×` | `1.8132×` | E04/H24 `1.2841×`, 5/5 tests | current `submission.py` = `dev/versions/e04_submission.py`; H30 multi-WG and H31 dual-stream routes closed |


## Next work

- No score-ready candidate. The latest architecture gates closed attention H21–H24, BF16 H27, decode H28 and prefill H30–H31. MoE H26 is a pending capacity-based measurement of H25's previously unmeasured floor; read its exact entry before deciding whether to run it.
- The workflow ready queue is empty. New-style ready jobs appear in `python3 tools/flow.py status`; legacy pending entries remain discoverable in `python3 tools/workflow_context.py <problem>`.
- On a restarted/replaced node, coordinate one exact, versioned incumbent revalidation with a preregistered tolerance and SHA-256 before new GPU experiments. Do not replay an incumbent just to fill idle time.
- Current endpoint, when restarted: `lei1liu@195.242.10.14`, identity `/Users/cokeice/.ssh/nebius_personal`. Host-key changes require independent confirmation; never disable host checking.
