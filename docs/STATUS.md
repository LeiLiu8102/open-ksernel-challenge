# Current state — 2026-10-25 PT

**VM restarted by the user at `lei1liu@89.169.110.239` (2026-10-25 PT).**
The new IP's ED25519 and RSA public keys match the previously trusted `195.242.10.14` keys.
BF16 H28 revalidated exact H16/B1: 9/9 tests, 30/30 scored shapes, `1.247486×`
(H26 `1.2467×`); all six load drifts are within the preregistered 5% guard. GPU work may resume
through the single ready-queue worker and `run.sh --lock`.
MoE H34 and BF16 H30 missed their preregistered performance gates. Decode H30 passed
correctness but missed its second-router preservation gate (`1.003278×` fixed versus
`1.000773×` selected). Standalone MoE H31 preserves a `1.016125×` combinable local winner;
no new candidate meets the full promotion gate.
This file is a dated snapshot. Per-problem Backlogs/results and live jobs take precedence over copied ranks.

## Last measured status

Speedups are geometric means over loads vs SGLang. The five earlier 2026-10-25 promotion jobs all passed without flags. Every problem has a scored row; the last recorded overall leaderboard reports four counted problems and rank **#209**, up from #689 before that promotion wave. This H100-only round sent no official jobs; inspect live official jobs before any future submission.

The current H100 endpoint is `lei1liu@89.169.110.239`, with identity `/Users/cokeice/.ssh/nebius_personal`; the previous endpoint was `195.242.10.14`. Before the user stopped it, the rebuilt VM passed BF16 H26 calibration at `1.2467×`. Restart H28 reproduced `1.247486×` with the same frozen candidate and gates. The new round completed MoE H34, BF16 H30, decode H30 and attention H25 without producing a promotion candidate or using an official judge job. Decode H29 was harness-invalid and repaired under H30; BF16 H29 was cancelled before GPU execution after control review. All seven queue records were analyzed and the idle local worker was stopped at handoff; inspect live queue state before the next run.

| Problem | Judge best | On the board | Current top-10 cutoff | Authoritative locked H100 candidate | Exact candidate state |
|---|---|---|---|---|---|
| muse_bf16_proj | S01 `1.2426×` (`af689c18`) | rank #353, `1.2426×` | `1.5406×` | H16/H19 `1.2512×`, 9/9 tests and 30/30 shapes; restart H28 `1.247486×` | scored `dev/versions/h16_b1_flat.py`; H27 runtime X-pack closed; H30 matched bulk-W misses transport margin |
| muse_attention_decode | S02 `1.5362×` (`4c7efa8a`) | rank #361, `1.5362×` | `2.5379×` | H08/H12 `1.6268×`, 16/16 tests | current `submission.py` = `dev/h08.py`; H25 fixed cooperative cadence passed validity but partial core is 3.00× slower than complete H08 |
| muse_moe_w4a16 | S02 `1.8059×` (`277e5082`) | rank #231, `1.8059×` | `2.3724×` | E04/H14 `1.6473×`, 5/5 tests plus 6 quick guards | `submission.py` = `dev/versions/submission_e04.py`; H31 retained at `1.016125×` vs E04; H34 active-N specialization is 0.48% slower |
| muse_decode_layer | S01 `1.6059×` (`fce21c66`) | rank #209, `1.6059×` | `2.1665×` | H23/H24 `1.5853×`, 13/13 tests | scored `dev/versions/submission_h23_attn_h08.py`; H28 resident-boundary family closed; H30 conditional finalize not adopted |
| muse_prefill_layer | S01 `1.3130×` (`e0e22db3`) | rank #224, `1.3130×` | `1.8132×` | E04/H24 `1.2841×`, 5/5 tests | current `submission.py` = `dev/versions/e04_submission.py`; H30 multi-WG and H31 dual-stream routes closed |


## Operational notes

- Per-problem `EXPERIMENTS.md` Backlogs own next hypotheses and decisions. This snapshot does not maintain a parallel work list.
- `python3 tools/h100/ready_queue.py status` is the queue authority. Its state is machine-local in the common Git directory; exported evidence does not establish a new machine's live queue.
- Restart calibration H28 is complete for this endpoint. A future node change needs a fresh exact versioned revalidation before new probes. Host-key changes require independent confirmation; never disable host checking.
