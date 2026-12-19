"""Read-only RSS ablation audit and paired statistics (no simulator/model dependencies)."""
import csv
import hashlib
import json
import lzma
import math
import shutil
import sqlite3
import tempfile
from collections import defaultdict
from contextlib import closing, contextmanager
from pathlib import Path
from statistics import mean

from rss.evolve.ablations import ARMS

# Fields consumed by generation or training. Output paths and arm-specific switches
# are deliberately not part of the comparison.
SETTINGS = ("model temperature sample_batch micro_batch token_budget segment_cap max_segments "
            "max_choices mask_mode profile protocol turn_protocol group_size subgroup_size "
            "lr sft_lr kl_coef kl_mode clip denom_mode target_kl_per_token max_shrinks "
            "fb_window replay_page replay_budget_cap replay_max_reuse replay_node_budget "
            "replay_allow_cross_prefix").split()


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _require(test, message):
    if not test:
        raise ValueError(message)


def _sha(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


@contextmanager
def _ledger(root):
    """Never create -wal/-shm files alongside external runs. Refuse live snapshots."""
    path = root / "record.sqlite"
    with tempfile.TemporaryDirectory() as tmp:
        if path.is_file():
            wal = root / "record.sqlite-wal"
            _require(not wal.exists() or not wal.stat().st_size, "uncheckpointed WAL")
        else:
            path = Path(tmp) / "record.sqlite"
            with lzma.open(root / "record.sqlite.xz") as src, path.open("wb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            db.row_factory = sqlite3.Row
            yield db


def _config(root, case, rounds, draws, epochs, pool_size):
    cfg = _read(root / "record_config.json")
    arm = case["arm"]
    _require(arm in ARMS, f"unknown arm {arm}")
    cfg.setdefault("ablation", "rss")  # archived, unmodified RSS
    expected = dict(instance=case["instance"], seed=case["seed"], ablation=arm, rounds=rounds,
                    slots=draws, plans_per_round=draws, bootstrap_pool=pool_size, bootstrap_keep=48,
                    bootstrap_fraction=0.5, bootstrap_epochs=0 if arm == "no_sd" else epochs,
                    bootstrap_rules=False, search_policy="evolve", update_every=1,
                    turn_protocol="absolute_makespan_turn_v2", trajectory_reuse=arm != "no_replay",
                    update_mode="grpo" if arm == "grpo" else "pg")
    bad = [f"{k}={cfg.get(k)!r} expected {v!r}" for k, v in expected.items() if cfg.get(k) != v]
    bad += [k for k in ("init_ckpt", "register_traces", "register_seed_library", "seed_rules")
            if cfg.get(k)]
    _require(not bad, ", ".join(bad))
    return cfg


def _startup(root, cfg, db):
    boot = _read(root / "bootstrap.json")
    pool, = [v for v in boot["registered"] if v.get("source") == "reconstructed_pool"]
    rows = db.execute("""select draw_id, actual_json, J, terminal, replay_ok, exact
                         from draw where round_id=0 order by draw_id""").fetchall()
    orders = {r["draw_id"]: [json.loads(r["actual_json"]), r["J"]] for r in rows}
    selected = pool["sft_targets"]
    _require(all(r["terminal"] == "completed" and r["exact"] and r["replay_ok"] and
                 r["J"] is not None and math.isfinite(r["J"]) for r in rows), "invalid boot order")
    _require(pool["pool"] == cfg["bootstrap_pool"]
             and pool["registered_orders"] == len(orders) == len(rows)
             and pool["targets"] == pool["kept"] == len(selected) <= 48
             and not pool.get("rule_examples"), "startup pool counts")
    _require(boot["B0"] == min((v[1] for v in orders.values()), default=None), "B0 mismatch")
    _require(len({s["draw"] for s in selected}) == len(selected) and all(
        s["label_ids"] and s["J"] == orders[s["draw"]][1] for s in selected), "invalid SFT targets")
    sft = pool["sft"]
    _require(sft["epochs"] == (cfg["bootstrap_epochs"] if selected else 0), "actual SFT epochs")
    # Old ledgers retain the registered pool and selected labels, not all failed draws.
    return dict(B0=boot["B0"], pool_sha256=pool.get("pool_sha256"),
                registered_sha256=_sha([pool["prompt_sha"], pool["completed"], orders]),
                selected_sha256=_sha(selected), selected=len(selected), registered=len(rows),
                sft_epochs=sft["epochs"], sft_seconds=sft.get("seconds"),
                pool_seconds=pool.get("seconds"), adapter_after=sft.get("adapter_after"),
                settings={k: cfg.get(k) for k in SETTINGS})


def _quantile(values, p):
    if values:
        pos = (len(values) - 1) * p  # linear interpolation, includes both endpoints
        lo = int(pos)
        return values[lo] + (values[math.ceil(pos)] - values[lo]) * (pos - lo)


def _stats(rows):
    costs = sorted(d["J"] for d in rows if d["verified"])
    dead = sum(d["outcome"] == "physical_deadlock" for d in rows)
    return dict(proposals=len(rows), completed=len(costs), deadlocks=dead,
                incomplete=len(rows) - len(costs) - dead,
                technical_errors=sum(d["technical_error"] for d in rows),
                feasible_rate=len(costs) / len(rows) if rows else None,
                best=min(costs, default=None), q25=_quantile(costs, .25),
                median=_quantile(costs, .5), q75=_quantile(costs, .75))


def _split(rows):
    result = _stats(rows)
    for src in ("fresh", "replay"):
        group = _stats([d for d in rows if d["source"] == src])
        result.update({f"{src}_{k}": v for k, v in group.items()})
    return result


def _proposal(case, row, credit):
    anchor = json.loads(row["anchor_json"])
    info = anchor["system"]
    _require(isinstance(info["root"], bool), "missing proposal source")
    verified = bool(row["terminal"] == "completed" and row["exact"] and row["replay_ok"]
                    and row["rss_proposed"] and row["J"] is not None)
    if verified:
        _require(math.isfinite(row["J"]) and row["J"] >= 0, "invalid makespan")
    elif info.get("physical_deadlock"):
        _require(not row["rss_proposed"], "deadlock marked successful")
    J = row["J"] if verified else None
    outcome = ("completed" if verified else
               "physical_deadlock" if info.get("physical_deadlock") else "incomplete")
    if credit:
        _require(credit["J"] == J and credit["root"] == info["root"]
                 and credit["outcome"] in (outcome, "unscored"),
                 f"credit mismatch {row['draw_id']}")
    if case["arm"] == "no_replay":
        _require(info["root"] and not anchor.get("prefix") and not any(info.get(k) for k in
                 ("archive_cases", "archive_choices", "archive_contrast", "revision",
                  "parent_draw", "reference_draw", "plan_example", "replay_kind", "scheduling_plan"))
                 and not any(seg.get(k) for seg in info.get("segments", [])
                             for k in ("replay_handoff", "opportunity_card", "resource_cards",
                                       "resource_rule")),
                 f"archive used in no_replay {row['draw_id']}")
    grpo = credit.get("grpo") or {}
    turns = credit.get("turns", [])
    if case["arm"] == "trajectory" and turns:
        old = math.fsum(t["active"] * t["raw_turn_advantage"] for t in turns)
        new = math.fsum(t["active"] * t["advantage"] for t in turns)
        _require(len({t["advantage"] for t in turns}) == 1
                 and math.isclose(old, new, abs_tol=1e-10), "trajectory weight mismatch")
    if case["arm"] == "grpo":
        _require(credit["delivery_gain"] is None and credit["utility"] is None
                 and all(t["advantage"] == grpo["advantage"] for t in turns)
                 and grpo["reason"] in ("paired", "tie", "incomplete")
                 and (grpo["reason"] == "paired") == (abs(grpo["advantage"]) == 1.)
                 and grpo["advantage"] in (-1., 0., 1.), "GRPO credit mismatch")
    return dict(**case, round=row["round_id"], slot=row["slot"], draw_id=row["draw_id"],
                source="fresh" if info["root"] else "replay", outcome=outcome, verified=verified, J=J,
                terminal=row["terminal"], failure=info.get("failure"), policy_id=row["policy_id"],
                technical_error=outcome == "incomplete" and info.get("failure") in (
                    "illegal action in model segment", "invalid simulated clock advance",
                    "invalid or empty model segment", "unexpected simulator terminal",
                    "full replay did not match the completed segments"),
                wave=info.get("wave"), parent_draw=info.get("parent_draw"), parent_J=row["parent_j"],
                position=row["position"], archive_cases=len(info.get("archive_cases", [])),
                start_group=info.get("start_group"), duplicate_of=row["duplicate_of"],
                delivery_gain=credit.get("delivery_gain"), utility=credit.get("utility"),
                turns=len(turns) if credit else None,
                free_actions=sum(len(t["action_indices"]) for t in turns) if credit else None,
                grpo_reason=grpo.get("reason"), grpo_advantage=grpo.get("advantage"),
                M_PG=(credit.get("absorption") or {}).get("M_PG"))


def _total(rows, key):
    return sum(r[key] for r in rows) if all(r[key] is not None for r in rows) else None


def _block(db, case, record, draws, previous):
    r = record["round_id"]
    update = json.loads(record["stats_json"])
    policy = record["policy_version"]
    _require(record["status"] in ("done", "skipped") and update["rounds"] == [r]
             and update["policy_version"] == policy
             and (previous is None or previous == policy), f"invalid block/policy at round {r}")
    arm = case["arm"]
    if arm == "no_online":
        _require(update.get("shadow_only") and not update["updated"]
                 and update["policy_version_after"] == policy and not update.get("attempts"),
                 f"no_online update at round {r}")
    else:
        _require(not update.get("shadow_only"), f"unexpected frozen update at round {r}")
    if arm in ("trajectory", "grpo"):
        _require(update.get("advantage_mode") == arm, f"wrong advantage at round {r}")
    credit = {s["draw_id"]: s for s in update["turn_credit"]}
    batch = []
    for d in db.execute("""select round_id, slot, draw_id, lane, terminal, exact, replay_ok,
                           rss_proposed, J, policy_id, parent_j, position, duplicate_of, anchor_json
                           from draw where round_id=? order by slot""", (r,)):
        _require(d["lane"] == "system" and d["policy_id"] == policy,
                 f"non-system or policy mismatch at {d['draw_id']}")
        batch.append(_proposal(case, d, credit.pop(d["draw_id"])))
    _require([d["slot"] for d in batch] == list(range(draws)) and not credit
             and len(update["turn_credit"]) == draws, f"draw count or slot mismatch round {r}")
    stats = _split(batch)
    winner = next((d for d in batch if d["verified"] and d["J"] == stats["best"]), {})
    cost = json.loads(record["metrics_json"]).get("proposal_cost") or {}
    absorb = update.get("turn_absorption") or {}
    grpo = update["turn_rounds"][0].get("grpo") or {}
    if arm == "grpo":
        _require(grpo["groups"] * 2 == draws and grpo["nonzero_proposals"] == sum(
            d["grpo_reason"] == "paired" for d in batch)
            and (not update["updated"] or update["update_mode"] == "grpo"),
            f"GRPO group mismatch at round {r}")
    stats.update(round_best=stats.pop("best"), best_source=winner.get("source"),
                 best_draw=winner.get("draw_id"), seconds=record["seconds"],
                 model_calls=cost.get("model_calls"), generated_tokens=cost.get("generated_tokens"),
                 proposal_seconds=cost.get("seconds"), score_model_calls=cost.get("score_model_calls"),
                 update_seconds=update.get("seconds"),
                 policy_id=policy, policy_after=update["policy_version_after"],
                 updated=bool(update["updated"]), update_status=absorb.get("status"),
                 shadow_only=bool(update.get("shadow_only")))
    stats.update({k: update.get(k) for k in ("pg_loss", "kl", "post_kl_per_token", "grad_norm",
                                              "tokens", "nonzero_advantages", "clip_frac", "clip_tokens")})
    stats.update({k: absorb.get(k) for k in ("M_PG", "M_G", "M_U", "aligned", "opposed",
                                            "measured_turns")})
    stats["free_actions"] = _total(batch, "free_actions")
    stats.update({"grpo_" + k: grpo.get(k) for k in ("groups", "complete_groups", "nonflat_groups",
                 "flat_groups", "incomplete_groups", "valid_proposals", "nonzero_proposals",
                 "excluded_proposals", "coverage")})
    return stats, batch


def _run(root, case, rounds, draws, epochs, pool_size):
    cfg = _config(root, case, rounds, draws, epochs, pool_size)
    by_round, proposals = [], []
    with _ledger(root) as db:
        audit = _startup(root, cfg, db)
        if case["arm"] == "no_replay" and db.execute(
                "select 1 from sqlite_master where type='table' and name='prompt'").fetchone():
            # Look at the actual stored prompts as well as the draw metadata.
            # This also covers feedback that does not create a resource card.
            _require(not db.execute("select 1 from prompt where kind='archive_choice' limit 1").fetchone(),
                     "archive navigation in no_replay")
            forbidden = ("# Historical comparison", "Cases you selected:", "Previous plan:",
                         "First wave this round:", "Best verified schedule in this run",
                         "Best verified startup schedule", "chosen draft cuts", "duration by first choice:")
            count = 0
            for sha, prompt in db.execute("select sha,text from prompt where kind='system_segment'"):
                _require(not any(phrase in prompt for phrase in forbidden),
                         f"historical prompt in no_replay {sha}")
                count += 1
            audit["independent_prompts_checked"] = count
        best = audit["B0"]
        first, source = (0, "bootstrap") if best is not None else (None, None)
        previous = audit["adapter_after"]
        _require(db.execute("select count(*) from draw where round_id>0").fetchone()[0]
                 == rounds * draws, "incomplete proposal ledger")
        _require(db.execute("select count(*) from block").fetchone()[0] == rounds,
                 "incomplete update ledger")
        for record in db.execute("""select r.round_id,r.metrics_json,r.incumbent_before,
                    r.incumbent_after,r.seconds,b.status,b.policy_version,b.stats_json
                    from round r left join block b on r.round_id=b.block_id
                    where r.round_id>0 order by r.round_id"""):
            r = record["round_id"]
            _require(r == len(by_round) + 1 and record["incumbent_before"] == best,
                     f"round/incumbent_before mismatch at {r}")
            stats, batch = _block(db, case, record, draws, previous)
            previous = stats["policy_after"]
            candidate = stats["round_best"]
            improved = candidate is not None and (best is None or candidate < best)
            if improved:
                best, first, source = candidate, r, stats["best_source"]
            _require(best == record["incumbent_after"], f"incumbent_after mismatch at {r}")
            by_round.append(dict(**case, round=r, B0=audit["B0"], incumbent=best,
                                 incumbent_before=record["incumbent_before"],
                                 incumbent_source=source, improved=improved, **stats))
            proposals.extend(batch)
        _require(len(by_round) == rounds, "incomplete round ledger")
    stats = _split(proposals)
    stats["online_best"] = stats.pop("best")
    for key in ("seconds", "model_calls", "score_model_calls", "generated_tokens", "proposal_seconds", "update_seconds",
                "grpo_complete_groups", "grpo_nonflat_groups", "grpo_nonzero_proposals"):
        stats[key] = _total(by_round, key)
    stats["free_actions"] = _total(proposals, "free_actions")
    stats["startup_plus_round_seconds"] = (stats["seconds"] + audit["pool_seconds"] +
                                          (audit["sft_seconds"] or 0)
                                          if audit["pool_seconds"] is not None and stats["seconds"] is not None
                                          else None)
    summary = dict(**case, rounds=rounds, B0=audit["B0"], final_best=best, solved=best is not None,
                   first_best_round=first, best_source=source, **stats, updates=sum(
                       r["updated"] for r in by_round), policy_versions=len({r["policy_id"] for r in by_round}),
                   pool_seconds=audit["pool_seconds"], sft_seconds=audit["sft_seconds"],
                   anytime_gap_pct=None, delta_pct=None, vs_rss=None)
    return summary, by_round, proposals, audit


def check_run(run_dir, instance, seed, arm, *, rounds=96, draws=16, epochs=5, pool_size=384):
    """Return concrete problems for a single run. The queue can skip incomplete archives."""
    try:
        _run(Path(run_dir), dict(instance=instance, seed=seed, arm=arm), rounds, draws, epochs, pool_size)
    except (OSError, sqlite3.Error, ValueError, TypeError, IndexError, KeyError, EOFError,
            lzma.LZMAError) as exc:
        return [str(exc)]
    return []


def _phases(summary, rows):
    n = summary["rounds"]
    case = {k: summary[k] for k in ("instance", "seed", "arm")}
    spans = [("all", 1, n), ("first16", 1, min(n, 16))]
    spans += [(f"third{i+1}", n*i//3 + 1, n*(i+1)//3) for i in range(3)]
    for phase, start, end in spans:
        if start > end:
            continue
        batch = [d for d in rows if start <= d["round"] <= end]
        for src in ("all", "fresh", "replay"):
            yield dict(**case, phase=phase, start=start, end=end, source=src,
                       **_stats([d for d in batch if src == "all" or d["source"] == src]))

def _audit_group(group):
    errors, warnings = [], []
    for key in ("registered_sha256", "selected_sha256", "pool_sha256"):
        hashes = {value[3][key] for value in group.values()}
        if None in hashes:
            warnings.append(f"{key} unavailable in one or more runs")
        if len(hashes - {None}) > 1:
            errors.append(f"{key} differs")
    for k in SETTINGS:
        if len({v[3]["settings"][k] for v in group.values()}) > 1:
            errors.append(f"setting {k} differs")
    if len({v[3]["adapter_after"] for a, v in group.items() if a != "no_sd"}) > 1:
        warnings.append("post-SFT adapter versions differ")
    return errors, warnings


def _pair(group):
    """Paired relative effects need RSS. Anytime gap requires every arm solved."""
    if "rss" not in group:
        return []
    base = group["rss"][0]["final_best"]
    bests = [x[0]["final_best"] for x in group.values()]
    target = min(bests) if set(group) == set(ARMS) and None not in bests else None
    pairs = []
    for arm, (s, rounds, _, _) in group.items():
        if target and all(r["incumbent"] is not None for r in rounds):
            s["anytime_gap_pct"] = mean(100*(r["incumbent"]-target)/target for r in rounds)
        if arm == "rss":
            continue
        value = s["final_best"]
        if value is not None and base is not None:
            s["vs_rss"] = "win" if value < base else "loss" if value > base else "tie"
            if base > 0:
                s["delta_pct"] = 100*(value-base)/base
        pairs.append(dict(instance=s["instance"], seed=s["seed"], arm=arm, rss_final_best=base,
                          final_best=value, delta_pct=s["delta_pct"], vs_rss=s["vs_rss"],
                          anytime_target=target, anytime_gap_pct=s["anytime_gap_pct"],
                          rss_anytime_gap_pct=group["rss"][0]["anytime_gap_pct"]))
    # RSS can occur last in the manifest.
    for pair in pairs:
        pair["rss_anytime_gap_pct"] = group["rss"][0]["anytime_gap_pct"]
    return pairs


def _macro(summaries):
    # Average seeds within an instance first so a multi-seed task cannot dominate.
    for arm in ARMS:
        batch = [s for s in summaries if s["arm"] == arm]
        if not batch:
            continue
        row = dict(arm=arm, instances=len({s["instance"] for s in batch}), runs=len(batch),
                   solved=sum(s["solved"] for s in batch),
                   paired=sum(s["vs_rss"] is not None for s in batch))
        for result in ("win", "tie", "loss"):
            row[result] = sum(s["vs_rss"] == result for s in batch) if arm != "rss" else None
        for key in ("delta_pct", "anytime_gap_pct", "feasible_rate", "first_best_round",
                    "fresh_feasible_rate", "replay_feasible_rate", "seconds", "generated_tokens",
                    "model_calls", "startup_plus_round_seconds", "free_actions"):
            values = defaultdict(list)
            for s in batch:
                if s[key] is not None:
                    values[s["instance"]].append(s[key])
            row[key] = mean(mean(v) for v in values.values()) if values else None
            row[key + "_instances"] = len(values)
            row[key + "_runs"] = sum(map(len, values.values()))
        yield row


def _write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as dst:
        if rows:
            writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def _tables(out, eligible, aggregate, audit):
    """Keep absolute costs per instance, relative costs in the macro table."""
    labels = dict(rss="RSS", no_sd="w/o Self-Distillation", no_replay="w/o Experience Replay",
                  no_online="w/o Online Learning", trajectory="w/o Turn-wise Advantage", grpo="w/ GRPO")
    def show(v, factor=1):
        return "—" if v is None else f"{v * factor:.2f}"
    lines = ["# RSS 配对消融", "",
             "最终工期包含启动排程。相对变化为正表示变体工期更长。胜平负从变体角度统计。",
             f"未解 {len(audit['unsolved'])} 项，缺组 {len(audit['missing'])} 项，"
             f"核验错误 {len(audit['errors'])} 项，警告 {len(audit['warnings'])} 项。"
             "未通过核验的配对不参与比较。覆盖数见 macro_statistics.csv。", "",
             "| 方法 | 实例数 | 配对数 | ΔC (%) | Anytime Gap (%) | 完工率 (%) | 胜/平/负 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for a in aggregate:
        label = labels[a["arm"]]
        tally = "—" if a["arm"] == "rss" else f"{a['win']}/{a['tie']}/{a['loss']}"
        lines.append(f"| {label} | {a['instances']} | {a['paired']} | {show(a['delta_pct'])} | "
                     f"{show(a['anytime_gap_pct'])} | {show(a['feasible_rate'],100)} | {tally} |")
    cells = defaultdict(dict)
    for s in eligible:
        cells[s["instance"], s["seed"]][s["arm"]] = s
    for field,title in (("final_best","最终交付工期"), ("online_best","在线最优工期"),
                        ("first_best_round","首次达到最终工期的轮次"), ("median","完工提案中位工期")):
        lines.extend(["", f"## {title}", "", "| 实例 | Seed | " + " | ".join(labels[a] for a in ARMS) + " |",
                      "|---|---:|" + "---:|" * len(ARMS)])
        for (instance, seed), group in sorted(cells.items()):
            col = [group.get(a, {}).get(field) for a in ARMS]
            lines.append(f"| {instance} | {seed} | " +
                         " | ".join("—" if v is None else f"{v:g}" for v in col) + " |")
    (out/"comparison.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def analyze_runs(manifest, out_dir, *, rounds=96, draws=16, epochs=5, pool_size=384):
    """Collect finished runs only. Incomplete/invalid groups cannot create paired effects."""
    out = Path(out_dir).resolve()
    base = out
    if not isinstance(manifest, dict):
        base = Path(manifest).resolve().parent
        manifest = _read(Path(manifest))
    _require(manifest.get("version", 1) == 1, "unsupported manifest version")
    groups = defaultdict(dict)
    audit = dict(rounds=rounds, draws=draws, epochs=epochs, pool_size=pool_size, runs=[], groups=[], errors=[],
                 warnings=[], unsolved=[], missing=[])
    seen = set()
    invalid = set()
    for item in manifest["runs"]:
        case = {key: item[key] for key in ("instance", "seed", "arm")}
        key = case["instance"], case["seed"]
        arm = case["arm"]
        group = groups[key]
        root = (base / item["run_dir"]).resolve()
        _require(root != out and root not in out.parents, "output must be outside raw run directories")
        record = dict(**case, run_dir=str(root), status=item.get("status", "complete"))
        audit["runs"].append(record)
        if record["status"] != "complete":
            continue
        try:
            _require((key, arm) not in seen, "duplicate manifest entry")
            seen.add((key, arm))
            data = _run(root, case, rounds, draws, epochs, pool_size)
            record.update(data[3])
            group[arm] = data
            if not data[0]["solved"]:
                audit["unsolved"].append(case)
        except (OSError, sqlite3.Error, ValueError, TypeError, IndexError, KeyError, EOFError,
                lzma.LZMAError) as exc:
            record.update(status="invalid", error=str(exc))
            audit["errors"].append(f"{key} {arm} {exc}")
            invalid.add(key)
    summaries, per_round, per_draw, phases, pairs, eligible = [], [], [], [], [], []
    for key, group in groups.items():
        errors, warnings = _audit_group(group)
        audit["errors"].extend(f"{key} {e}" for e in errors)
        audit["warnings"].extend(f"{key} {w}" for w in warnings)
        missing = [arm for arm in ARMS if arm not in group]
        audit["missing"].extend(dict(instance=key[0], seed=key[1], arm=arm) for arm in missing)
        comparable = not errors and key not in invalid
        audit["groups"].append(dict(instance=key[0], seed=key[1], comparable=comparable,
                                    missing_arms=missing, errors=errors, warnings=warnings))
        if comparable:
            pairs.extend(_pair(group))
        for s, rs, ds, _ in group.values():
            s["comparable"] = comparable
            summaries.append(s)
            if comparable:
                eligible.append(s)
            per_round.extend(rs)
            per_draw.extend(ds)
            phases.extend(_phases(s, ds))
    audit.update(valid=not audit["errors"], complete=bool(groups) and not audit["missing"]
                 and not audit["errors"])
    out.mkdir(parents=True, exist_ok=True)
    aggregate = list(_macro(eligible))
    _tables(out, eligible, aggregate, audit)
    for kind, rows in (("run", summaries), ("round", per_round), ("proposal", per_draw),
                       ("phase", phases), ("paired", pairs), ("macro", aggregate)):
        _write(out / f"{kind}_statistics.csv", rows)
    (out / "ablation_audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False,
                                             ensure_ascii=False) + "\n", encoding="utf-8")
    return audit
