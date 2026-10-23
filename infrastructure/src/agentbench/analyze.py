"""Join proxy logs + run metadata + harness reports into the paper's tables.

The unit of analysis is a *cell* = (agent, cache_cfg). cache_cfg labels the
serving/KV-cache config under test (e.g. nocache vs vllm vs lmcache), so the
same agent run under two KV configs produces two rows you can diff directly.

Outputs per cell:
  resolve_rate, apply_rate, llm_calls/inst, prompt/completion tokens/inst,
  cache_hit_rate, mean TTFT, decode tok/s, wall-clock/inst,
  tokens_per_resolved, EuTB curve (resolve rate vs token budget),
plus:
  - cache_compare.csv: KV-cache metrics pivoted (agent x cache_cfg) — the
    headline table for the KV-cache study.
  - an accuracy-vs-efficiency Pareto scatter (PNG + CSV), markers per cache_cfg.

⚠️ cache_hit_rate here is derived from the proxy's `cached_tokens`, which
reflects vLLM's *native on-GPU prefix cache*. LMCache CPU-tier hits may NOT
surface in that field depending on the vLLM/LMCache version — treat mean_ttft_s
and decode_tok_per_s as the in-band ground truth for the offload effect, and
cross-check against scraped LMCache metrics (scripts/scrape_vllm_metrics.sh).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def load_jsonl(path: Path) -> pd.DataFrame:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return pd.DataFrame(rows)


def load_resolved_ids(report_path: Path) -> set[str]:
    """Harness writes a report json containing resolved instance ids."""
    if not report_path.exists():
        return set()
    data = json.loads(report_path.read_text())
    for key in ("resolved_ids", "resolved", "resolved_instances"):
        if key in data and isinstance(data[key], list):
            return set(data[key])
    return set()


def split_run_id(req: pd.DataFrame) -> pd.DataFrame:
    """run_id = agent/instance_id/attempt/cache_cfg. Older 3-field run_ids
    (no cache_cfg) fall back to cache_cfg='default'."""
    parts = req["run_id"].str.split("/", n=3, expand=True)
    req["agent"] = parts[0]
    req["instance_id"] = parts[1]
    req["attempt"] = parts[2]
    req["cache_cfg"] = parts[3] if parts.shape[1] > 3 else "default"
    req["cache_cfg"] = req["cache_cfg"].fillna("default")
    return req


def cell_meta(cell_dir: Path) -> tuple[str, str, pd.DataFrame]:
    """Return (agent, cache_cfg, meta_df) for one output cell directory."""
    meta = load_jsonl(cell_dir / "run_meta.jsonl")
    agent = meta["agent"].iloc[0]
    cache_cfg = meta["cache_cfg"].iloc[0] if "cache_cfg" in meta.columns else "default"
    return agent, cache_cfg, meta


def per_cell_table(results_dir: Path) -> pd.DataFrame:
    req = split_run_id(load_jsonl(results_dir / "requests.jsonl"))

    rows = []
    for cell_dir in sorted(d for d in results_dir.iterdir() if d.is_dir() and (d / "run_meta.jsonl").exists()):
        agent, cache_cfg, meta = cell_meta(cell_dir)
        resolved = load_resolved_ids(cell_dir / "report.json")
        r = req[(req["agent"] == agent) & (req["cache_cfg"] == cache_cfg)]

        per_inst = r.groupby("instance_id").agg(
            calls=("run_id", "size"),
            prompt_tokens=("prompt_tokens", "sum"),
            completion_tokens=("completion_tokens", "sum"),
            cached_tokens=("cached_tokens", "sum"),
            ttft=("ttft_s", "mean"),
            llm_time=("latency_s", "sum"),
        )
        meta = meta.set_index("instance_id").join(per_inst, how="left")
        meta["resolved"] = meta.index.isin(resolved)
        meta["total_tokens"] = meta["prompt_tokens"].fillna(0) + meta["completion_tokens"].fillna(0)

        n = len(meta)
        tok_total = meta["total_tokens"].sum()
        rows.append({
            "agent": agent,
            "cache_cfg": cache_cfg,
            "n_instances": n,
            "resolve_rate": meta["resolved"].mean(),
            "apply_rate": meta["patch_nonempty"].mean(),
            "calls_per_inst": meta["calls"].mean(),
            "prompt_tok_per_inst": meta["prompt_tokens"].mean(),
            "completion_tok_per_inst": meta["completion_tokens"].mean(),
            "cache_hit_rate": meta["cached_tokens"].sum() / max(meta["prompt_tokens"].sum(), 1),
            "mean_ttft_s": meta["ttft"].mean(),
            "decode_tok_per_s": meta["completion_tokens"].sum() / max(meta["llm_time"].sum(), 1e-9),
            "wall_clock_per_inst_s": meta["wall_clock_s"].mean(),
            "tokens_per_resolved": tok_total / max(meta["resolved"].sum(), 1),
            "timeout_rate": meta["timed_out"].mean(),
        })
    df = pd.DataFrame(rows)
    return df.sort_values(["agent", "cache_cfg"]) if not df.empty else df


def cache_compare(table: pd.DataFrame) -> pd.DataFrame:
    """Pivot the KV-cache-relevant metrics to (agent rows x cache_cfg cols) so
    each agent's response to the cache config is a single line to read."""
    metrics = ["cache_hit_rate", "mean_ttft_s", "decode_tok_per_s",
               "prompt_tok_per_inst", "wall_clock_per_inst_s", "resolve_rate"]
    wide = table.pivot_table(index="agent", columns="cache_cfg", values=metrics)
    wide.columns = [f"{m}__{cfg}" for m, cfg in wide.columns]
    return wide.reset_index()


def eutb_curve(results_dir: Path, budgets: list[int]) -> pd.DataFrame:
    """Effectiveness under Token Budget: an instance counts as resolved only if
    it was resolved AND its total token spend is within the budget."""
    req = split_run_id(load_jsonl(results_dir / "requests.jsonl"))
    spend = req.groupby(["agent", "cache_cfg", "instance_id"]).apply(
        lambda g: g["prompt_tokens"].sum() + g["completion_tokens"].sum(),
        include_groups=False,
    ).rename("tokens").reset_index()

    rows = []
    for cell_dir in sorted(d for d in results_dir.iterdir() if d.is_dir() and (d / "run_meta.jsonl").exists()):
        agent, cache_cfg, meta = cell_meta(cell_dir)
        resolved = load_resolved_ids(cell_dir / "report.json")
        s = spend[(spend["agent"] == agent) & (spend["cache_cfg"] == cache_cfg)].set_index("instance_id")["tokens"]
        n = len(meta)
        for b in budgets:
            ok = sum(1 for iid in meta["instance_id"] if iid in resolved and s.get(iid, float("inf")) <= b)
            rows.append({"agent": agent, "cache_cfg": cache_cfg, "budget_tokens": b, "eutb": ok / max(n, 1)})
    return pd.DataFrame(rows)


def loadgen_summary(results_dir: Path) -> pd.DataFrame:
    """Aggregate synthetic load (scripts/loadgen.py) by (cache_cfg, concurrency).

    run_id = loadgen/{cache_cfg}/c{concurrency}/u{uid}/r{req}. Throughput is the
    aggregate completion rate over the wall-clock window of the group, NOT a
    per-request rate — that's the serving metric you want under concurrency.
    """
    req = load_jsonl(results_dir / "requests.jsonl")
    lg = req[req["run_id"].str.startswith("loadgen/")].copy()
    if lg.empty:
        return pd.DataFrame()

    parts = lg["run_id"].str.split("/", expand=True)
    lg["cache_cfg"] = parts[1]
    lg["concurrency"] = parts[2].str.lstrip("c").astype(int)

    rows = []
    for (cfg, conc), g in lg.groupby(["cache_cfg", "concurrency"]):
        ttft = g["ttft_s"].dropna()
        window = (g["ts"] + g["latency_s"]).max() - g["ts"].min()
        window = max(window, 1e-9)
        rows.append({
            "cache_cfg": cfg,
            "concurrency": conc,
            "n_requests": len(g),
            "hit_rate": g["cached_tokens"].sum() / max(g["prompt_tokens"].sum(), 1),
            "mean_ttft_s": ttft.mean(),
            "p50_ttft_s": ttft.quantile(0.50),
            "p95_ttft_s": ttft.quantile(0.95),
            "mean_latency_s": g["latency_s"].mean(),
            "throughput_tok_s": g["completion_tokens"].sum() / window,
            "req_per_s": len(g) / window,
        })
    return pd.DataFrame(rows).sort_values(["cache_cfg", "concurrency"])


def loadgen_plot(lg: pd.DataFrame, out_png: Path) -> None:
    """p95 TTFT and cache hit-rate vs concurrency, one line per cache_cfg —
    the headline 'does the CPU tier hold under load?' figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for cfg, g in lg.groupby("cache_cfg"):
        g = g.sort_values("concurrency")
        ax1.plot(g["concurrency"], g["p95_ttft_s"], marker="o", label=cfg)
        ax2.plot(g["concurrency"], g["hit_rate"], marker="o", label=cfg)
    ax1.set_xlabel("concurrent users")
    ax1.set_ylabel("p95 TTFT (s)  →  worse")
    ax1.set_title("Tail latency under load")
    ax2.set_xlabel("concurrent users")
    ax2.set_ylabel("prefix-cache hit rate")
    ax2.set_title("Cache hit rate under load")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend(title="cache_cfg")
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)


def pareto_plot(table: pd.DataFrame, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    cfg_marker = {cfg: markers[i % len(markers)] for i, cfg in enumerate(sorted(table["cache_cfg"].unique()))}
    for _, row in table.iterrows():
        x = row["tokens_per_resolved"] / 1e6
        y = row["resolve_rate"] * 100
        ax.scatter(x, y, s=80, marker=cfg_marker[row["cache_cfg"]])
        ax.annotate(f"{row['agent']}/{row['cache_cfg']}", (x, y),
                    textcoords="offset points", xytext=(6, 4), fontsize=8)
    # legend mapping marker -> cache_cfg
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker=m, color="gray", linestyle="", label=cfg)
               for cfg, m in cfg_marker.items()]
    ax.legend(handles=handles, title="cache_cfg", loc="best")
    ax.set_xlabel("Tokens per resolved issue (millions)  →  less efficient")
    ax.set_ylabel("Resolve rate (%)  →  more accurate")
    ax.set_title("Coding agents: accuracy vs. token efficiency (fixed model, vLLM)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="results/report")
    p.add_argument("--budgets", default="100000,250000,500000,1000000,2000000")
    args = p.parse_args()

    results_dir = Path(args.results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    table = per_cell_table(results_dir)
    if not table.empty:
        table.to_csv(out / "summary.csv", index=False)
        print(table.to_string(index=False))

        if table["cache_cfg"].nunique() > 1:
            compare = cache_compare(table)
            compare.to_csv(out / "cache_compare.csv", index=False)
            print("\n=== KV-cache comparison (agent x cache_cfg) ===")
            print(compare.to_string(index=False))

        budgets = [int(b) for b in args.budgets.split(",")]
        eutb = eutb_curve(results_dir, budgets)
        eutb.to_csv(out / "eutb.csv", index=False)

        pareto_plot(table, out / "pareto.png")
        print(f"\nwrote {out}/summary.csv, eutb.csv, pareto.png (+ cache_compare.csv if >1 cfg)")
    else:
        print("no agent cells (run_meta.jsonl) found — skipping agent tables.")

    # Synthetic multi-user load (scripts/loadgen.py), if present.
    lg = loadgen_summary(results_dir)
    if not lg.empty:
        lg.to_csv(out / "loadgen.csv", index=False)
        loadgen_plot(lg, out / "loadgen.png")
        print("\n=== Multi-user load (cache_cfg x concurrency) ===")
        print(lg.to_string(index=False))
        print(f"\nwrote {out}/loadgen.csv, loadgen.png")


if __name__ == "__main__":
    main()
