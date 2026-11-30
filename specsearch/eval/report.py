"""Builds docs/results.md from results/. No number in that file is typed by hand."""

from __future__ import annotations

import collections
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from specsearch.eval.answer_run import (
    Answer,
    agent_run_dir,
    llm_run_dir,
    load_answers,
    net_score,
    outcome,
    tune_threshold,
)
from specsearch.eval.bootstrap import bootstrap_mean, paired_bootstrap
from specsearch.eval.compare import compare, device_of, holm
from specsearch.eval.failures import CAUSES, READING_CAUSES, cause
from specsearch.eval.harness import (
    PRIMARY,
    RESULTS_DIR,
    in_split,
    load_questions,
    load_scores,
    run_id_for,
)
from specsearch.eval.keycheck import (
    CHECK_FILE,
    GROUPS,
    PER_GROUP,
    SEED,
    group_of_vendor,
    read_sheet,
    wilson,
)
from specsearch.ingest.corpus import boavizta_add_methods
from specsearch.schemas import Question
from specsearch.structured.parser import ORIGINAL_VENDORS, VENDOR_RULES

Comparison = tuple[str, tuple[str, str], tuple[str, str]]


def _metrics(run_id: str) -> dict[str, float]:
    out: dict[str, float] = json.loads((RESULTS_DIR / run_id / "metrics.json").read_text())
    return out


def _runs(corpus: str, split: str) -> list[tuple[str, str]]:
    pairs = []
    for d in sorted(RESULTS_DIR.glob(f"{corpus}-{split}-*")):
        cfg = json.loads((d / "config.json").read_text())
        if (d / "metrics.json").exists():
            pairs.append((cfg["chunker"], cfg["retriever"]))
    return pairs


def funnel_table(corpus: str) -> list[str]:
    f = load_questions(corpus).funnel
    keys = [k for k in f if ":" not in k]
    rows = ["| Step | Count |", "|---|---:|"]
    return rows + [f"| {k.replace('_', ' ')} | {f[k]} |" for k in sorted(keys, key=lambda k: -f[k])]


def grid_table(corpus: str, split: str) -> list[str]:
    runs = _runs(corpus, split)
    retrievers = sorted({r for _, r in runs})
    chunkers = sorted({c for c, _ in runs})
    out = ["| chunker | " + " | ".join(retrievers) + " |", "|---|" + "---:|" * len(retrievers)]
    for c in chunkers:
        cells = [
            f"{_metrics(run_id_for(corpus, split, c, r))[PRIMARY]:.3f}" if (c, r) in runs else ""
            for r in retrievers
        ]
        out.append(f"| {c} | " + " | ".join(cells) + " |")
    return out


def detail_table(corpus: str, split: str, runs: list[tuple[str, str]]) -> list[str]:
    cols = [PRIMARY, "hit@10", "recall@10", "mrr@10", "ndcg@10", "doc_hit@10", "evidence_lost"]
    out = [
        "| chunker | retriever | " + " | ".join(cols) + " | p50 ms | p95 ms | chunks |",
        "|---|---|" + "---:|" * (len(cols) + 3),
    ]
    for c, r in runs:
        run_id = run_id_for(corpus, split, c, r)
        m, s = _metrics(run_id), load_scores(run_id)
        ids = sorted(s)
        mean, lo, hi = bootstrap_mean([s[i][PRIMARY] for i in ids], [device_of(i) for i in ids])
        cells = [f"{mean:.3f} [{lo:.3f}, {hi:.3f}]"] + [f"{m[k]:.3f}" for k in cols[1:]]
        out.append(
            f"| {c} | {r} | " + " | ".join(cells)
            + f" | {m['latency_p50_ms']:.1f} | {m['latency_p95_ms']:.1f} | {int(m['n_chunks'])} |"
        )  # fmt: skip
    return out


def comparison_table(corpus: str, split: str, items: list[Comparison]) -> list[str]:
    res = [
        compare(run_id_for(corpus, split, *a), run_id_for(corpus, split, *b)) for _, a, b in items
    ]
    adj = holm([r["p_value"] for r in res])
    out = [
        "| question | A | B | A | B | difference [95% CI] | p (Holm) | CI width vs naive |",
        "|---|---|---|---:|---:|---|---:|---:|",
    ]
    for (label, a, b), r, p in zip(items, res, adj, strict=True):
        width = r["ci_high"] - r["ci_low"]
        naive = r["naive_ci_high"] - r["naive_ci_low"]
        ratio = f"{width / naive:.2f}x" if naive > 0 else "n/a"
        out.append(
            f"| {label} | {a[0]} / {a[1]} | {b[0]} / {b[1]} | {r['mean_a']:.3f} | "
            f"{r['mean_b']:.3f} | {r['diff']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | "
            f"{p:.4f} | {ratio} |"
        )
    return out


COVERED = "Dell + Lenovo (rules in first parser)"
NOT_COVERED = "other vendors (no rules in first parser)"


def _vendor(q: Question) -> str:
    return q.family.split(":")[0]


def _groups(q: Question) -> list[str]:
    """Answer-table rows a question belongs to, besides "all answerable"."""
    v = _vendor(q)
    return [COVERED, v.capitalize()] if v in ORIGINAL_VENDORS else [NOT_COVERED]


def vendor_table(corpus: str, split: str, chunker: str, retriever: str) -> list[str]:
    """Primary metric per vendor for one setup, next to the phase 1 baseline."""
    info = {q.question_id: q for q in load_questions(corpus).questions}
    runs = {
        "chosen": load_scores(run_id_for(corpus, split, chunker, retriever)),
        "baseline": load_scores(run_id_for(corpus, split, "fixed", "minilm")),
    }
    by_vendor: dict[str, list[str]] = collections.defaultdict(list)
    for i in sorted(runs["chosen"]):
        by_vendor[_vendor(info[i])].append(i)
    # Parser rules may only be written from development documents, so this bounds what can be built.
    dev_devices: dict[str, set[str]] = collections.defaultdict(set)
    for q in in_split(list(info.values()), "dev"):
        dev_devices[_vendor(q)].add(q.device_id)
        dev_devices["all"].add(q.device_id)
        if _vendor(q) not in ORIGINAL_VENDORS:
            dev_devices[NOT_COVERED].add(q.device_id)
    out = [
        f"| vendor | rules first in | questions | devices | {PRIMARY} chosen [95% CI] | "
        f"{PRIMARY} phase 1 baseline | development devices |",
        "|---|---|---:|---:|---|---:|---:|",
    ]
    rows = sorted(by_vendor.items(), key=lambda kv: -len(kv[1]))
    rows += [
        (
            NOT_COVERED,
            [i for v, ids in by_vendor.items() if v not in ORIGINAL_VENDORS for i in ids],
        ),
        ("all", sorted(runs["chosen"])),
    ]
    for v, ids in rows:
        mean, lo, hi = bootstrap_mean(
            [runs["chosen"][i][PRIMARY] for i in ids], [device_of(i) for i in ids]
        )
        base = float(np.mean([runs["baseline"][i][PRIMARY] for i in ids]))
        rules = (
            "A"
            if v in ORIGINAL_VENDORS
            else "A-vendor"
            if v in VENDOR_RULES
            else "none"
            if v in by_vendor
            else ""
        )
        out.append(
            f"| {v.capitalize() if v in by_vendor else v} | {rules} | {len(ids)} | "
            f"{len({info[i].device_id for i in ids})} | {mean:.3f} [{lo:.3f}, {hi:.3f}] | "
            f"{base:.3f} | {len(dev_devices[v])} |"
        )
    return out


def provenance_table(corpus: str, split: str) -> list[str]:
    """How the dataset says each answerable question's value was added, by parser coverage."""
    methods = boavizta_add_methods()
    counts: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    for q in in_split(load_questions(corpus).questions, split):
        counts[_groups(q)[0]][methods.get(q.device_id, "(not found)")] += 1
    cols = sorted({m for c in counts.values() for m in c})
    out = ["| questions | " + " | ".join(cols) + " | total |", "|---|" + "---:|" * (len(cols) + 1)]
    for name in (COVERED, NOT_COVERED):
        c = counts[name]
        out.append(f"| {name} | " + " | ".join(str(c[m]) for m in cols) + f" | {sum(c.values())} |")
    return out


def check_table(path: Path = CHECK_FILE) -> list[str]:
    """The author's hand check of a fixed sample of the answer key, as far as it has got."""
    if not path.exists():
        return ["Not drawn yet: run `specsearch check-sample`."]
    rows = read_sheet(path)
    names = {"dell": "Dell", "lenovo": "Lenovo", "other": "other vendors"}
    out = [
        f"One test question from each of {PER_GROUP} random devices per group (seed {SEED}), "
        "checked against the document the pipeline read. Verdicts are a first pass made while "
        "building, which is not independent of the grader; the last column counts rows the "
        "author has since confirmed. The interval is a 95% Wilson interval. The groups are not "
        "weighted to the test set, so the last row is not a test-set rate.",
        "",
        "| group | sampled | checked | right | wrong | unclear | wrong or unclear [95% CI] "
        "| confirmed by author |",
        "|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    groups = [(names[g], [r for r in rows if group_of_vendor(r["vendor"]) == g]) for g in GROUPS]
    for name, rs in [*groups, ("all, unweighted", rows)]:
        c = collections.Counter(r["verdict"] for r in rs)
        n = c["right"] + c["wrong"] + c["unclear"]
        bad = c["wrong"] + c["unclear"]
        lo, hi = wilson(bad, n)
        cell = f"{bad / n:.1%} [{lo:.1%}, {hi:.1%}]" if n else "-"
        confirmed = sum(r["reviewed"] == "yes" for r in rs)
        out.append(
            f"| {name} | {len(rs)} | {n} | {c['right']} | {c['wrong']} | {c['unclear']} | {cell} "
            f"| {confirmed} |"
        )
    flagged = [r for r in rows if r["verdict"] in ("wrong", "unclear")]
    if flagged:
        out += ["", "| check | verdict | question | expected | note |", "|---:|---|---|---|---|"]
        for r in flagged:
            cells = [r["check"], r["verdict"], r["question"], r["expected"], r["note"]]
            out.append("| " + " | ".join(x.replace("|", "\\|") for x in cells) + " |")
    return out


def failure_table(corpus: str, split: str, chunker: str, retriever: str) -> list[str]:
    """One cause for each answerable question, for retrieve-then-read (B) at its dev threshold."""
    run = f"answers-{corpus}-{{}}-{chunker}-{retriever}"
    tau = tune_threshold(
        [a for a in load_answers(RESULTS_DIR / run.format("dev")) if a.system == "B"]
    )
    answers = {
        a.question_id: a
        for a in load_answers(RESULTS_DIR / run.format(split))
        if a.system == "B" and a.answerable
    }
    scores = load_scores(run_id_for(corpus, split, chunker, retriever))
    names = {"dell": "Dell", "lenovo": "Lenovo"}
    by_group: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    texts: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    for q in in_split(load_questions(corpus).questions, split):
        a = answers[q.question_id]
        c = cause(q, a, tau, scores[q.question_id][PRIMARY] > 0)
        by_group[names.get(_vendor(q), "other vendors")][c] += 1
        by_group["all"][c] += 1
        texts[c][" ".join(a.text.split())] += 1
    cols = ["Dell", "Lenovo", "other vendors", "all"]
    everything = by_group["all"]
    missed = sum(n for k, n in everything.items() if not k.startswith("correct"))
    reading = sum(n for k, n in everything.items() if k in READING_CAUSES)
    out = [
        "Evidence in the context means the labelled value was inside the 4,000 characters the "
        f"reader was shown (`{PRIMARY}` of the same setup). Share of the group's questions.",
        "",
        f"Of {missed} answerable questions not answered correctly, {reading} "
        f"({reading / missed:.1%}) had the evidence in the context: a reading failure, not a "
        "retrieval one.",
        "",
        "| cause | " + " | ".join(cols) + " |",
        "|---|" + "---:|" * len(cols),
    ]
    for key, label in CAUSES.items():
        cells = []
        for g in cols:
            n, total = by_group[g][key], sum(by_group[g].values())
            cells.append(f"{n} ({n / total:.1%})" if total else "-")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    out += ["", "Most frequent answers among the wrong ones with the evidence in the context:", ""]
    out += ["| cause | answer | times |", "|---|---|---:|"]
    for key in ("wrong_no_value", "wrong_other_value", "wrong_among_others"):
        for text, n in texts[key].most_common(5):
            out.append(f"| {CAUSES[key]} | {text.replace('|', chr(92) + '|')} | {n} |")
    return out


def answer_tables(corpus: str, split: str, chunker: str, retriever: str) -> list[str]:
    qset = load_questions(corpus)
    info = {q.question_id: q for q in qset.questions + qset.out_of_corpus}

    def by_system(sp: str) -> dict[str, list[Answer]]:
        out: dict[str, list[Answer]] = collections.defaultdict(list)
        for a in load_answers(RESULTS_DIR / f"answers-{corpus}-{sp}-{chunker}-{retriever}"):
            out[a.system].append(a)
        return out

    tau = {s: tune_threshold(a) for s, a in by_system("dev").items()}
    systems = by_system(split)
    out = [
        "| system | questions | n | correct [95% CI] | wrong | declined | net score |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for system, answers in sorted(systems.items()):
        groups: dict[str, list[Answer]] = {"all answerable": [a for a in answers if a.answerable]}
        for a in groups["all answerable"]:
            for name in _groups(info[a.question_id]):
                groups.setdefault(name, []).append(a)
        groups["document not in corpus"] = [a for a in answers if not a.answerable]
        for name, items in groups.items():
            if not items:
                continue
            got = [outcome(a, tau[system]) for a in items]
            x = [float(g == "correct") for g in got]
            mean, lo, hi = bootstrap_mean(x, [device_of(a.question_id) for a in items])
            shown = "n/a" if not items[0].answerable else f"{mean:.3f} [{lo:.3f}, {hi:.3f}]"
            out.append(
                f"| {system} | {name} | {len(items)} | {shown} | "
                f"{got.count('wrong') / len(got):.3f} | "
                f"{got.count('abstain') / len(got):.3f} | "
                f"{net_score(items, tau[system]):+.3f} |"
            )
    out += [
        "",
        "| comparison (correct rate) | questions | difference [95% CI] | p |",
        "|---|---|---|---:|",
    ]
    for left, right in (("A", "B"), ("A", "B-oracle"), ("B-oracle", "B")):
        ga = {a.question_id: a for a in systems[left] if a.answerable}
        gb = {a.question_id: a for a in systems[right] if a.answerable}
        names = sorted({g for i in ga for g in _groups(info[i])})
        if left == "A":
            # The parser declines every question it has no rules for, so a difference there
            # is zero minus the other system by construction, not a measured comparison.
            names = [n for n in names if n != NOT_COVERED]
        for name in ["all answerable", *names]:
            ids = [i for i in sorted(ga) if name == "all answerable" or name in _groups(info[i])]
            r = paired_bootstrap(
                [float(outcome(ga[i], tau[left]) == "correct") for i in ids],
                [float(outcome(gb[i], tau[right]) == "correct") for i in ids],
                [device_of(i) for i in ids],
            )
            out.append(
                f"| {left} minus {right} | {name} | {r['diff']:+.3f} "
                f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | {r['p_value']:.4f} |"
            )
    return out


def field_table(corpus: str, split: str, chunker: str, retriever: str) -> list[str]:
    info = {q.question_id: q for q in load_questions(corpus).questions}
    scores = load_scores(run_id_for(corpus, split, chunker, retriever))
    groups: dict[str, list[float]] = collections.defaultdict(list)
    for i, row in scores.items():
        groups[info[i].field].append(row[PRIMARY])
    out = ["| field | n | " + PRIMARY + " |", "|---|---:|---:|"]
    return out + [
        f"| {f} | {len(x)} | {np.mean(x):.3f} |"
        for f, x in sorted(groups.items(), key=lambda kv: float(np.mean(kv[1])))
    ]


def write_report(path: Path, sections: list[tuple[str, list[str]]]) -> None:
    body = ["# Results", "", "Generated by `specsearch report` from `results/`. Do not edit.", ""]
    for title, lines in sections:
        body += [f"## {title}", "", *lines, ""]
    path.write_text("\n".join(body))


PLANNED_PARSER_COMPARISONS: list[tuple[str, str, str, str]] = [
    ("P1 vendor-independent parser vs retrieve-then-read", "A-generic", "B", "all answerable"),
    ("P2 same, vendors without rules in A", "A-generic", "B", NOT_COVERED),
    ("P3 per-vendor rules vs vendor-independent", "A-vendor", "A-generic", "all answerable"),
    ("P4 new per-vendor rules vs retrieve-then-read", "A-vendor", "B", NOT_COVERED),
    ("P5 cost of dropping per-vendor rules", "A", "A-generic", COVERED),
]
"""Fixed in docs/test-plan.md (addendum) before the parsers were scored on test."""


def parser_tables(corpus: str, split: str, chunker: str, retriever: str) -> list[str]:
    """Every parser and retrieve-then-read, per vendor, on the same questions."""
    info = {q.question_id: q for q in load_questions(corpus).questions}
    answer_run = f"answers-{corpus}-{{}}-{chunker}-{retriever}"

    def load(sp: str) -> dict[str, dict[str, Answer]]:
        out: dict[str, dict[str, Answer]] = collections.defaultdict(dict)
        for run in (answer_run.format(sp), f"parsers-{corpus}-{sp}"):
            for a in load_answers(RESULTS_DIR / run):
                if a.system != "B-oracle":
                    out[a.system][a.question_id] = a
        return out

    dev, test = load("dev"), load(split)
    systems = ["A", "A-vendor", "A-generic", "B"]
    tau = {s: tune_threshold(list(dev[s].values())) for s in systems}
    ids = sorted(i for i, a in test["B"].items() if a.answerable)

    def members(name: str) -> list[str]:
        if name == "all answerable":
            return ids
        if name in (COVERED, NOT_COVERED):
            return [i for i in ids if name in _groups(info[i])]
        return [i for i in ids if _vendor(info[i]).capitalize() == name]

    vendors = sorted({_vendor(info[i]).capitalize() for i in ids}, key=lambda v: -len(members(v)))
    out = [
        "Each cell: correct / wrong; the rest declined. Every parser is given the correct "
        "document; B is not.",
        "",
        "| questions | n | " + " | ".join(systems) + " |",
        "|---|---:|" + "---:|" * len(systems),
    ]
    for name in ["all answerable", COVERED, NOT_COVERED, *vendors]:
        sel = members(name)
        cells = []
        for s in systems:
            got = [outcome(test[s][i], tau[s]) for i in sel]
            cells.append(
                f"{got.count('correct') / len(sel):.3f} / {got.count('wrong') / len(sel):.3f}"
            )
        out.append(f"| {name} | {len(sel)} | " + " | ".join(cells) + " |")

    out += ["", "| system | net score, all answerable | net score, " + NOT_COVERED + " |",
            "|---|---:|---:|"]  # fmt: skip
    for s in systems:
        nets = [
            net_score([test[s][i] for i in members(g)], tau[s])
            for g in ("all answerable", NOT_COVERED)
        ]
        out.append(f"| {s} | {nets[0]:+.3f} | {nets[1]:+.3f} |")

    res = []
    for _, left, right, name in PLANNED_PARSER_COMPARISONS:
        sel = members(name)
        res.append(
            paired_bootstrap(
                [float(outcome(test[left][i], tau[left]) == "correct") for i in sel],
                [float(outcome(test[right][i], tau[right]) == "correct") for i in sel],
                [device_of(i) for i in sel],
            )
        )
    adj = holm([r["p_value"] for r in res])
    out += [
        "",
        "Planned comparisons (correct rate), Holm-adjusted across these five:",
        "",
        "| comparison | A | B | questions | n | difference [95% CI] | p (Holm) |",
        "|---|---|---|---|---:|---|---:|",
    ]
    for (label, left, right, name), r, p in zip(PLANNED_PARSER_COMPARISONS, res, adj, strict=True):
        out.append(
            f"| {label} | {left} | {right} | {name} | {len(members(name))} | "
            f"{r['diff']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | {p:.4f} |"
        )

    cfg = json.loads((RESULTS_DIR / f"parsers-{corpus}-{split}" / "config.json").read_text())
    out += ["", "| parser | patterns written |", "|---|---:|"]
    out += [f"| {k} | {v} |" for k, v in cfg["patterns"].items()]

    misses: collections.Counter[tuple[str, str, str, str]] = collections.Counter()
    for s in ("A-vendor", "A-generic"):
        for i in ids:
            result = outcome(test[s][i], tau[s])
            if result != "correct":
                misses[(s, _vendor(info[i]).capitalize(), info[i].field, result)] += 1
    out += [
        "",
        "Parser misses by vendor and field:",
        "",
        "| system | vendor | field | wrong | declined |",
        "|---|---|---|---:|---:|",
    ]
    for s, v, f in sorted({k[:3] for k in misses}):
        out.append(
            f"| {s} | {v} | {f} | {misses[(s, v, f, 'wrong')]} | {misses[(s, v, f, 'abstain')]} |"
        )
    return out


PLANNED_LLM_COMPARISONS: list[tuple[str, str, str, str]] = [
    ("L1 LLM reader vs extractive reader", "C", "B", "all answerable"),
    ("L2 same, Dell", "C", "B", "Dell"),
    ("L3 same, Lenovo", "C", "B", "Lenovo"),
    ("L4 same, other vendors", "C", "B", NOT_COVERED),
    ("L5 cost of retrieval for the LLM reader", "C-oracle", "C", "all answerable"),
    ("L6 vendor-independent parser vs LLM reader", "A-generic", "C", "all answerable"),
]
"""Fixed in docs/test-plan.md (addendum of 30 November 2026) before the LLM reader answered."""
LLM_SYSTEMS = ["B", "C", "C-oracle", "A-generic"]


def _cell(text: str) -> str:
    """Answer text safe inside a Markdown table row."""
    return " ".join(text.split()).replace("|", "\\|")


def _wrong_by_field(
    title: str,
    systems: tuple[str, str],
    ids: list[str],
    info: dict[str, Question],
    runs: dict[str, dict[str, Answer]],
    results: Callable[[str, list[str]], list[str]],
) -> list[str]:
    """Wrong answers of two systems, counted by vendor and field (every device has its own
    value, so counting answer texts says little), with the first wrong answer as an example."""
    first, second = systems
    wrong: dict[tuple[str, str], dict[str, list[str]]] = collections.defaultdict(
        lambda: {first: [], second: []}
    )
    for s in systems:
        for i in ids:
            if results(s, [i]) == ["wrong"]:
                wrong[(_vendor(info[i]).capitalize(), info[i].field)][s].append(i)
    out = [
        title,
        "",
        f"| vendor | field | {first} | {second} | example answer | answer key |",
        "|---|---|---:|---:|---|---|",
    ]
    for (v, f), ws in sorted(
        wrong.items(), key=lambda kv: (-len(kv[1][first]), -len(kv[1][second]), kv[0])
    ):
        s = first if ws[first] else second
        q = info[ws[s][0]]
        key = f"{q.gold_value:g}" if isinstance(q.gold_value, float) else q.gold_value
        said = _cell(runs[s][q.question_id].text)
        said = said if len(said) <= 80 else said[:79] + "…"
        out.append(
            f"| {v} | {f} | {len(ws[first])} | {len(ws[second])} | "
            f"{said} ({s}) | {_cell(f'{key} {q.gold_unit}')} |"
        )
    return out


def _planned(
    plan: list[tuple[str, str, str, str]],
    how_many: str,
    members: Callable[[str], list[str]],
    results: Callable[[str, list[str]], list[str]],
) -> list[str]:
    """Planned comparisons of correct rates: paired bootstrap by device, Holm across the plan."""
    res = [
        paired_bootstrap(
            [float(o == "correct") for o in results(left, members(name))],
            [float(o == "correct") for o in results(right, members(name))],
            [device_of(i) for i in members(name)],
        )
        for _, left, right, name in plan
    ]
    adj = holm([r["p_value"] for r in res])
    out = [
        f"Planned comparisons (correct rate), Holm-adjusted across these {how_many}:",
        "",
        "| comparison | A | B | questions | n | difference [95% CI] | p (Holm) |",
        "|---|---|---|---|---:|---|---:|",
    ]
    for (label, left, right, name), r, p in zip(plan, res, adj, strict=True):
        out.append(
            f"| {label} | {left} | {right} | {name} | {len(members(name))} | "
            f"{r['diff']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | {p:.4f} |"
        )
    return out


def llm_tables(
    corpus: str, split: str, chunker: str, retriever: str, model: str, tests: bool = True
) -> list[str]:
    """The LLM reader (C) beside the extractive reader (B) and a parser, on the same questions."""
    if not (llm_run_dir(corpus, split, chunker, retriever, model) / "answers.jsonl").exists():
        return [f"Not run on {split} questions yet (`specsearch llm-answers --split {split}`)."]
    qset = load_questions(corpus)
    info = {q.question_id: q for q in qset.questions + qset.out_of_corpus}

    def load(sp: str) -> dict[str, dict[str, Answer]]:
        out: dict[str, dict[str, Answer]] = collections.defaultdict(dict)
        for d in (
            RESULTS_DIR / f"answers-{corpus}-{sp}-{chunker}-{retriever}",
            RESULTS_DIR / f"parsers-{corpus}-{sp}",
            llm_run_dir(corpus, sp, chunker, retriever, model),
        ):
            if (d / "answers.jsonl").exists():
                for a in load_answers(d):
                    out[a.system][a.question_id] = a
        return out

    runs = load(split)
    # B keeps the threshold tuned on development; the LLM reader and the parser have none
    tau = {s: float("-inf") for s in LLM_SYSTEMS} | {
        "B": tune_threshold(list(load("dev")["B"].values()))
    }
    ids = sorted(i for i, a in runs["C"].items() if a.answerable)
    ooc = sorted(i for i, a in runs["C"].items() if not a.answerable)

    def members(name: str) -> list[str]:
        return [i for i in ids if name == "all answerable" or name in _groups(info[i])]

    def results(s: str, sel: list[str]) -> list[str]:
        return [outcome(runs[s][i], tau[s]) for i in sel]

    cfg = json.loads(
        (llm_run_dir(corpus, split, chunker, retriever, model) / "config.json").read_text()
    )
    out = [
        f"C: `{cfg['model']}`, effort `{cfg['effort']}`, prompt sha256 "
        f"`{cfg['prompt_sha256'][:12]}`; these answers cost ${cfg['usd_for_these_answers']:.2f} "
        f"(all runs ${cfg['usd_all_runs']:.2f} of a ${cfg['cap_usd']:.0f} cap). Each cell: "
        "correct / wrong; the rest declined. C-oracle and the parser are given the correct "
        "document; B and C are not.",
        "",
        "| questions | n | " + " | ".join(LLM_SYSTEMS) + " |",
        "|---|---:|" + "---:|" * len(LLM_SYSTEMS),
    ]
    for name in ["all answerable", COVERED, "Dell", "Lenovo", NOT_COVERED]:
        sel = members(name)
        if not sel:
            continue
        cells = []
        for s in LLM_SYSTEMS:
            got = results(s, sel)
            cells.append(
                f"{got.count('correct') / len(sel):.3f} / {got.count('wrong') / len(sel):.3f}"
            )
        out.append(f"| {name} | {len(sel)} | " + " | ".join(cells) + " |")
    out += ["", "| system | net score, all answerable |", "|---|---:|"]
    out += [f"| {s} | {net_score([runs[s][i] for i in ids], tau[s]):+.3f} |" for s in LLM_SYSTEMS]
    if ooc:
        answered = {s: results(s, ooc).count("wrong") / len(ooc) for s in ("B", "C")}
        out += [
            "",
            f"Questions about devices not in the corpus ({len(ooc)}): any answer is wrong. "
            f"B answers {answered['B']:.3f} of them, C {answered['C']:.3f}.",
        ]

    out += [""] + _wrong_by_field(
        "Wrong answers of the LLM reader, by vendor and field, with the first as an example:",
        ("C", "C-oracle"),
        ids,
        info,
        runs,
        results,
    )

    if not tests:
        return out
    return out + [""] + _planned(PLANNED_LLM_COMPARISONS, "six", members, results)


PLANNED_AGENT_COMPARISONS: list[tuple[str, str, str, str]] = [
    ("D1 agentic reader vs LLM reader", "D", "C", "all answerable"),
    ("D2 same, Lenovo", "D", "C", "Lenovo"),
    ("D3 same, other vendors", "D", "C", NOT_COVERED),
    ("D4 cost of retrieval for the agentic reader", "C-oracle", "D", "all answerable"),
    ("D5 vendor-independent parser vs agentic reader", "A-generic", "D", "all answerable"),
]
"""Fixed in docs/test-plan.md (addendum on an agentic reader) before D answered any question."""
AGENT_SYSTEMS = ["C", "D", "C-oracle", "A-generic"]


def agent_tables(
    corpus: str, split: str, chunker: str, retriever: str, model: str, tests: bool = True
) -> list[str]:
    """The agentic reader (D) beside the LLM reader it starts from (C), C-oracle and a parser."""
    run_dir = agent_run_dir(corpus, split, chunker, retriever, model)
    if not (run_dir / "answers.jsonl").exists():
        return [f"Not run on {split} questions yet (`specsearch agent-answers --split {split}`)."]
    qset = load_questions(corpus)
    info = {q.question_id: q for q in qset.questions + qset.out_of_corpus}
    runs: dict[str, dict[str, Answer]] = collections.defaultdict(dict)
    for d in (
        RESULTS_DIR / f"parsers-{corpus}-{split}",
        llm_run_dir(corpus, split, chunker, retriever, model),
        run_dir,
    ):
        if (d / "answers.jsonl").exists():
            for a in load_answers(d):
                runs[a.system][a.question_id] = a
    missing = [s for s in AGENT_SYSTEMS if not runs[s]]
    if missing:
        return [f"D needs the saved runs of {', '.join(missing)} on {split} questions first."]
    ids = sorted(i for i, a in runs["D"].items() if a.answerable)
    ooc = sorted(i for i, a in runs["D"].items() if not a.answerable)

    def members(name: str) -> list[str]:
        return [i for i in ids if name == "all answerable" or name in _groups(info[i])]

    def results(s: str, sel: list[str]) -> list[str]:
        return [outcome(runs[s][i], float("-inf")) for i in sel]

    cfg = json.loads((run_dir / "config.json").read_text())
    steps = [json.loads(line) for line in (run_dir / "steps.jsonl").read_text().splitlines()]
    out = [
        f"D: `{cfg['model']}`, effort `{cfg['effort']}`, prompt sha256 "
        f"`{cfg['prompt_sha256'][:12]}`, tools sha256 `{cfg['tools_sha256'][:12]}`, at most "
        f"{cfg['max_calls']} calls a question; these answers cost "
        f"${cfg['usd_for_these_answers']:.2f} (all LLM runs ${cfg['usd_all_runs']:.2f} of a "
        f"${cfg['cap_usd']:.0f} cap). Each cell: correct / wrong; the rest declined. D is C's "
        "answer, or, where C declines, an agent that may search and read pages; C-oracle and "
        "the parser are given the correct document.",
        "",
        "| questions | n | " + " | ".join(AGENT_SYSTEMS) + " |",
        "|---|---:|" + "---:|" * len(AGENT_SYSTEMS),
    ]
    for name in ["all answerable", COVERED, "Dell", "Lenovo", NOT_COVERED]:
        sel = members(name)
        if not sel:
            continue
        cells = []
        for s in AGENT_SYSTEMS:
            got = results(s, sel)
            cells.append(
                f"{got.count('correct') / len(sel):.3f} / {got.count('wrong') / len(sel):.3f}"
            )
        out.append(f"| {name} | {len(sel)} | " + " | ".join(cells) + " |")
    out += ["", "| system | net score, all answerable |", "|---|---:|"]
    out += [
        f"| {s} | {net_score([runs[s][i] for i in ids], float('-inf')):+.3f} |"
        for s in AGENT_SYSTEMS
    ]
    if ooc:
        answered = {s: results(s, ooc).count("wrong") / len(ooc) for s in ("C", "D")}
        out += [
            "",
            f"Questions about devices not in the corpus ({len(ooc)}): any answer is wrong. "
            f"C answers {answered['C']:.3f} of them, D {answered['D']:.3f}.",
        ]

    calls = collections.Counter(row["calls"] for row in steps)
    tools = collections.Counter(t.split(":")[0] for row in steps for t in row["tools"])
    searched = sum(1 for row in steps if row["tools"])
    up = sum(1 for row in steps if row.get("escalated"))
    limit = sum(1 for row in steps if row["stop"] == "max_calls")
    out += [
        "",
        f"How D worked, over all {len(steps)} questions: C declined {up} "
        f"({up / len(steps):.1%}), which went to the agent. It used a tool on {searched}, with "
        f"{tools['search']} searches and {tools['read_page']} page reads, and {limit} reached "
        f"the limit of {cfg['max_calls']} calls. Mean API calls a question, C's included: "
        f"{sum(r['calls'] for r in steps) / len(steps):.2f}.",
        "",
        "| API calls | " + " | ".join(str(n) for n in sorted(calls)) + " |",
        "|---|" + "---:|" * len(calls),
        "| questions | " + " | ".join(str(calls[n]) for n in sorted(calls)) + " |",
    ]

    names = {"correct": "correct", "wrong": "wrong", "abstain": "declined"}
    moved = collections.Counter((results("C", [i])[0], results("D", [i])[0]) for i in ids)
    out += [
        "",
        "Answerable questions by what C did (rows) and what D did (columns):",
        "",
        "| C \\ D | " + " | ".join(names.values()) + " |",
        "|---|---:|---:|---:|",
    ]
    for c_out, c_name in names.items():
        out.append(
            f"| {c_name} | " + " | ".join(str(moved[(c_out, d_out)]) for d_out in names) + " |"
        )

    out += [""] + _wrong_by_field(
        "Wrong answers of the agentic reader, by vendor and field, beside the LLM reader's:",
        ("D", "C"),
        ids,
        info,
        runs,
        results,
    )
    if not tests:
        return out
    return out + [""] + _planned(PLANNED_AGENT_COMPARISONS, "five", members, results)


VECTOR_DB_RUNS = [
    "bge",
    "pg-exact-bge",
    "pg-bge",
    "pg-ef1000-bge",
    "rrf-bge+rerank",
    "rrf-pg-bge+rerank",
]
PLANNED_VECTOR_DB_COMPARISONS: list[tuple[str, str, str]] = [
    ("V1 pgvector with HNSW vs exact search in memory, BGE alone", "pg-bge", "bge"),
    ("V2 same, inside the chosen setup", "rrf-pg-bge+rerank", "rrf-bge+rerank"),
    ("V3 pgvector with HNSW searching wider (ef_search 1000) vs in memory", "pg-ef1000-bge", "bge"),
]
"""Fixed in docs/test-plan.md (addendum of 1 December 2026); V3 was added after the development
runs, before test."""


def vector_db_tables(corpus: str, split: str, chunker: str) -> list[str]:
    """The dense search in pgvector (approximate with HNSW, and exact) beside the in-memory one."""
    missing = [
        r
        for r in VECTOR_DB_RUNS
        if not (RESULTS_DIR / run_id_for(corpus, split, chunker, r) / "metrics.json").exists()
    ]
    if missing:
        return [
            f"Not run on {split} questions yet: {', '.join(missing)} (`specsearch run "
            f"--split {split} --chunkers {chunker} --retrievers {','.join(missing)}`)."
        ]
    out = [
        "BGE embeddings searched in memory (exact) or in Postgres with pgvector: `pg-exact-bge` "
        "scans every row, `pg-bge` uses an HNSW index (m 16, ef_construction 64, ef_search 200, "
        "fixed before any run), and `pg-ef1000-bge` searches the same index with ef_search 1000, "
        "chosen on development questions. Index time includes loading the cached embeddings; "
        "for pgvector it also includes loading the table and building the index.",
        "",
        *detail_table(corpus, split, [(chunker, r) for r in VECTOR_DB_RUNS]),
        "",
        "| retriever | index built in (s) |",
        "|---|---:|",
    ]
    for r in VECTOR_DB_RUNS:
        m = _metrics(run_id_for(corpus, split, chunker, r))
        out.append(f"| {r} | {m['index_seconds']:.1f} |")
    plan: list[Comparison] = [
        (label, (chunker, a), (chunker, b)) for label, a, b in PLANNED_VECTOR_DB_COMPARISONS
    ]
    return out + [
        "",
        f"Planned comparisons ({PRIMARY}), Holm-adjusted across these three:",
        "",
        *comparison_table(corpus, split, plan),
    ]
