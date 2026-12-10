"""System measurements for the paper: readable tables, table notes and result macros.

Everything is read from `results/system/*.csv`; no number is typed into the text by hand.
"""

import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from eval.benchmarks import BENCHMARKS
from scripts.report import tex
from scripts.tables import read_csv

Format = Callable[[str], str]
Column = tuple[str, str, Format]


def text(value: str) -> str:
    return tex.escape(value)


def integer(value: str) -> str:
    return f"{int(float(value)):,}"


def fixed(digits: int) -> Format:
    return lambda value: f"{float(value):,.{digits}f}"


def percent(value: str) -> str:
    return f"{100 * float(value):.1f}"


def yes_no(value: str) -> str:
    return "yes" if value == "True" else "no"


def milliseconds(value: str) -> str:
    return f"{1000 * float(value):.1f}"


# Columns shown in the table, then columns that hold one value for the whole table and go
# into the note below it.
SPECS: dict[str, tuple[list[Column], list[Column]]] = {
    "throughput": (
        [
            ("model", "Model", text),
            ("method", "Method", text),
            ("packing", "Packing", yes_no),
            ("micro_batch_tokens", "Micro-batch (tokens)", integer),
            ("seconds", "Time (s)", fixed(1)),
            ("tokens_per_second", "Throughput (tokens/s)", integer),
            ("peak_memory_gib", "Peak memory (GiB)", fixed(1)),
        ],
        [("steps", "steps", integer), ("tokens", "tokens per row", integer)],
    ),
    "attention": (
        [
            ("attention", "Attention", text),
            ("length", "Length (tokens)", integer),
            ("status", "Status", text),
            ("median_seconds", "Median step (s)", fixed(3)),
            ("tokens_per_second", "Throughput (tokens/s)", integer),
            ("peak_memory_gib", "Peak memory (GiB)", fixed(1)),
        ],
        [("repeats", "timed repeats", integer)],
    ),
    "compile": (
        [
            ("compile", "Mode", text),
            ("bucket", "Bucket (tokens)", integer),
            ("status", "Status", text),
            ("first_step_seconds", "First\nstep (s)", fixed(1)),
            ("seconds", "Total\ntime (s)", fixed(1)),
            ("tokens_per_second", "Throughput (tokens/s)", integer),
            ("peak_memory_gib", "Peak memory (GiB)", fixed(1)),
            ("graphs_first_step", "Graphs,\nfirst step", integer),
            ("graphs_later_steps", "Graphs,\nlater steps", integer),
        ],
        [("steps", "steps", integer)],
    ),
    "kernel": (
        [
            ("method", "Method", text),
            ("length", "Length\n(tokens)", integer),
            ("status", "Status", text),
            ("median_seconds", "Median\ntime (ms)", milliseconds),
            ("extra_memory_gib", "Extra memory\n(GiB)", fixed(2)),
            ("loss", "Loss", fixed(4)),
        ],
        [("head_gradient", "trainable head", yes_no), ("repeats", "timed repeats", integer)],
    ),
    "inference": (
        [
            ("backend", "Backend", text),
            ("concurrency", "Concurrency", integer),
            ("requests", "Requests", integer),
            ("prompt_tokens", "Prompt tokens", integer),
            ("output_tokens", "Output tokens", integer),
            ("seconds", "Time (s)", fixed(1)),
            ("output_tokens_per_second", "Output (tokens/s)", integer),
        ],
        [],
    ),
    "kv_cache": (
        [
            ("model", "Model", text),
            ("kv_dtype", "KV dtype", text),
            ("computed_bytes_per_token", "Computed\nbytes/token", integer),
            ("measured_bytes_per_token", "Measured\nbytes/token", fixed(1)),
            ("pool_gib", "Pool (GiB)", fixed(2)),
            ("pool_tokens", "Pool (tokens)", integer),
            ("sequences_of_16384_tokens", "Sequences\nof 16,384", integer),
        ],
        [],
    ),
    "quantization": (
        [
            ("model_id", "Model", text),
            ("scheme", "Scheme", text),
            ("accuracy", "Accuracy\n(\\%)", percent),
            ("output_tokens_per_second", "Output\ntokens/s", integer),
            ("usd_per_1000_correct", "Cost per 1,000\ncorrect (USD)", fixed(2)),
        ],
        [],
    ),
    "quantization_serving": (
        [
            ("model_id", "Model", text),
            ("scheme", "Scheme", text),
            ("samples_per_question", "Samples per\nquestion", integer),
            ("weight_gib", "Weights\n(GiB)", fixed(2)),
            ("kv_pool_tokens", "KV pool\n(tokens)", integer),
            ("sequences_of_16384_tokens", "Sequences of\n16,384 tokens", integer),
        ],
        [],
    ),
    "profile_ops": (
        [
            ("operator", "Operator", text),
            ("calls", "Calls", integer),
            ("self_ms", "Self time (ms)", fixed(1)),
            ("share", "Share of all operators (\\%)", percent),
        ],
        [],
    ),
}
DISTRIBUTED: tuple[list[Column], list[Column]] = (
    [
        ("method", "Method", text),
        ("gradient_sync", "Gradient sync", lambda v: text(v.replace("_", " "))),
        ("world_size", "GPUs", integer),
        ("seconds", "Time (s)", fixed(1)),
        ("tokens_per_second", "Throughput (tokens/s)", integer),
        ("peak_memory_gib", "Peak memory (GiB)", fixed(1)),
        ("nccl_share", "NCCL share (\\%)", percent),
        ("efficiency", "Efficiency (\\%)", percent),
    ],
    [("steps", "steps", integer), ("micro_batches_per_step", "micro-batches per step", integer)],
)
SPECS["distributed"] = SPECS["distributed_p2p"] = DISTRIBUTED


def gpu_note(rows: Sequence[Mapping[str, str]]) -> str:
    """'4 x NVIDIA A40' from a column that lists every GPU of the pod."""
    labels = []
    for value in dict.fromkeys(r["gpu"] for r in rows):
        counts = Counter(value.split(";"))
        labels.append(", ".join(f"{n} $\\times$ {tex.escape(name)}" for name, n in counts.items()))
    return "GPU: " + "; ".join(labels)


def pod_note(rows: Sequence[Mapping[str, str]]) -> str:
    """Each pod once; with several pods, the models that ran on each."""
    pods: dict[str, list[str]] = {}
    for row in (tex.marked(dict(r)) for r in rows):
        names = pods.setdefault(row["pod_id"], [])
        label = row.get("model_id")
        if label and label not in names:
            names.append(label)
    if len(pods) == 1:
        return f"Pod: {next(iter(pods))}"
    return "Pods: " + "; ".join(
        f"{pod} ({', '.join(tex.escape(n) for n in names)})" if names else pod
        for pod, names in pods.items()
    )


def price_note(results: Path, rows: Sequence[Mapping[str, str]]) -> str:
    """The price per hour behind a cost column, as recorded in the cost ledger."""
    ledger = {r["pod_id"]: r["price_per_hour"] for r in read_csv(results / "cost_ledger.csv")}
    prices = sorted({ledger[r["pod_id"]] for r in rows if r["pod_id"] in ledger}, key=float)
    if not prices:
        return ""
    shown = [f"\\${float(p):.2f}" for p in prices]
    price = shown[0] if len(shown) == 1 else f"{shown[0]} to {shown[-1]}"
    return (
        "Cost: price per hour of the pod times generation time, divided by the number of "
        "correct answers, per 1,000; loading the model and idle time are not counted. Price "
        f"assumed: {price} per hour, as recorded for these pods in the cost ledger "
        "(\\texttt{results/cost\\_ledger.csv})"
    )


def column_head(title: str, align: str) -> str:
    """A title on two lines: where it says so, else before its unit in parentheses."""
    if "\n" in title:
        return tex.head(*title.split("\n"), align=align)
    if " (" in title and len(title) > 12:
        top, unit = title.split(" (", 1)
        return tex.head(top, f"({unit}", align=align)
    return title


# CSV stem -> tables made from it: (file suffix, spec, column and value that select rows).
SPLITS: dict[str, list[tuple[str, str, tuple[str, str] | None]]] = {
    "quantization": [("", "quantization", None), ("_serving", "quantization_serving", None)],
    "kernel": [
        ("_head", "kernel", ("head_gradient", "True")),
        ("_nohead", "kernel", ("head_gradient", "False")),
    ],
}


def system_tables(path: Path) -> list[tuple[str, str, str]]:
    """(file suffix, table, note) for every table made from one system CSV."""
    plan = SPLITS.get(path.stem, [("", path.stem, None)])
    return [(suffix, *system_table(path, spec, only)) for suffix, spec, only in plan]


def system_table(
    path: Path, spec: str | None = None, only: tuple[str, str] | None = None
) -> tuple[str, str]:
    """A system CSV as a table with readable headers, and the note that goes below it."""
    rows = read_csv(path)
    if only:
        rows = [r for r in rows if r[only[0]] == only[1]]
    columns, constants = SPECS.get(spec or path.stem) or (
        [
            (name, name.replace("_", " ").capitalize(), text)
            for name in rows[0]
            if name not in ("gpu", "pod_id")
        ],
        [],
    )
    shown = [tex.marked(dict(r)) for r in rows]

    def cell(row: Mapping[str, str], name: str, form: Format) -> str:
        return form(row[name]) if row[name] != "" else "--"

    body = [[cell(r, name, form) for name, _, form in columns] for r in shown]
    numeric = [
        all(re.fullmatch(r"[-+\d,.]+|--", row[i]) for row in body) for i in range(len(columns))
    ]
    header = [
        column_head(title, "r" if right else "l")
        for (_, title, _), right in zip(columns, numeric, strict=True)
    ]
    notes = []
    for name, label, form in constants:
        values = {r[name] for r in rows}
        notes.append(f"{label}: {form(values.pop())}" if len(values) == 1 else "")
    notes = [n for n in notes if n]
    if "gpu" in rows[0]:
        notes.append(gpu_note(rows))
    if spec == "quantization" and "pod_id" in rows[0]:
        # The pods behind each row are listed with the serving table of the appendix.
        if note := price_note(path.parent.parent, rows):
            notes.append(note)
        notes.append("Pods: see the note of Table~\\ref{tab:system_quantization_serving}")
    elif "pod_id" in rows[0]:
        notes.append(pod_note(rows))
    note = "; ".join(notes) + "."
    if spec == "quantization":
        # These runs are not at the k of the main results.
        counts = sorted({int(r["samples_per_question"]) for r in rows})
        shown = " or ".join(str(n) for n in counts)
        note += (
            f" The quantization measurements use {shown} samples per question, while the main "
            f"results are avg@{BENCHMARKS['math500'].samples}."
        )
    return tex.table(header, body, "".join("r" if n else "l" for n in numeric)), note


GPU_PREFIX = "NVIDIA "


def short_gpu(rows: Sequence[Mapping[str, str]]) -> str:
    name = rows[0]["gpu"].split(";")[0]
    return name.removeprefix(GPU_PREFIX)


def distributed_summary(results: Path) -> str:
    """Scaling efficiency of both multi-GPU measurements side by side."""
    runs = [
        (read_csv(results / "system" / f"{stem}.csv"))
        for stem in ("distributed", "distributed_p2p")
    ]
    header = ["Method", "Gradient sync"]
    for rows in runs:
        header += [tex.head(text(short_gpu(rows)), f"{n} GPUs (\\%)") for n in (2, 4)]
    body = []
    for row in runs[0]:
        if row["world_size"] == "1":
            continue
        cells = []
        for rows in runs:
            for size in ("2", "4"):
                match = [
                    r
                    for r in rows
                    if (r["method"], r["gradient_sync"], r["world_size"])
                    == (row["method"], row["gradient_sync"], size)
                ]
                cells.append(percent(match[0]["efficiency"]) if match else "--")
        if row["world_size"] == "2":
            body.append([text(row["method"]), text(row["gradient_sync"].replace("_", " ")), *cells])
    return tex.table(header, body, "ll" + "r" * (len(header) - 2))


def _rows(results: Path, stem: str) -> list[dict[str, str]]:
    return read_csv(results / "system" / f"{stem}.csv")


def _one(rows: Sequence[Mapping[str, str]], **match: str) -> Mapping[str, str]:
    return next(r for r in rows if all(r[k] == v for k, v in match.items()))


def _attention(rows: list[dict[str, str]]) -> dict[str, str]:
    lengths = sorted({int(r["length"]) for r in rows})
    mid, long = str(lengths[-2]), str(lengths[-1])
    eager, sdpa, flash = (
        _one(rows, attention="eager", length=mid),
        _one(rows, attention="sdpa", length=mid),
        _one(rows, attention="flash_attention_2", length=mid),
    )
    eager_long = _one(rows, attention="eager", length=long)
    sdpa_long = _one(rows, attention="sdpa", length=long)
    flash_long = _one(rows, attention="flash_attention_2", length=long)
    outcome = (
        f"reached {integer(eager_long['tokens_per_second'])} tokens/s"
        if eager_long["status"] == "ok"
        else "ran out of memory"
    )
    return {
        "AttnMidLen": f"{int(mid):,}",
        "AttnLongLen": f"{int(long):,}",
        "AttnEagerTps": integer(eager["tokens_per_second"]),
        "AttnSdpaTps": integer(sdpa["tokens_per_second"]),
        "AttnFlashTps": integer(flash["tokens_per_second"]),
        "AttnEagerMem": fixed(1)(eager["peak_memory_gib"]),
        "AttnSdpaMem": fixed(1)(sdpa["peak_memory_gib"]),
        "AttnSpeedup": fixed(1)(
            str(float(sdpa["tokens_per_second"]) / float(eager["tokens_per_second"]))
        ),
        "AttnEagerLong": outcome,
        "AttnSdpaTpsLong": integer(sdpa_long["tokens_per_second"]),
        "AttnFlashTpsLong": integer(flash_long["tokens_per_second"]),
        "AttnSdpaMemLong": fixed(1)(sdpa_long["peak_memory_gib"]),
    }


def _compile(rows: list[dict[str, str]]) -> dict[str, str]:
    off, on, bucketed = (_one(rows, compile=m) for m in ("off", "on", "on_bucketed"))
    change = 100 * (float(on["tokens_per_second"]) / float(off["tokens_per_second"]) - 1)
    return {
        "CompileOffTps": integer(off["tokens_per_second"]),
        "CompileOnTps": integer(on["tokens_per_second"]),
        "CompileBucketTps": integer(bucketed["tokens_per_second"]),
        "CompileBucket": integer(bucketed["bucket"]),
        "CompileChange": f"{change:+.1f}",
        "CompileFirstOff": fixed(1)(off["first_step_seconds"]),
        "CompileFirstOn": fixed(1)(on["first_step_seconds"]),
        "CompileGraphs": integer(on["graphs_first_step"]),
        "CompileGraphsLater": integer(on["graphs_later_steps"]),
    }


def liger_chunks(tokens: int, vocab: int, hidden: int) -> tuple[int, int]:
    """Chunk size and number of chunks of Liger's fused loss (liger-kernel 0.6.2).

    Its rule: the chunk grows with the ratio of vocabulary to hidden size, so that the
    logits of a chunk are as large as its input. Reproduced from the library source.
    """

    def cdiv(a: int, b: int) -> int:
        return -(-a // b)

    chunk = 1 << (cdiv(tokens, cdiv(vocab, hidden)) - 1).bit_length()
    return chunk, cdiv(tokens, chunk)


def liger_versus_naive(rows: Sequence[Mapping[str, str]]) -> str:
    """Where the Liger loss is faster than the naive one, and where it uses less memory."""
    lengths = sorted({int(r["length"]) for r in rows})
    parts = []
    for head, label in (("True", "a trainable head"), ("False", "a frozen head")):

        def row(method: str, length: int, head: str = head) -> Mapping[str, str]:
            return _one(rows, method=method, length=str(length), head_gradient=head)

        faster = [
            n
            for n in lengths
            if float(row("liger", n)["median_seconds"]) < float(row("naive", n)["median_seconds"])
        ]
        lighter = [
            n
            for n in lengths
            if float(row("liger", n)["extra_memory_gib"])
            < float(row("naive", n)["extra_memory_gib"])
        ]
        speed = (
            "never faster than the naive loss"
            if not faster
            else "faster than the naive loss only at "
            + ", ".join(f"{n:,}" for n in faster)
            + " tokens"
            if len(faster) < len(lengths)
            else "faster than the naive loss at every length"
        )
        memory = (
            "less extra memory at every length"
            if len(lighter) == len(lengths)
            else f"less extra memory at {len(lighter)} of {len(lengths)} lengths"
        )
        parts.append(f"with {label}, is {speed} and uses {memory}")
    return "In our measurement the Liger loss, " + "; ".join(parts) + "."


def _kernel(rows: list[dict[str, str]]) -> dict[str, str]:
    from bench.kernel import HIDDEN, VOCAB

    lengths = [int(r["length"]) for r in rows]
    long, short = str(max(lengths)), str(min(lengths))
    result = {"KernelLen": f"{int(long):,}", "KernelShortLen": f"{int(short):,}"}
    for method, title in (("naive", "Naive"), ("liger", "Liger")):
        row = _one(rows, method=method, length=short, head_gradient="True")
        result[f"Kernel{title}ShortMs"] = milliseconds(row["median_seconds"])
    chunk, chunks = liger_chunks(int(short), VOCAB, HIDDEN)
    result["LigerChunkShort"], result["LigerChunksShort"] = str(chunk), str(chunks)
    result["LigerChunksLong"] = str(liger_chunks(int(long), VOCAB, HIDDEN)[1])
    result["LigerVersusNaive"] = liger_versus_naive(rows)
    for method, title in (
        ("naive", "Naive"),
        ("chunked_pytorch", "Chunked"),
        ("triton", "Triton"),
        ("liger", "Liger"),
    ):
        row = _one(rows, method=method, length=long, head_gradient="True")
        result[f"Kernel{title}Ms"] = milliseconds(row["median_seconds"])
        result[f"Kernel{title}Mem"] = fixed(1)(row["extra_memory_gib"])
    return result


def _distributed(rows: list[dict[str, str]], prefix: str) -> dict[str, str]:
    def efficiency(method: str, sync: str, size: str) -> Mapping[str, str]:
        return _one(rows, method=method, gradient_sync=sync, world_size=size)

    return {
        f"{prefix}Gpu": text(short_gpu(rows)),
        f"{prefix}DdpTwo": percent(efficiency("ddp", "once", "2")["efficiency"]),
        f"{prefix}DdpFour": percent(efficiency("ddp", "once", "4")["efficiency"]),
        f"{prefix}DdpEveryFour": percent(efficiency("ddp", "every_micro_batch", "4")["efficiency"]),
        f"{prefix}FsdpFour": percent(efficiency("fsdp", "once", "4")["efficiency"]),
        f"{prefix}FsdpEveryFour": percent(
            efficiency("fsdp", "every_micro_batch", "4")["efficiency"]
        ),
        f"{prefix}FsdpNccl": percent(efficiency("fsdp", "once", "4")["nccl_share"]),
    }


def _inference(rows: list[dict[str, str]]) -> dict[str, str]:
    top = str(max(int(r["concurrency"]) for r in rows))
    low = str(min(int(r["concurrency"]) for r in rows))
    result = {"InfTopConcurrency": top, "InfLowConcurrency": low}
    for backend, title in (("hf", "Hf"), ("vllm", "Vllm")):
        result[f"Inf{title}Top"] = integer(
            _one(rows, backend=backend, concurrency=top)["output_tokens_per_second"]
        )
        result[f"Inf{title}Low"] = integer(
            _one(rows, backend=backend, concurrency=low)["output_tokens_per_second"]
        )
    ratio = float(_one(rows, backend="vllm", concurrency=top)["output_tokens_per_second"]) / float(
        _one(rows, backend="hf", concurrency=top)["output_tokens_per_second"]
    )
    result["InfRatioTop"] = f"{ratio:.1f}"
    return result


def _profile(rows: list[dict[str, str]]) -> dict[str, str]:
    result = {}
    for rank, title in enumerate(("One", "Two", "Three")):
        result[f"ProfOp{title}"] = rf"\texttt{{{tex.escape(rows[rank]['operator'])}}}"
        result[f"ProfShare{title}"] = percent(rows[rank]["share"])
    return result


def _throughput(rows: list[dict[str, str]]) -> dict[str, str]:
    packed = _one(rows, model="full-0.5b", packing="True", micro_batch_tokens="16384")
    plain = _one(rows, model="full-0.5b", packing="False", micro_batch_tokens="16384")
    lora = _one(rows, model="lora-0.5b", micro_batch_tokens="16384")
    large = _one(rows, model="lora-1.5b", micro_batch_tokens="16384")
    gain = 100 * (float(packed["tokens_per_second"]) / float(plain["tokens_per_second"]) - 1)
    return {
        "TputPacked": integer(packed["tokens_per_second"]),
        "TputUnpacked": integer(plain["tokens_per_second"]),
        "TputPackGain": f"{gain:+.1f}",
        "TputLora": integer(lora["tokens_per_second"]),
        "TputLarge": integer(large["tokens_per_second"]),
    }


def _kv(rows: list[dict[str, str]]) -> dict[str, str]:
    small, large = rows[0], rows[1]
    return {
        "KvSmallBytes": integer(small["computed_bytes_per_token"]),
        "KvSmallMeasured": fixed(1)(small["measured_bytes_per_token"]),
        "KvLargeBytes": integer(large["computed_bytes_per_token"]),
        "KvLargeMeasured": fixed(1)(large["measured_bytes_per_token"]),
        "KvSmallSequences": integer(small["sequences_of_16384_tokens"]),
        "KvLargeSequences": integer(large["sequences_of_16384_tokens"]),
    }


def _quantization(rows: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """The GPU type of the quantization measurements, which differs from that of training."""
    gpus = sorted({r["gpu"] for r in rows if r.get("gpu")})
    return {"GpuQuantName": tex.escape(", ".join(gpus)) if gpus else tex.MISSING}


GROUPS: dict[str, tuple[Callable[..., dict[str, str]], tuple[str, ...]]] = {
    "attention": (_attention, ()),
    "compile": (_compile, ()),
    "kernel": (_kernel, ()),
    "distributed": (_distributed, ("NoPeer",)),
    "distributed_p2p": (_distributed, ("Peer",)),
    "inference": (_inference, ()),
    "profile_ops": (_profile, ()),
    "throughput": (_throughput, ()),
    "kv_cache": (_kv, ()),
    "quantization": (_quantization, ()),
}


def _names() -> tuple[str, ...]:
    """Every macro name, so that the paper checks work when a CSV is missing."""
    fixture = {
        "attention": [
            {
                "attention": a,
                "length": str(n),
                "status": "ok",
                "tokens_per_second": "1",
                "peak_memory_gib": "1",
            }
            for a in ("eager", "sdpa", "flash_attention_2")
            for n in (1, 2)
        ],
        "compile": [
            {
                "compile": m,
                "bucket": "1",
                "tokens_per_second": "1",
                "first_step_seconds": "1",
                "graphs_first_step": "1",
                "graphs_later_steps": "1",
            }
            for m in ("off", "on", "on_bucketed")
        ],
        "kernel": [
            {
                "method": m,
                "length": n,
                "head_gradient": h,
                "median_seconds": "1",
                "extra_memory_gib": "1",
            }
            for m in ("naive", "chunked_pytorch", "triton", "liger")
            for n in ("1", "2")
            for h in ("True", "False")
        ],
        "distributed": [
            {
                "method": m,
                "gradient_sync": s,
                "world_size": n,
                "efficiency": "1",
                "nccl_share": "1",
                "gpu": "x",
            }
            for m, s in (
                ("ddp", "once"),
                ("ddp", "every_micro_batch"),
                ("fsdp", "once"),
                ("fsdp", "every_micro_batch"),
            )
            for n in ("2", "4")
        ],
        "inference": [
            {"backend": b, "concurrency": c, "output_tokens_per_second": "1"}
            for b in ("hf", "vllm")
            for c in ("1", "2")
        ],
        "profile_ops": [{"operator": "x", "share": "1"}] * 3,
        "throughput": [
            {"model": m, "packing": p, "micro_batch_tokens": "16384", "tokens_per_second": "1"}
            for m, p in (
                ("full-0.5b", "True"),
                ("full-0.5b", "False"),
                ("lora-0.5b", "True"),
                ("lora-1.5b", "True"),
            )
        ],
        "quantization": [{"gpu": "x"}],
        "kv_cache": [
            {
                "computed_bytes_per_token": "1",
                "measured_bytes_per_token": "1",
                "sequences_of_16384_tokens": "1",
            }
        ]
        * 2,
    }
    names: list[str] = []
    for stem, (make, args) in GROUPS.items():
        rows = fixture.get(stem, fixture["distributed"])
        names += list(make(rows, *args))
    return tuple(names)


NAMES = _names()


def macros(results: Path) -> dict[str, str]:
    """Result macros of the system measurements; a missing CSV leaves its macros open."""
    values = dict.fromkeys(NAMES, tex.MISSING)
    for stem, (make, args) in GROUPS.items():
        path = Path(results) / "system" / f"{stem}.csv"
        if path.exists():
            values |= make(read_csv(path), *args)
    return values
