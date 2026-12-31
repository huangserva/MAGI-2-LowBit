"""CPU preflight and compact spans for the 77+ and Q1.5 releases."""
import hashlib
import json
import math
import os
import re
import struct
from types import SimpleNamespace

import torch

FMT = "qtip_mixed_1152bit"
TIERS = ("q1", "q15", "q2")
LEVELS = ("1", "1.5", "2")
# Pin both the gains (which commit to 42 payloads) and the expert order.
RELEASES = {
    "674b9361e87d64356eb85ba85c26419e0440c3ef8bffc36017223e7b1fabe64d":
        ("77+", "v215_decision", "36f6cee9c093b0add2b68b32aa34a9ce647d719d6f79837ee1a10abe81a25bf4"),
    "057051e76fd38b79e3edc29fb7e18d13129cd246f43bc1a31b672d7357911713":
        ("Q1.5", "v92_decision", "f94ba99cfad416418263e2754b7de81383ec602c2ee603db88889f638161fd8f"),
}


def require(ok, key):
    if not ok:
        raise ValueError(f"Invalid expert layout or binding: {key}")


def unique(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs), "duplicate JSON key")
    return data


def tier_order(ids, slots):
    counts = [0, 0, 0]
    prefixes = [tuple(counts)]
    require(len(ids) == len(slots) == 4096, "tier length")
    for t, s in zip(ids, slots):
        require(0 <= t < 3 and s == counts[t], "tier order")
        counts[t] += 1
        prefixes.append(tuple(counts))
    return prefixes


def validate_config(c, gate, counts):
    k = 512 if gate else 2048
    expected = dict(format=FMT, num_experts=4096, convrot=True, convrot_groupsize=256,
                    rot_in="convrot256", rot_in_seed=12345 if gate else 23456,
                    rot_out="rht256" if gate else "none", rot_out_seed=54321 if gate else 65432,
                    group_size_q1=k, group_size_q15=k, group_size_q2=64,
                    trellis_mode_q1="l12v2", trellis_mode_q15="l11v2_r15",
                    n_q1=counts[0], n_q15=counts[1], n_q2=counts[2])
    require(c == expected and all(type(c[t]) is type(v) for t, v in expected.items()), "comfy_quant")


def inspect(f, head, start, metadata, legacy):
    """pread never moves the staging cursor or feeds a header byte to SHA twice."""
    banks = {}
    for name, rec in head.items():
        if ".moe_mlp.W_" in name:
            p, field = name.rsplit(".", 1)
            banks.setdefault(p, {})[field] = rec
    if not banks:
        return None
    layer = int(os.path.basename(f.name).split("-")[1]) - 2
    base = f"block.layers.{layer}.mlp.moe_mlp.W_"
    require(2 <= layer <= 37 and set(banks) == {base+"gate_up", base+"down"}, base)
    formats, ids = set(), None
    for p, records in banks.items():
        def read(field):
            a, b = records[field]["data_offsets"]
            require(0 <= a < b <= os.fstat(f.fileno()).st_size-start and b-a <= 65536, p+"."+field)
            data = os.pread(f.fileno(), b-a, start+a)
            require(len(data) == b-a, field)
            return data

        cfg = json.loads(read("comfy_quant"), object_pairs_hook=unique)
        fmt = cfg["format"]
        formats.add(fmt)
        if fmt != FMT:
            require(fmt in legacy, f"unknown format {fmt}")
            require(set(records) == {"comfy_quant", *legacy[fmt]}, p)
            continue

        gate = p.endswith("_gate_up")
        n, k = (4096, 512) if gate else (512, 2048)
        tags = read("tier_id")
        require(ids is None or tags == ids, "gate_up / down tier_id")
        ids = tags
        require(len(read_slots := read("tier_slot")) == 8192, "tier_slot")
        counts = tier_order(ids, struct.unpack("<4096h", read_slots))[-1]
        validate_config(cfg, gate, counts)
        expected = {"tier_id": ("U8", [4096]), "tier_slot": ("I16", [4096]),
                    "weight_s_channel": ("F16", [4096, n]),
                    "comfy_quant": ("U8", [len(read("comfy_quant"))])}
        for j, t in enumerate(TIERS):
            m = counts[j]
            if not m:
                continue
            expected["weight_"+t] = ("U8", [m, n, (j+2)*k//16])
            expected["weight_codebook_"+t] = ("F32", [4096 >> j, 2])
            if j == 2:
                expected["weight_s_rel_q2"] = ("F8_E4M3", [m, n, k//64])
        require({t: (r["dtype"], r["shape"]) for t, r in records.items()} == expected, p)
    require(len(formats) == 1, base+"formats")
    if ids is not None:
        return metadata, ids


def gains(row, counts, allow_empty):
    require(row["tier_counts"] == dict(zip(TIERS, counts)) and (allow_empty or min(counts) > 0),
            "tier counts")
    require(set(row["alpha"]) == set(TIERS), "alpha keys")
    a = tuple(row["alpha"][t] for t in TIERS)
    require(all(type(v) in (float, int) and math.isfinite(v) and 0 < v <= 3.4e38
                and (n or v == 1) for v, n in zip(a, counts)) and any(v != 1 for v in a), "gain")
    return tuple(map(float, a))


def bind(files, layouts, check_type, checks):
    root = files[0].parent
    require(all(f.parent == root for f in files), "model directory")
    layers = set(range(2, 38))
    require(set(layouts) == layers, "expected 36 mixed layers")
    def small(name):
        with (root / name).open("rb") as f:
            data = f.read((1 << 20)+1)
        require(len(data) <= 1 << 20, name)
        return data

    sums = {}
    for line in small("SHA256SUMS").decode().splitlines():
        h, name = line.split(maxsplit=1)
        require(name not in sums and re.fullmatch("[a-f0-9]{64}", h), name)
        sums[name] = h
    def checked(name):
        data = small(name)
        require(hashlib.sha256(data).hexdigest() == sums.get(name), name)
        return json.loads(data, object_pairs_hook=unique)

    table = checked("gains.json")
    alloc = checked("allocation.json")
    require(sums["gains.json"] in RELEASES, "unknown gain SHA-256")
    name, field, digest = RELEASES[sums["gains.json"]]
    require(sums["allocation.json"] == digest and table.get("source_model", ".") == ".", "allocation")
    require(table["target"] == "W_down.weight_s_channel" and table["contract"] == alloc["contract"],
            "source contract")
    require(set(table["layers"]) == set(alloc["layers"]) == set(map(str, layers)), "layer keys")
    audio = root / "audio_latent_stats.safetensors"
    expected = {p.name: (checks[p] if checks is not None and p in checks else check_type(p)).expected
                for p in [*files, audio]}
    require(expected == table["source_files"] and all(sums.get(k) == h for k, h in expected.items()),
            "source file SHA-256")
    require(hashlib.sha256(small(audio.name)).hexdigest() == expected[audio.name], "audio stats")
    result, total = {}, [0, 0, 0]
    for i, (meta, ids) in layouts.items():
        row = table["layers"][str(i)]
        require(row["layer"] == i and row["source_sha256"] == expected[files[i+1].name]
                and meta["v2_contract"] == table["contract"] and meta[field] == row["decision_sha256"],
                f"layer {i} decision")
        require(ids == bytes(LEVELS.index(t) for t in alloc["layers"][str(i)]), f"layer {i} tier_id")
        counts = [ids.count(j) for j in range(3)]
        total = [x+y for x, y in zip(total, counts)]
        result[i] = gains(row, counts, name == "Q1.5")
    require(alloc["counts"] == dict(zip(LEVELS, total)), "total expert counts")
    return name, result


def bank(values, p, shape, cfg, alpha):
    """Only called after inspect + bind. Cache prefixes per resident shard."""
    e, n, k = shape
    get = lambda t: values.get(p+"."+t)
    ids, slots = get("tier_id"), get("tier_slot")
    prefix = tier_order(ids.tolist(), slots.tolist())
    gate = p.endswith("_gate_up")
    require((e, n, k) == ((4096, 4096, 512) if gate else (4096, 512, 2048)) and alpha, p)
    validate_config(cfg, gate, prefix[-1])
    parts = [*(get("weight_"+t) for t in TIERS), None, None, get("weight_s_rel_q2"),
             ids, slots, get("weight_s_channel"), *(get("weight_codebook_"+t) for t in TIERS)]
    return SimpleNamespace(fmt=FMT, parts=parts, rotated=True, prefix=prefix, meta=(k, k, k, 64),
                           output_gain=None if gate else alpha)


def issue(b, a, z, device):
    require(0 <= a < z <= 4096, "expert span")
    lo, hi = b.prefix[a], b.prefix[z]
    items = b.parts
    # A tier empty in this span is never addressed. Use a valid typed pointer.
    dummy = items[6][a:a+1]
    out = []
    for j, x in enumerate(items[:6]):
        t = j % 3
        if x is None or lo[t] == hi[t]:
            out.append(dummy)
        else:
            out.append(x[lo[t]:hi[t]].to(device, non_blocking=True).view(torch.uint8))
    book = next(x for x in items[9:] if x is not None)
    return [*out, *(x[a:z] for x in items[6:9]), *(x if x is not None else book for x in items[9:]),
            (lo, b.meta)]
