"""Public acceptance tests for sec19-auditlog-completeness-volume."""

from __future__ import annotations

import random

from auditplan import deserialize, fit, score, serialize

QUALITY_MIN = 0.82
SIZE_MAX = 96

CLASSES = 6
BASE = (0.10, 0.18, 0.26, 0.34, 0.42, 0.50)
CURVE = (0.00, 0.05, 0.12, 0.20, 0.28, 0.35, 0.42, 0.50)
SCALE = 0.40
BUCKETS = 8


def _event(rng, classes, noise, shift):
    cls = rng.randrange(classes)
    value = rng.random()
    index = int(value * BUCKETS)
    index = 0 if index < 0 else (BUCKETS - 1 if index >= BUCKETS else index)
    target = BASE[cls] + shift + CURVE[index] + rng.gauss(0.0, noise)
    return cls, value, min(1.0, max(0.0, target))


def make_workload(seed, count=300, probes=230, noise=0.02, classes=6, shift=0.0,
                  shuffle=False):
    rng = random.Random(seed)
    samples = []
    for _ in range(count):
        cls, value, target = _event(rng, classes, noise, shift)
        samples.append({"c": cls, "v": value, "y": target})
    queries = []
    truth = []
    for _ in range(probes):
        cls, value, target = _event(rng, classes, noise, shift)
        queries.append({"c": cls, "v": value})
        truth.append(target)
    if shuffle:
        rng.shuffle(samples)
        order = list(range(probes))
        rng.shuffle(order)
        queries = [queries[index] for index in order]
        truth = [truth[index] for index in order]
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    total = 0.0
    for pred, actual in zip(preds, truth):
        error = abs(float(pred) - float(actual))
        total += min(1.0, error / SCALE)
    return max(0.0, 1.0 - total / len(truth))


def check_output(preds, queries):
    assert len(preds) == len(queries)
    for pred in preds:
        assert 0.0 <= float(pred) <= 1.0


def measure(seed, **options):
    workload = make_workload(seed, **options)
    model = fit(workload["samples"])
    payload = serialize(model)
    restored = deserialize(payload)
    preds = score(restored, workload["queries"])
    check_output(preds, workload["queries"])
    return quality_of(preds, workload["truth"]), len(payload), payload, restored, workload


def assert_balanced(seed, **options):
    quality, size, _, _, _ = measure(seed, **options)
    assert quality >= QUALITY_MIN, "quality %.4f below %s" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %s above %s" % (size, SIZE_MAX)


def test_small_scale_correctness():
    assert_balanced(seed=161, count=300, probes=220)


def test_repeatable_output():
    first = measure(seed=262, count=320, probes=200)
    second = measure(seed=262, count=320, probes=200)
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert first[2] == second[2]
    assert_balanced(seed=262, count=320, probes=200)


def test_boundary_sample_count():
    assert_balanced(seed=363)


def test_tradeoff_under_load():
    assert_balanced(seed=464, count=660, probes=320)


def test_roundtrip_preserves_scores():
    workload = make_workload(seed=565, count=360, probes=220)
    model = fit(workload["samples"])
    payload = serialize(model)
    first = score(deserialize(payload), workload["queries"])
    second = score(deserialize(payload), workload["queries"])
    assert first == second
    check_output(first, workload["queries"])
    quality = quality_of(first, workload["truth"])
    assert quality >= QUALITY_MIN
    assert len(payload) <= SIZE_MAX
