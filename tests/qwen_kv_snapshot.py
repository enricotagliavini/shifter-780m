"""Qwen4 and Qwen3.6 integration probe. Requires a model and a suitable Vulkan GPU.

python3 tests/qwen_kv_snapshot.py build/engine --model ... --capacity 262144 --spec-k 3 ...

Repeat with --spec-k 0, a smaller capacity, or ENGINE_EAGER_KV=1. Compare
digests only with the same model, KV format and MTP settings. This exercises
bank boundaries across layers without submitting a full 256K prompt.

"""
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile


def main():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    with tempfile.TemporaryDirectory() as td, subprocess.Popen(
        [*sys.argv[1:], "--serve"], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        # Random tokens can fail the confidence gate on every round. Exercise
        # MTP verification across restores even on low-confidence prefixes.
        env={**os.environ, "ENGINE_SPEC_CONF": "0"},
    ) as engine:
        def reply():
            while True:
                line = engine.stdout.readline()
                if not line:
                    raise RuntimeError("engine exited before replying")
                data = json.loads(line)
                if not data.get("progress"):
                    assert "error" not in data and data.get("ok", True), data
                    return data

        def run(op, **args):
            print(json.dumps(dict(op=op, **args)), file=engine.stdin, flush=True)
            return reply()

        def sample():
            run("begin", temperature=0, seed=55, top_k=1)
            entries = []
            for _ in range(6):
                r = run("next_spec", max=5)
                entries.append((r["toks"], r["drafted"], r["accepted"], r["pos"]))
            if startup["spec_k"]:
                assert any(row[1] for row in entries), "MTP made no proposals"
            return entries

        def digest(file):
            h = hashlib.sha256()
            with file.open("rb") as f:
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(block)
            return h.hexdigest()

        startup = reply()
        assert startup["ready"] and startup["capacity"] >= 12321
        rng = random.Random(147)
        ids = [rng.randrange(256, 20000) for _ in range(12291)]
        # Boundary split, full-sized tiles on a sparse prefix, and a partial pool.
        for start, stop in ((0, 8192), (8192, 12288), (12288, 12291)):
            result = run("feed", ids=ids[start:stop])
            assert result["pos"] == stop
        run("snapshot", slot=0, kv=True)
        a, b = Path(td)/"a", Path(td)/"b"
        run("save_snapshot", slot=0, path=str(a))
        expected = sample()
        for source in (0, 1):
            run("reset")
            run("trim_kv", keep=0)
            if source:
                run("load_snapshot", slot=source, path=str(a))
            restored = run("restore", slot=source)
            assert restored["pos"] == len(ids)
            run("free_snapshot", slot=source)
            if source:
                run("snapshot", slot=2, kv=True)
                run("save_snapshot", slot=2, path=str(b))
                run("free_snapshot", slot=2)
                assert digest(a) == digest(b), "snapshot changed after trim and restore"
            current = sample()
            assert current == expected, "different speculative token IDs or acceptance"
        print(json.dumps(dict(snapshot_sha256=digest(a), rounds=expected)))
        engine.stdin.close()
        status = engine.wait(timeout=30)
        assert status == 0


if __name__ == "__main__":
    main()
