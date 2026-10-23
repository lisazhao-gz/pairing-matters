import json, re, sys

# Strip non-source files a valid SWE-bench source patch must NOT contain, so the
# graded patch is the honest source fix (and env/binary hunks can't trigger GNU
# patch's "Assuming -R" whole-patch reversal -> graded-on-base false negatives).
# Drops:
#  - test files (official tests come from test_patch at grading; PASS_TO_PASS restored by stripping edits)
#  - env/config (pyproject/setup/tox/conftest), venv, agent scratch scripts, binaries, .bak/.orig
#  - docs + i18n catalogs (.rst/.md/CHANGES, .mo/.po/.pot) that regen as huge/binary diffs
STRIP = re.compile(
    r"(^|/)(venv|\.venv|env|node_modules|__pycache__)/"
    r"|(^|/)tests?/|(^|/)test_[^/]*\.py$|(^|/)[^/]*_test\.py$|(^|/)conftest\.py$"
    # scratch scripts: generic words only when at REPO ROOT (no slash) to avoid stripping package source
    r"|^(reproduce|repro|debug|analyze|understand|final_test|final|verify|check|scratch|tmp|fix|fixed|mcve|demo|example|poc|snippet|run)[^/]*\.(py|txt|md|sh)$"
    r"|(^|/)(reproduce|repro|debug|mcve|poc)[^/]*\.(py|txt|md|sh)$"   # these are scratch anywhere
    r"|(^|/)[^/]*(_fix|_repro|_debug|_issue|_bug|_test|_mcve|_demo|_example|_poc)[^/]*\.py$"
    r"|(^|/)(pyproject\.toml|setup\.py|setup\.cfg|tox\.ini)(\.bak)?$"
    r"|(^|/)(CHANGES|CHANGELOG|HISTORY|NEWS)[^/]*$|(^|/)docs?/"
    r"|\.(rst|md|txt|mo|po|pot|gmo|qm|bak|backup|orig|save|rej|pyc|pyo|so|o|log|png|jpg|gif|whl|tmp)$"
)

def split(p):
    ls = p.splitlines(keepends=True)
    idx = [i for i, l in enumerate(ls) if l.startswith("diff --git ")]
    if not idx:
        return
    idx.append(len(ls))
    for a, b in zip(idx, idx[1:]):
        m = re.search(r"diff --git a/(.+?) b/", ls[a])
        yield (m.group(1) if m else ""), "".join(ls[a:b])

src, dst = sys.argv[1], sys.argv[2]
out = open(dst, "w")
for line in open(src):
    if not line.strip():
        continue
    d = json.loads(line)
    p = d.get("model_patch") or ""
    if p:
        secs = list(split(p))
        newp = "".join(s for path, s in secs if not STRIP.search(path))
        dropped = [path for path, _ in secs if STRIP.search(path)]
        if dropped:
            print("  %s: %d->%dB dropped %s" % (d["instance_id"].split("__")[-1], len(p), len(newp), dropped[:4]))
    else:
        newp = p
    d["model_patch"] = newp
    out.write(json.dumps(d) + "\n")
out.close()
print("filtered ->", dst)
