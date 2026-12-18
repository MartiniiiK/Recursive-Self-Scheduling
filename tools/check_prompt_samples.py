"""Check exact prompt export and optionally audit an old SQLite archive, offline."""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
import lzma
from pathlib import Path
import shutil
import sqlite3
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rss.evolve.sampling import Store
from rss.report.prompt_samples import remember_plan, write_prompt_samples


class Tokenizer:
    def __call__(self, texts, **kwargs):
        assert kwargs == dict(truncation=True, max_length=12, return_token_type_ids=False)
        return {"input_ids": [list(text.encode()[-12:]) for text in texts]}

    def decode(self, ids, **kwargs):
        assert kwargs == dict(skip_special_tokens=False, clean_up_tokenization_spaces=False)
        return bytes(ids).decode()


def check(out):
    store = Store(str(out / "record.sqlite"))
    tok = Tokenizer()
    policy = SimpleNamespace(tok=tok, render=lambda m: "<s>" + m[0]["content"],
                             cfg=SimpleNamespace(max_prompt_tokens=12))
    runner = SimpleNamespace(store=store, policy=policy)
    with closing(store.con) as con:
        def put(kind, text):
            return store.put_prompt(kind, json.dumps([dict(role="user", content=text)]),
                                    len(text), list(text.encode()))

        boot = put("bootstrap", "startup")
        menu = put("archive_choice", "pick a case")
        raw = [dict(role="user", content="this part was truncated. review queue")]
        plan = remember_plan(runner, 1, 1, 0, raw)
        constrained = remember_plan(runner, 2, 2, 0, raw, ids=list(b"menu tokens"))
        draws = []
        for r in (1, 2):
            for wave in (1, 2):
                name = f"r{r}w{wave}"
                first = put("system_segment", name + " first")
                last = put("system_segment", name + " next")
                system = dict(root=False, wave=wave, plan_prompt_sha=plan if wave == 1 else constrained,
                              plan_example=wave == 2, archive_choices=[],
                              segments=[dict(start=0, prompt_sha=first), dict(start=4, prompt_sha=last)])
                if r == 1:
                    system["archive_choices"].append(dict(choice=1, stage="evidence", prompt_sha=menu))
                draws.append(dict(draw_id=name, round=r, anchor={"system": system}))
        before = con.total_changes
        assert write_prompt_samples(con, draws, out, tok)
        body = (out / "prompt_samples.md").read_text(encoding="utf-8")
        assert body.count("## ") == 9 and "r1w1 first" not in body and "r1w2 next" not in body
        assert "r2w1 first" in body and "r2w2 next" in body
        assert boot in body and "pick a case" in body
        assert "review queue" in body and "menu tokens" in body and "truncated" not in body
        assert con.total_changes == before


def archive(path, out):
    if path.is_dir():
        path = path / ("record.sqlite" if (path / "record.sqlite").exists() else "record.sqlite.xz")
    if path.suffix == ".xz":
        with lzma.open(path) as src, (out / "archive.sqlite").open("xb") as dst:
            shutil.copyfileobj(src, dst)
        path = out / "archive.sqlite"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        draws = [dict(round=r, draw_id=k, anchor=json.loads(raw)) for r, k, raw in con.execute(
            "select round_id,draw_id,anchor_json from draw where round_id>0 and lane='system' "
            "order by round_id,slot")]
        assert draws and write_prompt_samples(con, draws, out)
        lines = (out / "prompt_samples.md").read_text(encoding="utf-8").splitlines()
        shown = [s.split("`")[1] for s in lines if s.startswith("SHA `")]
        assert shown and any("Fresh" in s for s in lines)
        for sha in shown:
            kind, raw, count, encoded = con.execute(
                "select kind,text,n_tokens,ids_json from prompt where sha=?", (sha,)).fetchone()
            assert sha == hashlib.sha256((kind + "\0" + raw).encode()).hexdigest()
            if encoded:
                assert len(json.loads(encoded)) == count
        print(f"{len(draws)} archived draws and {len(shown)} exported prompt references verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        check(Path(tmp))
        if args.archive:
            archive(args.archive, Path(tmp))
    print("Prompt sampling and read-only export passed.")
