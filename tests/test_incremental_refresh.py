"""Tests for incremental corpus delta apply, CLI refresh fallback, and ETag summaries."""
from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import json
import sqlite3
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from mumwelt import cli, client, config, context, corpus, delta, summaries

SCHEMA_DDL = """
CREATE TABLE chunks(
  id INTEGER PRIMARY KEY, source TEXT, kind TEXT, ref TEXT, parent TEXT,
  title TEXT, author TEXT, date TEXT, url TEXT NOT NULL, text TEXT,
  hash TEXT, embedding BLOB, embed_space TEXT,
  part INTEGER DEFAULT 0, n_parts INTEGER DEFAULT 1, syms TEXT);
CREATE INDEX idx_chunks_source ON chunks(source);
CREATE INDEX idx_chunks_space  ON chunks(embed_space);
CREATE INDEX idx_chunks_date   ON chunks(date);
CREATE INDEX idx_chunks_key    ON chunks(source,kind,ref);
CREATE INDEX idx_chunks_url    ON chunks(url);
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
CREATE VIRTUAL TABLE chunks_fts USING fts5(
  text, title, syms, content='chunks', content_rowid='id');
"""


def _vec(seed: str, dim: int) -> bytes:
    h = int.from_bytes(hashlib.sha1(seed.encode()).digest()[:8], "big")
    v = np.random.default_rng(h).random(dim, dtype=np.float32)
    return v.tobytes()


def _pack_frame(tag: bytes, obj, binary: bytes = b"") -> bytes:
    jb = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return delta.FRAME_HEADER.pack(tag[0], len(jb), len(binary)) + jb + binary


def _write_delta(path: Path, *, generation: str, from_rev: int, to_rev: int,
                 meta: dict, deletes: list[list[str]],
                 upserts: list[tuple[dict, bytes]]) -> Path:
    with gzip.open(path, "wb") as gz:
        gz.write(_pack_frame(b"H", {
            "version": delta.DELTA_FORMAT,
            "generation": generation,
            "from_rev": from_rev,
            "to_rev": to_rev,
            "meta": meta,
            "n_deletes": len(deletes),
            "n_upserts": len(upserts),
        }))
        if deletes:
            gz.write(_pack_frame(b"D", deletes))
        for obj, emb in upserts:
            gz.write(_pack_frame(b"U", obj, emb))
        gz.write(_pack_frame(b"E", {
            "n_deletes": len(deletes),
            "n_upserts": len(upserts),
        }))
    return path


def _row_dict(source, kind, ref, text, *, parent=None, title=None, author="alice",
              date="2026-12-01", url=None, embed_space="prose", syms=None,
              part=0, n_parts=1):
    return {
        "source": source, "kind": kind, "ref": ref, "parent": parent,
        "title": title or f"{source} {ref}", "author": author, "date": date,
        "url": url or f"https://example.org/{source}/{ref}",
        "text": text, "hash": hashlib.sha1(text.encode()).hexdigest(),
        "embed_space": embed_space, "part": part, "n_parts": n_parts, "syms": syms,
    }


def _build_meta(rows: list[tuple[dict, bytes]], generation: str, rev: int) -> dict[str, str]:
    per_source: dict[str, int] = {}
    per_space: dict[str, int] = {}
    space_sources: dict[str, set[str]] = {}
    embedded = 0
    for obj, emb in rows:
        per_source[obj["source"]] = per_source.get(obj["source"], 0) + 1
        if emb:
            embedded += 1
            sp = obj["embed_space"]
            per_space[sp] = per_space.get(sp, 0) + 1
            space_sources.setdefault(sp, set()).add(obj["source"])
    spaces = {
        "prose": {"model": "stub-prose", "dim": 4,
                  "sources": sorted(space_sources.get("prose", ())),
                  "chunks": per_space.get("prose", 0)},
        "code": {"model": "stub-code", "dim": 8,
                 "sources": sorted(space_sources.get("code", ())),
                 "chunks": per_space.get("code", 0)},
    }
    return {
        "model": "stub-prose",
        "dim": "4",
        "spaces": json.dumps(spaces),
        "per_space": json.dumps(per_space),
        "chunks": str(len(rows)),
        "embedded": str(embedded),
        "deferred": str(len(rows) - embedded),
        "built_at_epoch": str(1700000000 + rev * 3600),
        "per_source": json.dumps(per_source),
        "sync_stats": "{}",
        "generation": generation,
        "rev": str(rev),
    }


def _create_db(path: Path, rows: list[tuple[dict, bytes]], generation: str, rev: int) -> dict[str, str]:
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    con.executescript(SCHEMA_DDL)
    for obj, emb in rows:
        cur = con.execute(
            "INSERT INTO chunks(source,kind,ref,parent,title,author,date,url,text,hash,"
            "embedding,embed_space,part,n_parts,syms) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (obj["source"], obj["kind"], obj["ref"], obj["parent"], obj["title"],
             obj["author"], obj["date"], obj["url"], obj["text"], obj["hash"],
             emb or None, obj["embed_space"] if emb else None,
             obj["part"], obj["n_parts"], obj["syms"]),
        )
        con.execute(
            "INSERT INTO chunks_fts(rowid, text, title, syms) VALUES(?,?,?,?)",
            (cur.lastrowid, obj["text"], obj["title"], obj["syms"]),
        )
    meta = _build_meta(rows, generation, rev)
    con.executemany("INSERT INTO meta(key, value) VALUES(?, ?)", list(meta.items()))
    con.commit()
    con.close()
    return meta


class TestApplyDelta(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.db = self.tmp / "corpus-index.db"

    def _check_fts_integrity(self) -> None:
        con = sqlite3.connect(self.db)
        try:
            con.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('integrity-check')")
        finally:
            con.close()

    def test_insert_update_delete_and_deferred_embedding(self) -> None:
        r0 = (_row_dict("github", "issue", "1", "original alpha issue"), _vec("g1", 4))
        r1 = (_row_dict("github", "issue", "2", "obsolete beta issue"), _vec("g2", 4))
        r2 = (_row_dict("code", "code", "a.py#L1-L40", "def fooBar(): pass",
                        embed_space=None, syms="foo bar"), b"")
        _create_db(self.db, [r0, r1, r2], "gen1", 1)

        # Rev 2: update r0 text, delete r1, resolve r2 embedding, insert r3
        r0_new = (_row_dict("github", "issue", "1", "updated gamma issue"), _vec("g1b", 4))
        r2_new = (_row_dict("code", "code", "a.py#L1-L40", "def fooBar(): pass",
                            embed_space="code", syms="foo bar"), _vec("c1", 8))
        r3 = (_row_dict("discord", "message", "m9", "fresh delta message"), _vec("d9", 4))
        final_rows = [r0_new, r2_new, r3]
        meta2 = _build_meta(final_rows, "gen1", 2)

        df = _write_delta(
            self.tmp / "d.gz",
            generation="gen1", from_rev=1, to_rev=2, meta=meta2,
            deletes=[["github", "issue", "2"]],
            upserts=[r0_new, r2_new, r3],
        )
        res = delta.apply_delta(self.db, df, expected_gen="gen1", expected_from_rev=1)
        self.assertEqual(res, {"from_rev": 1, "to_rev": 2, "upserts": 3, "deletes": 1, "chunks": 3})
        self._check_fts_integrity()

        with mock.patch.object(config, "CORPUS", self.db):
            # Old text for updated/deleted rows must not match FTS
            self.assertEqual(corpus.search("original", fts_only=True), [])
            self.assertEqual(corpus.search("obsolete", fts_only=True), [])
            # Updated and new rows match FTS
            hits = corpus.search("gamma", fts_only=True)
            self.assertEqual([h["ref"] for h in hits], ["1"])
            hits = corpus.search("fresh", fts_only=True)
            self.assertEqual([h["ref"] for h in hits], ["m9"])
            # Code row gained its vector and keeps identifier FTS
            con = sqlite3.connect(self.db)
            row = con.execute(
                "SELECT embed_space, length(embedding) FROM chunks WHERE ref='a.py#L1-L40'"
            ).fetchone()
            con.close()
            self.assertEqual(row, ("code", 32))

    def test_logbooks_document_order_all_mutations(self) -> None:
        """Append, in-place edit, mid-insert, replace, delete, and swap all preserve ORDER BY id."""
        def entry(name: str, body: str = ""):
            ref = f"49-loop/notebook.md#{name}"
            return (
                _row_dict("logbooks", "entry", ref, body or f"entry {name}",
                          parent="logbooks#49",
                          url=f"https://github.com/marin-community/marin-logbooks/blob/b/logbooks/{ref}"),
                _vec(f"{name}:{body}", 4),
            )

        def current_refs() -> list[str]:
            con = sqlite3.connect(self.db)
            try:
                return [r[0].split("#")[1] for r in con.execute(
                    "SELECT ref FROM chunks WHERE source='logbooks' ORDER BY id"
                )]
            finally:
                con.close()

        rows = [entry("a"), entry("b"), entry("c"), entry("d")]
        _create_db(self.db, rows, "gen-lb", 1)

        # 1. Append 'e'
        rows = [entry("a"), entry("b"), entry("c"), entry("d"), entry("e")]
        df = _write_delta(self.tmp / "d1.gz", generation="gen-lb", from_rev=1, to_rev=2,
                          meta=_build_meta(rows, "gen-lb", 2), deletes=[], upserts=[entry("e")])
        delta.apply_delta(self.db, df, expected_gen="gen-lb", expected_from_rev=1)
        self.assertEqual(current_refs(), ["a", "b", "c", "d", "e"])

        # 2. Edit 'b' in place
        rows = [entry("a"), entry("b", "edited"), entry("c"), entry("d"), entry("e")]
        df = _write_delta(self.tmp / "d2.gz", generation="gen-lb", from_rev=2, to_rev=3,
                          meta=_build_meta(rows, "gen-lb", 3), deletes=[],
                          upserts=[entry("b", "edited")])
        delta.apply_delta(self.db, df, expected_gen="gen-lb", expected_from_rev=2)
        self.assertEqual(current_refs(), ["a", "b", "c", "d", "e"])

        # 3. Insert 'x' between 'a' and 'b' (server sends suffix x, b, c, d, e)
        rows = [entry("a"), entry("x"), entry("b", "edited"), entry("c"), entry("d"), entry("e")]
        df = _write_delta(self.tmp / "d3.gz", generation="gen-lb", from_rev=3, to_rev=4,
                          meta=_build_meta(rows, "gen-lb", 4), deletes=[], upserts=rows[1:])
        delta.apply_delta(self.db, df, expected_gen="gen-lb", expected_from_rev=3)
        self.assertEqual(current_refs(), ["a", "x", "b", "c", "d", "e"])

        # 4. Replace 'x' with 'y' (delete x, upsert suffix y, b, c, d, e)
        rows = [entry("a"), entry("y"), entry("b", "edited"), entry("c"), entry("d"), entry("e")]
        df = _write_delta(self.tmp / "d4.gz", generation="gen-lb", from_rev=4, to_rev=5,
                          meta=_build_meta(rows, "gen-lb", 5),
                          deletes=[["logbooks", "entry", "49-loop/notebook.md#x"]],
                          upserts=rows[1:])
        delta.apply_delta(self.db, df, expected_gen="gen-lb", expected_from_rev=4)
        self.assertEqual(current_refs(), ["a", "y", "b", "c", "d", "e"])

        # 5. Swap 'b' and 'c' (server sends suffix c, b, d, e)
        rows = [entry("a"), entry("y"), entry("c"), entry("b", "edited"), entry("d"), entry("e")]
        df = _write_delta(self.tmp / "d5.gz", generation="gen-lb", from_rev=5, to_rev=6,
                          meta=_build_meta(rows, "gen-lb", 6), deletes=[], upserts=rows[2:])
        delta.apply_delta(self.db, df, expected_gen="gen-lb", expected_from_rev=5)
        self.assertEqual(current_refs(), ["a", "y", "c", "b", "d", "e"])

        # Verify context.show sees exact neighbours around 'c' (y, c, b)
        with mock.patch.object(config, "CORPUS", self.db):
            res = context.show("49-loop/notebook.md#c")
            self.assertEqual([r["ref"].split("#")[1] for r in res["context"]], ["y", "c", "b"])
        self._check_fts_integrity()

    def test_corrupt_or_mismatched_delta_rolls_back_atomically(self) -> None:
        r0 = (_row_dict("github", "issue", "1", "keep me intact"), _vec("g1", 4))
        _create_db(self.db, [r0], "gen1", 1)

        # Case A: truncated gzip
        bad_gz = self.tmp / "trunc.gz"
        bad_gz.write_bytes(b"\x1f\x8b\x08\x00truncated")
        with self.assertRaises(delta.DeltaError):
            delta.apply_delta(self.db, bad_gz, expected_gen="gen1", expected_from_rev=1)

        # Case B: wrong per_source count in meta -> must roll back delete!
        bad_meta = _build_meta([r0], "gen1", 2)  # claims 1 github chunk, but delta deletes it
        df = _write_delta(self.tmp / "badcount.gz", generation="gen1", from_rev=1, to_rev=2,
                          meta=bad_meta, deletes=[["github", "issue", "1"]], upserts=[])
        with self.assertRaises(delta.DeltaError):
            delta.apply_delta(self.db, df, expected_gen="gen1", expected_from_rev=1)

        # Original row and rev=1 must be completely untouched
        con = sqlite3.connect(self.db)
        self.assertEqual(con.execute("SELECT ref FROM chunks").fetchall(), [("1",)])
        self.assertEqual(dict(con.execute("SELECT key, value FROM meta"))["rev"], "1")
        con.close()
        self._check_fts_integrity()


class TestRefreshCLI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.corpus = self.tmp / "corpus-index.db"
        self.manifest = self.tmp / "corpus-manifest.json"
        self.summaries_dir = self.tmp / "summaries"
        patches = [
            mock.patch.object(config, "CORPUS", self.corpus),
            mock.patch.object(config, "CORPUS_MANIFEST", self.manifest),
            mock.patch.object(config, "SUMMARIES", self.summaries_dir),
            mock.patch.object(config, "SUMMARIES_INDEX", self.summaries_dir / "index.html"),
            mock.patch.object(summaries, "refresh", return_value={"published": 0, "new": 0, "changed": 0}),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def _run(self, *argv: str) -> tuple[str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            cli.main(list(argv))
        return out.getvalue(), err.getvalue()

    def _sm(self, gen: str, rev: int, sha: str, *, min_rev: int = 1, include_delta: bool = True):
        m = {
            "built_at_epoch": 1700000000 + rev * 3600,
            "corpus_index": {"bytes": 1000, "sha256": sha},
        }
        if include_delta:
            m["delta"] = {"format": 1, "generation": gen, "rev": rev,
                          "min_rev": min_rev, "endpoint": "/corpus-delta"}
        return m

    def test_incremental_refresh_and_already_current(self) -> None:
        r0 = (_row_dict("github", "issue", "1", "hello"), _vec("g1", 4))
        _create_db(self.corpus, [r0], "gen1", 1)
        self.manifest.write_text(json.dumps(self._sm("gen1", 1, "sha1")))

        # Same rev -> already current, zero downloads
        with mock.patch.object(client, "manifest", return_value=self._sm("gen1", 1, "sha1")), \
             mock.patch.object(client, "download_delta") as dl_delta, \
             mock.patch.object(client, "download_corpus") as dl_full:
            out, _ = self._run("refresh")
        self.assertIn("already current", out)
        dl_delta.assert_not_called()
        dl_full.assert_not_called()

        # New rev -> incremental download, NO full download
        r1 = (_row_dict("github", "issue", "2", "world"), _vec("g2", 4))
        meta2 = _build_meta([r0, r1], "gen1", 2)

        def fake_dl_delta(gen, since, dest, endpoint="/corpus-delta"):
            _write_delta(dest, generation=gen, from_rev=since, to_rev=2,
                         meta=meta2, deletes=[], upserts=[r1])
            return dest.stat().st_size

        with mock.patch.object(client, "manifest", return_value=self._sm("gen1", 2, "sha2")), \
             mock.patch.object(client, "download_delta", side_effect=fake_dl_delta) as dl_delta, \
             mock.patch.object(client, "download_corpus") as dl_full:
            out, _ = self._run("refresh")
        self.assertIn("updated incrementally (rev 1→2: +1/-0 chunks", out)
        dl_delta.assert_called_once()
        dl_full.assert_not_called()
        self.assertEqual(corpus.meta()["rev"], "2")

    def test_fallbacks_to_full_download(self) -> None:
        r0 = (_row_dict("github", "issue", "1", "hello"), _vec("g1", 4))
        _create_db(self.corpus, [r0], "gen1", 1)

        def fake_full(expected_sha=None):
            _create_db(self.corpus, [r0], "gen2", 1)

        # 1. Generation mismatch -> full download directly
        with mock.patch.object(client, "manifest", return_value=self._sm("gen2", 1, "sha2")), \
             mock.patch.object(client, "download_delta") as dl_delta, \
             mock.patch.object(client, "download_corpus", side_effect=fake_full) as dl_full:
            out, _ = self._run("refresh")
        dl_delta.assert_not_called()
        dl_full.assert_called_once()
        self.assertIn("updated → 1 chunks", out)

        # 2. Server returns 410 DeltaUnavailable -> graceful fallback to full download
        _create_db(self.corpus, [r0], "gen1", 5)
        with mock.patch.object(client, "manifest", return_value=self._sm("gen1", 6, "sha6")), \
             mock.patch.object(client, "download_delta",
                               side_effect=client.DeltaUnavailable("delta too large", status=410)), \
             mock.patch.object(client, "download_corpus", side_effect=fake_full) as dl_full:
            out, err = self._run("refresh")
        self.assertIn("incremental unavailable", err)
        dl_full.assert_called_once()

        # 3. --force skips delta and runs full download
        _create_db(self.corpus, [r0], "gen1", 5)
        with mock.patch.object(client, "manifest", return_value=self._sm("gen1", 6, "sha6")), \
             mock.patch.object(client, "download_delta") as dl_delta, \
             mock.patch.object(client, "download_corpus", side_effect=fake_full) as dl_full:
            self._run("refresh", "--force")
        dl_delta.assert_not_called()
        dl_full.assert_called_once()


class TestSummariesIncremental(unittest.TestCase):
    def test_etag_304_skips_unchanged_weeks(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            sdir = Path(d) / "summaries"
            index_html = b'<a href="summaries/summary-2026-12-01_2026-12-07.html">w1</a>'
            page_html = b"<html>week 1</html>"
            seen_etags: list[str | None] = []

            def fake_fetch(path: str, etag: str | None = None):
                if path == "/":
                    return index_html, ""
                seen_etags.append(etag)
                if etag == '"v1"':
                    return None, '"v1"'
                return page_html, '"v1"'

            with mock.patch.object(config, "SUMMARIES", sdir), \
                 mock.patch.object(config, "SUMMARIES_INDEX", sdir / "index.html"), \
                 mock.patch.object(summaries, "_fetch", side_effect=fake_fetch):
                c1 = summaries.refresh(progress=False)
                c2 = summaries.refresh(progress=False)
                c3 = summaries.refresh(force=True, progress=False)

            self.assertEqual(c1, {"published": 1, "new": 1, "changed": 0})
            self.assertEqual(c2, {"published": 1, "new": 0, "changed": 0})
            self.assertEqual(c3, {"published": 1, "new": 0, "changed": 1})
            self.assertEqual(seen_etags, [None, '"v1"', None])


if __name__ == "__main__":
    unittest.main()
