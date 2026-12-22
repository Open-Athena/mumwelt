"""Apply incremental corpus deltas from marinmirror to the local ``corpus-index.db``.

Mirror of ``marinmirror.pipeline.delta``. Reads a gzipped framed delta file in O(1)
memory and applies all deletes, upserts, FTS5 updates, and ``meta`` replacement inside a
single SQLite transaction. Any structural/count mismatch rolls back cleanly and raises
``DeltaError`` so ``mum refresh`` can fall back to a full download.
"""
from __future__ import annotations

import gzip
import json
import sqlite3
import struct
from pathlib import Path
from typing import Iterator

DELTA_FORMAT = 1
FRAME_HEADER = struct.Struct(">BII")


class DeltaError(RuntimeError):
    """Delta could not be applied cleanly; caller should fall back to a full download."""


def _read_exact(fh, n: int) -> bytes:
    out = bytearray()
    while len(out) < n:
        chunk = fh.read(n - len(out))
        if not chunk:
            raise DeltaError(f"truncated delta stream (expected {n} bytes, got {len(out)})")
        out.extend(chunk)
    return bytes(out)


def _iter_frames(fh) -> Iterator[tuple[bytes, object, bytes]]:
    while True:
        hdr = fh.read(FRAME_HEADER.size)
        if not hdr:
            return
        if len(hdr) < FRAME_HEADER.size:
            hdr += _read_exact(fh, FRAME_HEADER.size - len(hdr))
        tag_byte, jlen, blen = FRAME_HEADER.unpack(hdr)
        jbytes = _read_exact(fh, jlen) if jlen else b""
        bbytes = _read_exact(fh, blen) if blen else b""
        try:
            obj = json.loads(jbytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as e:
            raise DeltaError(f"malformed delta frame JSON: {e}") from e
        yield bytes([tag_byte]), obj, bbytes


def _logbook_group(kind: str, ref: str | None, parent: str | None) -> tuple[str, str]:
    if kind in ("issue", "comment"):
        return ("issue", (parent or ref or "").split(":p")[0])
    return (kind, (ref or "").split("#")[0])


def _fts_cols(con: sqlite3.Connection) -> int:
    try:
        cur = con.execute("SELECT * FROM chunks_fts LIMIT 0")
        return len(cur.description or ())
    except sqlite3.OperationalError:
        return 0


def _delete_row(con: sqlite3.Connection, rowid: int, text, title, syms) -> None:
    con.execute(
        "INSERT INTO chunks_fts(chunks_fts, rowid, text, title, syms) "
        "VALUES('delete', ?, ?, ?, ?)",
        (rowid, text, title, syms),
    )
    con.execute("DELETE FROM chunks WHERE id=?", (rowid,))


def _insert_row(con: sqlite3.Connection, obj: dict, emb: bytes | None) -> int:
    cur = con.execute(
        "INSERT INTO chunks(source,kind,ref,parent,title,author,date,url,text,hash,"
        "embedding,embed_space,part,n_parts,syms) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            obj["source"], obj["kind"], obj["ref"], obj.get("parent"),
            obj.get("title"), obj.get("author"), obj.get("date"), obj["url"],
            obj.get("text"), obj.get("hash"), emb, obj.get("embed_space"),
            obj.get("part", 0), obj.get("n_parts", 1), obj.get("syms"),
        ),
    )
    rowid = cur.lastrowid
    con.execute(
        "INSERT INTO chunks_fts(rowid, text, title, syms) VALUES(?, ?, ?, ?)",
        (rowid, obj.get("text"), obj.get("title"), obj.get("syms")),
    )
    return rowid


def _update_row(con: sqlite3.Connection, rowid: int, old_text, old_title, old_syms,
                obj: dict, emb: bytes | None) -> None:
    con.execute(
        "INSERT INTO chunks_fts(chunks_fts, rowid, text, title, syms) "
        "VALUES('delete', ?, ?, ?, ?)",
        (rowid, old_text, old_title, old_syms),
    )
    con.execute(
        "UPDATE chunks SET parent=?, title=?, author=?, date=?, url=?, text=?, hash=?, "
        "embedding=?, embed_space=?, part=?, n_parts=?, syms=? WHERE id=?",
        (
            obj.get("parent"), obj.get("title"), obj.get("author"), obj.get("date"),
            obj["url"], obj.get("text"), obj.get("hash"), emb, obj.get("embed_space"),
            obj.get("part", 0), obj.get("n_parts", 1), obj.get("syms"), rowid,
        ),
    )
    con.execute(
        "INSERT INTO chunks_fts(rowid, text, title, syms) VALUES(?, ?, ?, ?)",
        (rowid, obj.get("text"), obj.get("title"), obj.get("syms")),
    )


def _apply_upsert(con: sqlite3.Connection, obj: dict, emb: bytes | None) -> None:
    rows = con.execute(
        "SELECT id, text, title, syms FROM chunks WHERE source=? AND kind=? AND ref=? ORDER BY id",
        (obj["source"], obj["kind"], obj["ref"]),
    ).fetchall()
    if len(rows) == 1:
        rid, old_t, old_ti, old_s = rows[0]
        _update_row(con, rid, old_t, old_ti, old_s, obj, emb)
    else:
        for rid, old_t, old_ti, old_s in rows:
            _delete_row(con, rid, old_t, old_ti, old_s)
        _insert_row(con, obj, emb)


def _apply_logbook_group(con: sqlite3.Connection,
                         items: list[tuple[dict, bytes | None]]) -> None:
    """Apply upserts for one logbook ordering group while preserving ``ORDER BY id``.

    Pure appends and in-place edits keep existing rowids; any insertion before an existing
    row or reordering deletes the affected suffix and re-inserts it in server order so
    ``id`` stays strictly increasing in document order.
    """
    existing: list[list[tuple]] = [
        con.execute(
            "SELECT id, text, title, syms FROM chunks "
            "WHERE source=? AND kind=? AND ref=? ORDER BY id",
            (obj["source"], obj["kind"], obj["ref"]),
        ).fetchall()
        for obj, _ in items
    ]
    seen_new = False
    prev_id = -1
    need_reinsert = False
    for matches in existing:
        if len(matches) == 0:
            seen_new = True
        elif len(matches) > 1:
            need_reinsert = True
            break
        else:
            rid = matches[0][0]
            if seen_new or rid <= prev_id:
                need_reinsert = True
                break
            prev_id = rid

    if need_reinsert:
        for matches in existing:
            for rid, old_t, old_ti, old_s in matches:
                _delete_row(con, rid, old_t, old_ti, old_s)
        for obj, emb in items:
            _insert_row(con, obj, emb)
    else:
        for (obj, emb), matches in zip(items, existing):
            if matches:
                rid, old_t, old_ti, old_s = matches[0]
                _update_row(con, rid, old_t, old_ti, old_s, obj, emb)
            else:
                _insert_row(con, obj, emb)


def _nonzero(d: dict) -> dict[str, int]:
    return {str(k): int(v) for k, v in d.items() if int(v)}


def apply_delta(corpus_path: Path, delta_file: Path, *,
                expected_gen: str, expected_from_rev: int) -> dict:
    """Apply ``delta_file`` to ``corpus_path`` in one atomic transaction."""
    con = sqlite3.connect(corpus_path, isolation_level=None, timeout=30)
    in_tx = False
    try:
        if _fts_cols(con) != 3:
            raise DeltaError("local corpus FTS schema is incompatible with incremental updates")

        con.execute("BEGIN IMMEDIATE")
        in_tx = True

        local_meta = dict(con.execute("SELECT key, value FROM meta"))
        if local_meta.get("generation") != expected_gen:
            raise DeltaError("local corpus generation changed before delta apply")
        try:
            local_rev = int(local_meta.get("rev", ""))
        except ValueError as e:
            raise DeltaError("local corpus has no valid revision") from e
        if local_rev != expected_from_rev:
            raise DeltaError(
                f"local corpus rev {local_rev} does not match delta base {expected_from_rev}"
            )

        header = None
        trailer = None
        applied_deletes = 0
        applied_upserts = 0
        lb_groups: dict[tuple[str, str], list[tuple[dict, bytes | None]]] = {}

        try:
            with gzip.open(delta_file, "rb") as fh:
                for tag, obj, binary in _iter_frames(fh):
                    if trailer is not None:
                        raise DeltaError("unexpected trailing data after delta end frame")
                    if header is None:
                        if tag != b"H" or not isinstance(obj, dict):
                            raise DeltaError("delta stream missing header frame")
                        if obj.get("version") != DELTA_FORMAT:
                            raise DeltaError(f"unsupported delta format {obj.get('version')!r}")
                        if obj.get("generation") != expected_gen:
                            raise DeltaError("delta generation mismatch")
                        if obj.get("from_rev") != expected_from_rev:
                            raise DeltaError("delta base revision mismatch")
                        if not isinstance(obj.get("meta"), dict):
                            raise DeltaError("delta header missing meta")
                        header = obj
                    elif tag == b"D":
                        if not isinstance(obj, list):
                            raise DeltaError("malformed delete frame")
                        for item in obj:
                            s, kd, ref = item
                            rows = con.execute(
                                "SELECT id, text, title, syms FROM chunks "
                                "WHERE source=? AND kind=? AND ref=?",
                                (s, kd, ref),
                            ).fetchall()
                            for rid, old_t, old_ti, old_s in rows:
                                _delete_row(con, rid, old_t, old_ti, old_s)
                            applied_deletes += 1
                    elif tag == b"U":
                        if not isinstance(obj, dict):
                            raise DeltaError("malformed upsert frame")
                        emb = binary if binary else None
                        if obj.get("source") == "logbooks":
                            grp = _logbook_group(obj["kind"], obj.get("ref"), obj.get("parent"))
                            lb_groups.setdefault(grp, []).append((obj, emb))
                        else:
                            _apply_upsert(con, obj, emb)
                        applied_upserts += 1
                    elif tag == b"E":
                        if not isinstance(obj, dict):
                            raise DeltaError("malformed end frame")
                        trailer = obj
                    else:
                        raise DeltaError(f"unknown delta frame tag {tag!r}")
        except (OSError, EOFError, zlib_error()) as e:
            raise DeltaError(f"corrupt gzip delta stream: {e}") from e

        if header is None or trailer is None:
            raise DeltaError("incomplete delta stream (missing header or end frame)")
        if (
            applied_deletes != header.get("n_deletes")
            or applied_deletes != trailer.get("n_deletes")
            or applied_upserts != header.get("n_upserts")
            or applied_upserts != trailer.get("n_upserts")
        ):
            raise DeltaError(
                f"delta count mismatch (applied +{applied_upserts}/-{applied_deletes}, "
                f"expected +{header.get('n_upserts')}/-{header.get('n_deletes')})"
            )

        for items in lb_groups.values():
            _apply_logbook_group(con, items)

        new_meta = header["meta"]
        con.execute("DELETE FROM meta")
        con.executemany(
            "INSERT INTO meta(key, value) VALUES(?, ?)",
            [(str(k), str(v)) for k, v in new_meta.items()],
        )

        # Fast index-only verification before committing.
        actual_per_source = _nonzero(
            dict(con.execute("SELECT source, COUNT(*) FROM chunks GROUP BY source"))
        )
        expected_per_source = _nonzero(json.loads(new_meta.get("per_source") or "{}"))
        if actual_per_source != expected_per_source:
            raise DeltaError(
                f"per-source count mismatch after delta: {actual_per_source} != {expected_per_source}"
            )
        expected_total = int(new_meta.get("chunks") or 0)
        if sum(actual_per_source.values()) != expected_total:
            raise DeltaError(
                f"total chunk count mismatch after delta: "
                f"{sum(actual_per_source.values())} != {expected_total}"
            )

        actual_per_space = _nonzero(
            dict(con.execute(
                "SELECT embed_space, COUNT(*) FROM chunks "
                "WHERE embed_space IS NOT NULL GROUP BY embed_space"
            ))
        )
        expected_per_space = _nonzero(json.loads(new_meta.get("per_space") or "{}"))
        if actual_per_space != expected_per_space:
            raise DeltaError(
                f"per-space vector count mismatch after delta: "
                f"{actual_per_space} != {expected_per_space}"
            )
        expected_embedded = int(new_meta.get("embedded") or 0)
        if sum(actual_per_space.values()) != expected_embedded:
            raise DeltaError(
                f"embedded count mismatch after delta: "
                f"{sum(actual_per_space.values())} != {expected_embedded}"
            )

        con.execute("COMMIT")
        in_tx = False
        con.execute("PRAGMA optimize")
        return {
            "from_rev": header["from_rev"],
            "to_rev": header["to_rev"],
            "upserts": applied_upserts,
            "deletes": applied_deletes,
            "chunks": expected_total,
        }
    except BaseException:
        if in_tx:
            try:
                con.execute("ROLLBACK")
            except sqlite3.Error:
                pass
        raise
    finally:
        con.close()


def zlib_error():
    import zlib
    return zlib.error
