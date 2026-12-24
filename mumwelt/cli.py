"""``mum`` — the Marin context CLI.

    mum status                     freshness of the local corpus + summaries vs upstream
    mum refresh [--force]          pull the latest corpus (marinmirror) + weekly summaries (mws.oa.dev)
    mum search "<q>" [...]         hybrid keyword+semantic search; cited hits
    mum search-multi "q1" "q2" ... run several queries concurrently, merged+deduped
    mum show <url|ref>             expand a hit to its context (discord window / github thread /
                                   logbook entry or blog section with its neighbours)
    mum run <project>/<run>        a W&B run's metadata + final summary numbers
    mum summaries [list|show|refresh|links]   the weekly overview narratives
    mum publish [file] --title "…"            render Markdown → LaTeX-styled HTML in a secret gist + share link
    mum skills [list|print|status|install|uninstall]   the Agent Skills (Claude, Codex, Antigravity, …)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor

from . import client, config, context, corpus, delta, summaries


def _csv(v):
    return [x.strip() for x in v.split(",") if x.strip()] if v else None


def _age_h(epoch) -> float:
    return (time.time() - int(epoch or 0)) / 3600


# ---- auth -------------------------------------------------------------------

def _auth_help(e: client.AuthError, *, open_browser: bool = False) -> None:
    """Explain an authorization failure, and open the sign-in page only if asked to.

    Two situations, and the fix differs entirely: no token was found (local, immediate) or
    a token was refused (upstream, needs a browser and someone else's approval). Printing
    one generic "not authorized" for both used to send people to re-check a token that was
    fine, so this splits them and quotes the server's own reason for the second.

    It deliberately does not prompt. `mum refresh` is mostly run by an agent on a user's
    behalf rather than by a person at a terminal, so a TTY question would hang a caller
    that cannot answer it, and launching a browser unasked is worse — it puts a window in
    front of someone who never requested one, possibly on a machine they are not sitting
    at. Instead this states the situation and hands the agent an explicit next step to put
    to the user, leaving the decision with the person whose browser it is.
    """
    url = config.authorize_url()
    if e.status is None:                    # nothing was sent — there was no token to send
        print("  No API token found. Provide one, then re-run:", file=sys.stderr)
        print("      gh auth login                     (mum reads `gh auth token`)",
              file=sys.stderr)
        print("      export MARINMIRROR_TOKEN=<token>  (or write ~/.config/marin/token)",
              file=sys.stderr)
        return
    print("  Your token was rejected — it is not authorized for this corpus.",
          file=sys.stderr)
    if e.detail:
        print(f"      server: {e.detail}", file=sys.stderr)
    print("  Authorization is a one-time browser step:", file=sys.stderr)
    print(f"      1. open {url}", file=sys.stderr)
    print("      2. sign in and submit an access request", file=sys.stderr)
    print("      3. once it is approved, re-run `mum refresh`", file=sys.stderr)
    if open_browser:
        print(f"  opening {url} …", file=sys.stderr)
        try:
            webbrowser.open(url)
        except Exception as exc:            # noqa: BLE001 — headless box, no browser, etc.
            print(f"  could not open a browser ({exc}) — visit {url} manually",
                  file=sys.stderr)
        return
    print("  AGENT: do not open this yourself. Tell the user the above, and offer to run "
          "`mum refresh --open`, which opens that page for them.", file=sys.stderr)


# ---- status / refresh -------------------------------------------------------

def cmd_status(a):
    if corpus.exists():
        m = corpus.meta()
        ah = _age_h(m.get("built_at_epoch"))
        if ah <= config.STALE_HOURS:
            note = ""                                   # fresh — use as-is
        elif ah <= config.MAX_AGE_HOURS:
            note = f" (STALE — built {ah / 24:.1f}d ago; refresh optional, ASK before pulling)"
        else:
            note = (f" (STALE — built {ah / 24:.1f}d ago, past {config.MAX_AGE_HOURS / 24:.0f}d max; "
                    "run `mum refresh`)")
        print(f"corpus:    {m.get('chunks', '?')} chunks, built {ah:.0f}h ago{note}")
        sp = corpus.spaces(m)
        print("└ vectors: " + ", ".join(
            f"{n} {s.get('dim')}d ({s.get('model')})" for n, s in sorted(sp.items())))
    else:
        print("corpus:    not downloaded — run `mum refresh`")
    periods = summaries.list_periods()
    print(f"summaries: {len(periods)} weeks" + (f", latest {periods[0]}" if periods else " — run `mum refresh`"))
    try:
        sm = client.manifest()
        print(f"server:    built {_age_h(sm['built_at_epoch']):.0f}h ago, "
              f"{sm['corpus_index']['bytes'] // 1048576} MB")
        _print_source_health(sm.get("sources") or {})
        _check_embed_spaces(sm)
    except client.AuthError as e:
        print(f"server:    {e}", file=sys.stderr)
        _auth_help(e, open_browser=getattr(a, "open", False))
    except client.ClientError as e:
        print(f"server:    {e}", file=sys.stderr)


def _check_embed_spaces(sm: dict) -> None:
    """Warn if the server's index needs an encoder this client cannot load.

    Model identity is read off the corpus at query time (``corpus.spaces``), so a
    server-side model change can never silently mis-score here — but it CAN leave this
    client unable to score a space at all, which shows up as quietly worse recall. Saying
    so at refresh/status time surfaces it while the user is already thinking about the
    corpus, rather than mid-question.
    """
    advertised = sm.get("embed_spaces") or {}
    if not advertised:
        return
    try:
        from fastembed import TextEmbedding
        supported = {m["model"] for m in TextEmbedding.list_supported_models()}
    except Exception:                            # noqa: BLE001 — advisory check only
        return
    missing = sorted((n, (s or {}).get("model")) for n, s in advertised.items()
                     if (s or {}).get("model") and s["model"] not in supported)
    if not missing:
        return
    print("  ⚠ this corpus uses embedding model(s) your fastembed cannot load:",
          file=sys.stderr)
    for name, model in missing:
        print(f"      space {name}: {model}", file=sys.stderr)
    print("    Those spaces are skipped — keyword search still works, semantic search "
          f"for them does not. Fix: {corpus.install_hint()}", file=sys.stderr)


def _flag_missing_encoders(source=None, *, exclude_source=None, primary=False) -> bool:
    """Flag any vector space the *local* corpus needs but this client cannot encode for.

    Returns True if something is missing. ``primary`` means the caller explicitly asked
    for those spaces (e.g. ``--source code``): a missing encoder then means the search
    they asked for cannot run, so the caller should refuse rather than hand back
    keyword-only hits that look semantic. Incidental spaces (the code lanes riding along
    an unfiltered prose search) warn and let the rest proceed.
    """
    missing = corpus.unavailable_spaces(source=source, exclude_source=exclude_source)
    if not missing:
        return False
    label = ", ".join(f"{n} ({m})" for n, m in missing)
    print(f"  ⚠ semantic search needs an embedding model this client cannot load: {label}",
          file=sys.stderr)
    print(f"    Fix: {corpus.install_hint()}", file=sys.stderr)
    if primary:
        print("    Refusing to return keyword-only results for an explicit semantic "
              "request — rerun with --fts-only to force keyword search.", file=sys.stderr)
    return True


def _print_source_health(sources: dict) -> None:
    """Surface any source whose last sync failed, and how long it has been failing.

    Nothing on the client ever read per-source state, so a dead source was invisible
    here: the GitHub pull broke on 2026-07-05 when marin-explorer switched to OAuth, and
    for two weeks `mum status` reported a healthy corpus while every issue/PR answer came
    from a frozen snapshot. The corpus can be fresh and a source can still be dead — those
    are different facts and status has to show both.
    """
    import time as _time

    broken = [(name, s) for name, s in sorted(sources.items()) if (s or {}).get("error")]
    if not broken:
        return
    print(f"  ⚠ {len(broken)} source(s) FAILING — corpus is serving stale data for these:",
          file=sys.stderr)
    for name, s in broken:
        last_ok = s.get("last_ok_at")
        age = (f", last OK {(_time.time() - last_ok) / 86400:.1f}d ago"
               if last_ok else ", no successful sync on record")
        print(f"      {name}: {str(s.get('error'))[:80]}{age}", file=sys.stderr)


def _fmt_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1048576:
        return f"{n / 1024:.0f} KB"
    return f"{n / 1048576:.1f} MB"


def _local_meta() -> dict:
    if not corpus.exists():
        return {}
    try:
        return corpus.meta()
    except Exception:
        return {}


def _try_incremental_refresh(sm: dict, local_meta: dict) -> dict | None:
    """Attempt an incremental delta refresh.

    Returns ``{from_rev, to_rev, upserts, deletes, chunks, bytes}`` on success, or ``None``
    when incremental sync is not applicable or fell back (in which case the caller should
    do a full download). Raises ``AuthError`` / network ``ClientError`` directly.
    """
    di = sm.get("delta")
    if not isinstance(di, dict) or di.get("format") != delta.DELTA_FORMAT:
        return None
    s_gen = di.get("generation")
    s_rev = di.get("rev")
    min_rev = di.get("min_rev", 1)
    endpoint = di.get("endpoint") or "/corpus-delta"
    if not s_gen or not isinstance(s_rev, int):
        return None

    l_gen = local_meta.get("generation")
    try:
        l_rev = int(local_meta["rev"]) if "rev" in local_meta else None
    except (TypeError, ValueError):
        l_rev = None

    if l_gen != s_gen or l_rev is None or l_rev < min_rev or l_rev >= s_rev:
        return None

    tmp = config.CORPUS.with_suffix(".delta.tmp")
    try:
        nbytes = client.download_delta(s_gen, l_rev, tmp, endpoint=endpoint)
        res = delta.apply_delta(
            config.CORPUS, tmp, expected_gen=s_gen, expected_from_rev=l_rev
        )
        res["bytes"] = nbytes
        return res
    except (client.DeltaUnavailable, delta.DeltaError) as e:
        print(f"corpus:    incremental unavailable ({e}) — downloading full corpus",
              file=sys.stderr)
        return None
    finally:
        tmp.unlink(missing_ok=True)


def cmd_refresh(a):
    # 1. corpus (manifest-gated; incremental delta when eligible, full download otherwise)
    try:
        sm = client.manifest()
        _check_embed_spaces(sm)
        want = sm["corpus_index"]["sha256"]
        have = None
        if config.CORPUS_MANIFEST.exists():
            try:
                have = json.loads(config.CORPUS_MANIFEST.read_text())["corpus_index"]["sha256"]
            except Exception:
                have = None

        local_meta = _local_meta()
        di = sm.get("delta") if isinstance(sm.get("delta"), dict) else None
        same_rev = (
            di is not None
            and di.get("generation") is not None
            and di.get("rev") is not None
            and local_meta.get("generation") == di.get("generation")
            and str(local_meta.get("rev")) == str(di.get("rev"))
        )
        if not a.force and corpus.exists() and (same_rev or want == have):
            if want != have:
                config.CORPUS_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
                config.CORPUS_MANIFEST.write_text(json.dumps(sm))
            print("corpus:    already current")
        else:
            inc = None if (a.force or not corpus.exists()) else _try_incremental_refresh(sm, local_meta)
            if inc is not None:
                config.CORPUS_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
                config.CORPUS_MANIFEST.write_text(json.dumps(sm))
                print(
                    f"corpus:    updated incrementally "
                    f"(rev {inc['from_rev']}→{inc['to_rev']}: "
                    f"+{inc['upserts']}/-{inc['deletes']} chunks, {_fmt_bytes(inc['bytes'])}) "
                    f"→ {inc['chunks']} chunks"
                )
            else:
                client.download_corpus(expected_sha=want)
                config.CORPUS_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
                config.CORPUS_MANIFEST.write_text(json.dumps(sm))
                print(f"corpus:    updated → {corpus.meta().get('chunks', '?')} chunks")
    except client.AuthError as e:
        print(f"corpus:    SKIPPED — {e}", file=sys.stderr)
        _auth_help(e, open_browser=a.open)
    except client.ClientError as e:
        print(f"corpus:    SKIPPED — {e}", file=sys.stderr)
    # 2. weekly summaries (public, index-diff)
    try:
        summaries.refresh(force=a.force)
    except Exception as e:
        print(f"summaries: SKIPPED — {e}", file=sys.stderr)


# ---- search -----------------------------------------------------------------

def _require_corpus():
    if not corpus.exists():
        sys.exit("no local corpus — run `mum refresh` first.")


def _print_hits(hits):
    if not hits:
        print("(no results)")
        return
    for i, r in enumerate(hits, 1):
        who = f" · {r['author']}" if r.get("author") else ""
        print(f"{i}. [{r['source']}/{r['kind']}] {r['title']}  ({r['via']} · {r['date']}{who})")
        print(f"   {r['url']}")
        print(f"   {r['snippet']}\n")


def cmd_search(a):
    _require_corpus()
    src = _csv(a.source)
    # An explicit --source whose encoder is missing must not silently degrade to keyword
    # hits dressed as semantic results. (--fts-only is the explicit keyword opt-out.)
    if src and not a.fts_only and _flag_missing_encoders(src, primary=True):
        sys.exit(3)
    kw = dict(kind=_csv(a.kind), since=a.since, until=a.until, fts_only=a.fts_only,
              vec_text=getattr(a, "vec_text", None))
    hits = corpus.search(a.query, k=a.k, source=src, **kw)

    # The code lanes run alongside every unfiltered search rather than competing with it.
    # An explicit --source already says what the caller wants, so don't second-guess it.
    code = branches = logbooks = blog = []
    lanes = src is None and not a.no_code
    if lanes and not a.fts_only and _flag_missing_encoders(corpus.code_sources()):
        # Can't encode code: say so loudly and drop the lanes, rather than returning
        # keyword hits that read as a full semantic code search.
        lanes = False
    if lanes:
        code = corpus.search_code(a.query, k=a.code_k, branches=False, **kw)
        branches = corpus.search_code(a.query, k=a.branch_k, branches=True, **kw)
    # The logbooks lane needs only the prose encoder, so it survives a missing code one.
    lb_lane = src is None and not a.no_logbooks
    if lb_lane:
        logbooks = corpus.search_logbooks(a.query, k=a.logbook_k, **kw)
    # Likewise the blog lane; skipped on a corpus built before the source existed.
    blog_lane = src is None and not a.no_blog and corpus.has_source("blog")
    if blog_lane:
        blog = corpus.search_blog(a.query, k=a.blog_k, **kw)

    if a.json:
        if lanes or lb_lane or blog_lane:
            out = {"hits": hits}
            if blog_lane:
                out["blog"] = blog
            if lb_lane:
                out["logbooks"] = logbooks
            if lanes:
                out.update(code=code, branches=branches)
            print(json.dumps(out, indent=2))
        else:
            print(json.dumps(hits, indent=2))
        return
    _print_hits(hits)
    if blog_lane:
        # What the team published on the subject. Capped per post: a survey of which
        # posts cover it, each a snapshot as of its date.
        print(f"--- blog · published account ({len(blog)}) "
              f"{'—' if blog else '— nothing relevant found'} ---\n")
        if blog:
            _print_hits(blog)
    if lb_lane:
        # The research record: what an experiment tried and found. Capped per task, so
        # this is a survey of which tasks touch the subject, not one task in depth.
        print(f"--- logbooks · research record ({len(logbooks)}) "
              f"{'—' if logbooks else '— nothing relevant found'} ---\n")
        if logbooks:
            _print_hits(logbooks)
    if lanes:
        # Two lanes, not one: main is how it works, a branch is what someone is trying.
        # Cite accordingly — a branch symbol is not evidence of current behavior.
        print(f"--- code · main ({len(code)}) "
              f"{'—' if code else '— nothing relevant found'} ---\n")
        if code:
            _print_hits(code)
        print(f"--- code · in-flight branches ({len(branches)}) "
              f"{'—' if branches else '— nothing relevant found'} ---\n")
        if branches:
            _print_hits(branches)


def cmd_search_multi(a):
    _require_corpus()
    _src = _csv(a.source)
    if _src and not a.fts_only and _flag_missing_encoders(_src, primary=True):
        sys.exit(3)
    if not a.fts_only:
        # Warm only the encoders this fan-out will actually use: an unfiltered
        # search-multi is prose-only now, so it must not pay to load the code model.
        corpus.warm(source=_src,
                    exclude_source=None if _src else corpus.code_sources())
    # Unfiltered, this fan-out is the main lane only: no code, no logbooks, no blog. Give
    # a logbooks or blog facet its own query with --source.
    kw = dict(k=a.k, source=_csv(a.source), kind=_csv(a.kind), fts_only=a.fts_only)
    with ThreadPoolExecutor(max_workers=min(8, len(a.queries))) as ex:
        results = list(ex.map(lambda q: corpus.search(q, **kw), a.queries))
    # merge: dedupe by url, keep best score, record which sub-queries surfaced it
    merged: dict[str, dict] = {}
    for q, hits in zip(a.queries, results):
        for h in hits:
            cur = merged.get(h["url"])
            if cur is None:
                h = {**h, "queries": [q]}
                merged[h["url"]] = h
            else:
                cur["queries"].append(q)
                cur["score"] = max(cur["score"], h["score"])
    out = sorted(merged.values(), key=lambda h: -h["score"])[:a.total]
    print(json.dumps(out, indent=2)) if a.json else _print_hits(out)


def cmd_show(a):
    _require_corpus()
    res = context.show(a.target, window=a.window)
    if not res:
        sys.exit(f"not found in corpus: {a.target}")
    if a.json:
        print(json.dumps(res, indent=2))
        return
    foc = res["focal"]["url"]
    print(f"# {res['kind']} context around {foc}\n")
    last = None
    for c in res["context"]:
        mark = "▶" if c["url"] == foc else " "
        when = (c["date"] or "")[:16].replace("T", " ")
        who = c.get("author") or ""
        body = (c["text"] or "").strip().replace("\n", " ")
        # A notebook entry has no author; its heading is what tells entries apart, so
        # print it once, above the entry's parts.
        # A blog section has an author (the byline), the same on every row.
        headed = res["kind"] == "blog" or (res["kind"] == "logbooks" and not who)
        if headed and c["url"] != last:
            print(f"{mark} ## {c.get('title') or ''}\n{mark}    {c['url']}")
        last = c["url"]
        print(f"{mark} [{when}] {who}: {body[:300]}")


def cmd_context(a):
    """One-shot bulk context: search (one or more queries, optional HyDE) → expand the top
    hits to FULL threads → optionally follow one hop of #refs → dedupe → pack. All in a single
    process, so 'bring 100k in' costs sqlite reads (~ms each) not N cold subprocesses."""
    _require_corpus()
    import re as _re
    vt = getattr(a, "vec_text", None)
    merged = {}
    for q in a.query:
        for h in corpus.search(q, k=a.k, source=_csv(a.source), kind=_csv(a.kind),
                               since=a.since, until=a.until, vec_text=vt):
            cur = merged.get(h["url"])
            if cur is None or h["score"] > cur["score"]:
                merged[h["url"]] = h
    ranked = sorted(merged.values(), key=lambda h: -h["score"])

    shown, blocks, stats = set(), [], {"chars": 0}

    def add(target):
        res = context.show(target, window=a.window)
        if not res:
            return []
        foc = res["focal"]
        # base_ref so parts of one split body collapse to a single thread block
        key = (foc["source"], context.base_ref(foc.get("parent") or foc.get("ref")))
        logbook = foc["source"] == "logbooks"
        blog = foc["source"] == "blog"
        if blog or (logbook and foc["kind"] not in ("issue", "comment")):
            # Every entry of a notebook shares one parent, the task issue, and every
            # section of a post shares its slug. Keyed on that, the first one shown
            # would shut out all the others.
            key = (foc["source"], foc["url"])
        if key in shown:
            return []
        shown.add(key)
        lines = [f"=== {foc.get('title') or foc['source']}  ({foc['url']}) ==="]
        refs = []
        ctx_chunks = res["context"][-a.tail:] if getattr(a, "tail", 0) else res["context"]
        last = foc["url"]
        for c in ctx_chunks:
            t = (c.get("text") or "").strip()
            if not t:
                continue
            if c["url"] != last and (blog or (logbook and not c.get("author"))):
                # a neighbouring notebook entry: say which, so it can be cited by itself
                lines.append(f"--- {c.get('title') or ''}  ({c['url']}) ---")
            last = c["url"]
            lines.append(f"[{(c.get('date') or '')[:10]} {c.get('author') or ''}] {t}")
            if logbook:
                # In a logbook a bare #49 is a logbooks issue; marin's are written marin#11120.
                for repo, n in _re.findall(r"(marin)?#(\d{1,6})\b", t):
                    refs.append(n if repo else f"logbooks#{n}")
            else:
                refs += _re.findall(r"#(\d{3,6})\b", t)
        block = "\n".join(lines)[: a.per_thread_chars]
        blocks.append(block)
        stats["chars"] += len(block)
        return refs

    followups = []
    for h in ranked[: a.expand]:
        if stats["chars"] >= a.max_chars:
            break
        followups += add(h["url"])
    if a.follow_links:
        for r in dict.fromkeys(followups):          # unique, order-preserving
            if stats["chars"] >= a.max_chars:
                break
            add(r)                                    # context.show accepts a bare ref

    out = "\n\n".join(blocks)[: a.max_chars]
    if getattr(a, "toc", False):
        idx = "\n".join(b.split("\n", 1)[0] for b in blocks)
        out = f"THREAD INDEX ({len(blocks)} threads):\n{idx}\n\n=====\n\n" + out
    if a.json:
        print(json.dumps({"queries": a.query, "threads": len(blocks),
                          "chars": len(out), "approx_tokens": len(out) // 4,
                          "context": out}, indent=2))
    else:
        print(out)
    print(f"--- mum context: {len(blocks)} threads, {len(out)} chars "
          f"(~{len(out)//4} tokens) ---", file=sys.stderr)


def cmd_run(a):
    target = a.run
    import re as _re
    m = _re.search(r"/([^/]+)/runs/([^/?#]+)", target)
    if m:
        project, run = m.group(1), m.group(2)
    elif "/" in target:
        project, run = target.split("/", 1)
    else:
        sys.exit("usage: mum run <project>/<run>  (or a wandb.ai run URL)")
    try:
        d = client.wandb_config(project, run)
    except client.AuthError as e:
        print(str(e), file=sys.stderr)
        _auth_help(e)
        sys.exit(1)
    except client.ClientError as e:
        sys.exit(str(e))
    if a.json:
        print(json.dumps(d, indent=2))
        return
    summ = d.get("summary") or {}
    print(f"{d.get('name')}  [{d.get('project')}]  state={d.get('state')}")
    print(f"  url: {d.get('url')}")
    finals = {k: summ[k] for k in (
        "train/loss", "loss", "eval/bpb", "eval/loss", "effective_estimated_mfu",
        "throughput/total_tokens", "parameter_count", "_step", "_runtime")
        if isinstance(summ.get(k), (int, float))}
    if finals:
        print("  final numbers:")
        for k, v in finals.items():
            print(f"    {k} = {v}")


# ---- summaries --------------------------------------------------------------

def cmd_summaries(a):
    sub = a.sub or "list"
    if sub == "refresh":
        summaries.refresh(force=a.force)
    elif sub == "list":
        periods = summaries.list_periods()
        if not periods:
            print("no summaries — run `mum summaries refresh` (or `mum refresh`)")
        for p in periods:
            print(f"  {p}  {config.MWS_URL}/summaries/summary-{p}.html")
    elif sub == "show":
        period = _resolve_period(a.period)
        txt = summaries.read_text(period) if period else None
        if not txt:
            sys.exit("summary not found — `mum summaries list`")
        print(txt)
    elif sub == "links":
        period = _resolve_period(a.period)
        for u in summaries.links(period) if period else []:
            print(u)


def _resolve_period(period):
    periods = summaries.list_periods()
    if not periods:
        return None
    if not period or period == "latest":
        return periods[0]
    return next((p for p in periods if p.startswith(period) or period in p), None)


# ---- skills -----------------------------------------------------------------

def cmd_skills(a):
    from . import skills_pkg
    skills_pkg.dispatch(a)


# ---- publish ----------------------------------------------------------------

def cmd_publish(a):
    from . import publish
    publish.cmd_publish(a)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mum", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("status")
    p.add_argument("--open", action="store_true",
                   help="if the token is unauthorized, open the sign-in page in a browser")
    p.set_defaults(fn=cmd_status)

    p = sub.add_parser("refresh"); p.add_argument("--force", action="store_true")
    p.add_argument("--open", action="store_true",
                   help="if the token is unauthorized, open the sign-in page in a browser")
    p.set_defaults(fn=cmd_refresh)

    # k=50: gold-citation recall on the eval harness runs 32% @10 -> 45% @20 -> 58% @50,
    # and raising k is close to free because the vector leg already scores every chunk
    # regardless — a larger k only lengthens the ranked list it returns.
    K_DEFAULT = 50

    def add_search_flags(p):
        p.add_argument("-k", type=int, default=K_DEFAULT)
        p.add_argument("--source"); p.add_argument("--kind")
        p.add_argument("--since"); p.add_argument("--until")
        p.add_argument("--fts-only", action="store_true")
        p.add_argument("--vec-text", action="append", metavar="DOC", dest="vec_text",
                       help="HyDE: hypothetical-answer doc to drive the vector leg; "
                            "repeat for N-doc averaging. FTS leg still uses the literal query.")
        p.add_argument("--json", action="store_true")
        # The code lane is separate, not fused: code never competes for the prose slots,
        # so asking for it costs those results nothing.
        p.add_argument("--code-k", type=int, default=25,
                       help="hits in the code·main lane (default 25)")
        p.add_argument("--branch-k", type=int, default=10,
                       help="hits in the code·in-flight-branches lane (default 10)")
        p.add_argument("--no-code", action="store_true",
                       help="skip both code lanes entirely")
        # Same bargain for the research record: its own lane, at most 3 hits a task.
        p.add_argument("--logbook-k", type=int, default=10,
                       help="hits in the logbooks lane (default 10)")
        p.add_argument("--no-logbooks", action="store_true",
                       help="skip the logbooks lane")
        # And for the published account: at most 2 sections a post.
        p.add_argument("--blog-k", type=int, default=5,
                       help="hits in the blog lane (default 5)")
        p.add_argument("--no-blog", action="store_true",
                       help="skip the blog lane")

    p = sub.add_parser("search"); p.add_argument("query"); add_search_flags(p)
    p.set_defaults(fn=cmd_search)

    p = sub.add_parser("search-multi"); p.add_argument("queries", nargs="+")
    # --total is the cap on the MERGED set, so it has to scale with k or the fan-out
    # retrieves 50 per query and then throws away all but 20 of the union.
    p.add_argument("-k", type=int, default=K_DEFAULT, help="candidates per query")
    p.add_argument("--total", type=int, default=60, help="cap on the merged, deduped set")
    p.add_argument("--source"); p.add_argument("--kind")
    p.add_argument("--fts-only", action="store_true"); p.add_argument("--json", action="store_true")
    p.add_argument("--since"); p.add_argument("--until")
    p.set_defaults(fn=cmd_search_multi)

    p = sub.add_parser("show"); p.add_argument("target")
    p.add_argument("--window", type=int, default=context.WINDOW)
    p.add_argument("--json", action="store_true"); p.set_defaults(fn=cmd_show)

    p = sub.add_parser("context", help="one-shot bulk: search + expand top hits to full "
                                       "threads + follow #refs; pack a big cited context blob")
    p.add_argument("query", nargs="+")
    p.add_argument("-k", type=int, default=20, help="candidates per query")
    p.add_argument("--expand", type=int, default=12, help="how many top hits to expand to full threads")
    p.add_argument("--follow-links", type=int, default=0, help="hops of #ref chasing (0 or 1)")
    p.add_argument("--per-thread-chars", type=int, default=12000, help="cap per thread (breadth)")
    p.add_argument("--tail", type=int, default=0, help="keep only the last N chunks per thread (close-out)")
    p.add_argument("--toc", action="store_true", help="prepend a thread index (attention anchor)")
    p.add_argument("--max-chars", type=int, default=400000)
    p.add_argument("--window", type=int, default=context.WINDOW)
    p.add_argument("--source"); p.add_argument("--kind")
    p.add_argument("--since"); p.add_argument("--until")
    p.add_argument("--vec-text", action="append", dest="vec_text")
    p.add_argument("--json", action="store_true"); p.set_defaults(fn=cmd_context)

    p = sub.add_parser("run"); p.add_argument("run"); p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("summaries")
    p.add_argument("sub", nargs="?", choices=["list", "show", "refresh", "links"])
    p.add_argument("period", nargs="?"); p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_summaries)

    p = sub.add_parser("publish", help="render Markdown research → LaTeX-styled HTML in a "
                                       "secret gist; print a shareable htmlpreview link")
    p.add_argument("file", nargs="?", help="Markdown file (default: read stdin)")
    p.add_argument("--title", help="document title (default: leading # H1, else 'Research report')")
    p.add_argument("--author", help="author line (default: your gh login)")
    p.add_argument("--description", help="gist description (default: the title)")
    p.add_argument("--filename", help="HTML filename in the gist (default: slug of title)")
    p.add_argument("--public", action="store_true", help="public gist (default: secret/unlisted)")
    p.add_argument("--update", metavar="GIST",
                   help="republish into an existing gist (id or URL) so its links keep working")
    p.add_argument("--query", help="research question shown in a prompt box at the top")
    p.add_argument("--corpus-time", help="corpus build timestamp (UTC) for provenance footer")
    p.add_argument("--no-date", action="store_true", help="omit today's date from the header")
    p.add_argument("--open", action="store_true", help="open the preview link in a browser")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_publish)

    p = sub.add_parser("skills", help="manage bundled Agent Skills (Claude, Codex, Antigravity, …)")
    p.set_defaults(fn=cmd_skills, skills_sub="list")
    sp = p.add_subparsers(dest="skills_sub")

    sp_list = sp.add_parser("list", help="list bundled skills")
    sp_list.set_defaults(fn=cmd_skills)

    sp_print = sp.add_parser("print", help="print SKILL.md markdown (all or one skill)")
    sp_print.add_argument("name", nargs="?", help="single skill name to print")
    sp_print.set_defaults(fn=cmd_skills)

    def add_skill_target_flags(sp_cmd):
        sp_cmd.add_argument("dest", nargs="?",
                            help="custom destination directory, or a single target name (e.g. codex)")
        sp_cmd.add_argument("-t", "--target", action="append", dest="targets", metavar="TARGET",
                            help="harness target (repeatable or comma-separated; e.g. claude,codex,antigravity,agents)")
        sp_cmd.add_argument("--project", action="store_true",
                            help="operate on project-scoped skill directories (.agents/skills, .claude/skills, …)")
        sp_cmd.add_argument("--dir", dest="project_dir", metavar="DIR",
                            help="project root for --project (default: current working directory)")
        sp_cmd.add_argument("--skill", action="append", dest="skills", metavar="NAME",
                            help="only operate on specific bundled skill(s) (repeatable or comma-separated)")
        sp_cmd.add_argument("--dry-run", action="store_true",
                            help="preview destinations without modifying the filesystem")

    sp_install = sp.add_parser("install", help="install skills into detected or specified agent harnesses")
    add_skill_target_flags(sp_install)
    sp_install.add_argument("--link", action="store_true",
                            help="symlink instead of copying (handy for editable checkouts)")
    sp_install.set_defaults(fn=cmd_skills)

    sp_uninstall = sp.add_parser("uninstall", help="remove mumwelt skills from harnesses")
    add_skill_target_flags(sp_uninstall)
    sp_uninstall.set_defaults(fn=cmd_skills)

    sp_status = sp.add_parser("status", help="show supported harnesses, detection, and install state")
    sp_status.add_argument("--project", action="store_true",
                           help="inspect project-scoped skill directories instead of global ones")
    sp_status.add_argument("--dir", dest="project_dir", metavar="DIR",
                           help="project root for --project (default: current working directory)")
    sp_status.add_argument("--json", action="store_true")
    sp_status.set_defaults(fn=cmd_skills)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
