# SPDX-License-Identifier: MIT
"""llm-compact: reverse proxy in front of llama-cpp that compacts long chats automatically.

Everything is passed through to llama-cpp unchanged (web UI, /v1/*, streaming), except
POST /v1/chat/completions: when the conversation gets near the context size, the oldest
messages are summarized by the model itself and replaced by one summary in the system message
(like Claude's "compact conversation"). The summary is cached, so it is only redone when the
chat has grown by another ~30% of the context. Auth: the caller's Authorization header is reused.
"""
import hashlib, json, logging, os, time
from collections import OrderedDict

import httpx, uvicorn
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

UPSTREAM = os.environ.get("UPSTREAM", "http://llama-cpp:8080").rstrip("/")
CTX = int(os.environ.get("CTX_TOKENS", "65536"))
TRIGGER = int(CTX * float(os.environ.get("TRIGGER_FRAC", "0.75")))   # compact above this
KEEP = int(CTX * float(os.environ.get("KEEP_FRAC", "0.30")))         # newest messages kept verbatim
CPT = float(os.environ.get("CHARS_PER_TOKEN", "3.3"))                # conservative estimate
IMAGE_TOKENS = int(os.environ.get("IMAGE_TOKENS", "1500"))
SUMMARY_MAX = int(os.environ.get("SUMMARY_MAX_TOKENS", "2000"))
CACHE_FILE = os.environ.get("CACHE_FILE", "/data/summaries.json")
CACHE_MAX = 300

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("llm-compact")
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te",
       "trailers", "transfer-encoding", "upgrade", "host", "content-length"}
client = httpx.AsyncClient(timeout=httpx.Timeout(connect=10, read=None, write=60, pool=None))

# ---------- summary cache: prefix-hash -> {"summary", "n", "t"} ----------
cache: "OrderedDict[str, dict]" = OrderedDict()
try:
    with open(CACHE_FILE) as f:
        cache.update(json.load(f))
except (OSError, ValueError):
    pass

def save_cache():
    while len(cache) > CACHE_MAX:
        cache.popitem(last=False)
    try:
        tmp = CACHE_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(cache, f)
        os.replace(tmp, CACHE_FILE)
    except OSError as e:
        log.warning("cache not saved: %s", e)

def prefix_hashes(msgs):
    """hash of messages[:k] for k = 1..len"""
    h, out = hashlib.sha256(), []
    for m in msgs:
        h.update(json.dumps(m, sort_keys=True, ensure_ascii=False).encode())
        out.append(h.copy().hexdigest())
    return out

# ---------- token estimate ----------
def text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict):
                if p.get("type") == "text":
                    parts.append(p.get("text", ""))
                elif p.get("type") in ("image_url", "input_image", "image"):
                    parts.append("[image]")
                elif p.get("type") in ("input_audio", "audio"):
                    parts.append("[audio]")
        return "\n".join(parts)
    return "" if content is None else str(content)

def est(m):
    c = m.get("content")
    n = len(text_of(c)) + len(m.get("reasoning_content") or "") + len(json.dumps(m.get("tool_calls") or ""))
    imgs = sum(1 for p in c if isinstance(p, dict) and p.get("type") in ("image_url", "input_image", "image")) \
        if isinstance(c, list) else 0
    return int(n / CPT) + imgs * IMAGE_TOKENS + 8

# ---------- compaction ----------
SUMMARY_PROMPT = (
    "You compress a chat so it can continue with less context. Write a summary of the conversation "
    "below that keeps everything needed to continue it: the user's goals and preferences, decisions made, "
    "facts, names, numbers, file names and paths, commands, errors, and any code that is still relevant "
    "(verbatim if short). Note open questions and what was being worked on last. Write in the same language "
    "as the conversation. Be dense, no preamble, at most about 900 words.")

def transcript(msgs, prev_summary):
    lines = []
    if prev_summary:
        lines.append("SUMMARY OF EVEN EARLIER PART:\n" + prev_summary + "\n")
    for m in msgs:
        role = m.get("role", "?").upper()
        t = text_of(m.get("content"))
        if m.get("tool_calls"):
            t += "\n[tool calls: " + json.dumps(m["tool_calls"], ensure_ascii=False)[:2000] + "]"
        lines.append(f"{role}: {t}")
    return "\n\n".join(lines)

async def summarize(model, msgs, prev_summary, headers):
    body = {"model": model, "stream": False, "max_tokens": SUMMARY_MAX, "temperature": 0.3,
            "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
            "messages": [{"role": "system", "content": SUMMARY_PROMPT},
                         {"role": "user", "content": transcript(msgs, prev_summary)}]}
    r = await client.post(UPSTREAM + "/v1/chat/completions", json=body, headers=headers)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()

async def compact(req, headers):
    msgs = req.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 4:
        return req
    total = sum(est(m) for m in msgs)
    if total <= TRIGGER:
        return req
    s = 0                                   # leading system messages stay as they are
    while s < len(msgs) and msgs[s].get("role") in ("system", "developer"):
        s += 1
    sys_msgs, conv = msgs[:s], msgs[s:]
    hashes = prefix_hashes(conv)
    sys_tokens = sum(est(m) for m in sys_msgs)

    # newest cached summary that covers a prefix of this conversation
    k, prev = 0, None
    for i in range(len(conv) - 1, 0, -1):
        c = cache.get(hashes[i - 1])
        if c:
            k, prev = i, c["summary"]
            break
    if prev is not None:
        used = sys_tokens + int(len(prev) / CPT) + sum(est(m) for m in conv[k:])
        if used <= TRIGGER:
            cache.move_to_end(hashes[k - 1])
            log.info("reusing summary of %d msgs (~%d -> ~%d tokens)", k, total, used)
            return build(req, sys_msgs, prev, conv[k:])

    # new cut: keep the newest messages up to KEEP tokens, start the kept part at a user message
    cut, kept = len(conv), 0
    while cut > 0 and kept + est(conv[cut - 1]) <= KEEP:
        cut -= 1
        kept += est(conv[cut])
    cut = min(cut, len(conv) - 1)           # always keep the last message
    while cut < len(conv) - 1 and conv[cut].get("role") != "user":
        cut += 1
    if cut <= k:
        log.warning("cannot compact further (newest messages alone ~%d tokens)", kept)
        return req
    t0 = time.time()
    summary = await summarize(req.get("model", ""), conv[k:cut], prev, headers)
    cache[hashes[cut - 1]] = {"summary": summary, "n": cut, "t": int(time.time())}
    save_cache()
    new = sys_tokens + int(len(summary) / CPT) + sum(est(m) for m in conv[cut:])
    log.info("compacted %d msgs into a summary in %.0fs (~%d -> ~%d tokens)", cut, time.time() - t0, total, new)
    return build(req, sys_msgs, summary, conv[cut:])

def build(req, sys_msgs, summary, rest):
    note = ("[Earlier part of this conversation, compacted automatically because it got too long]\n" + summary)
    if sys_msgs and isinstance(sys_msgs[0].get("content"), str):
        first = dict(sys_msgs[0], content=sys_msgs[0]["content"] + "\n\n" + note)
        sys_new = [first] + sys_msgs[1:]
    else:
        sys_new = [{"role": "system", "content": note}] + sys_msgs
    return dict(req, messages=sys_new + rest)

# ---------- proxy ----------
async def proxy(request: Request):
    path = request.url.path
    url = UPSTREAM + path + ("?" + request.url.query if request.url.query else "")
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
    body = await request.body()
    if request.method == "POST" and path.rstrip("/") in ("/v1/chat/completions", "/chat/completions"):
        try:
            req = json.loads(body)
            new = await compact(req, {k: v for k, v in headers.items() if k.lower() == "authorization"})
            if new is not req:
                body = json.dumps(new, ensure_ascii=False).encode()
                headers["x-llm-compacted"] = "1"
        except Exception as e:              # never block the request because of compaction
            log.warning("compaction skipped: %r", e)
    up = client.build_request(request.method, url, headers=headers, content=body)
    r = await client.send(up, stream=True)
    out = {k: v for k, v in r.headers.items() if k.lower() not in HOP}
    return StreamingResponse(r.aiter_raw(), status_code=r.status_code, headers=out,
                             background=BackgroundTask(r.aclose))

async def health(_):
    return JSONResponse({"ok": True, "upstream": UPSTREAM, "ctx": CTX, "trigger": TRIGGER, "keep": KEEP,
                         "cached_summaries": len(cache)})

app = Starlette(routes=[Route("/compact-health", health),
                        Route("/{path:path}", proxy, methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])])

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080, proxy_headers=False, log_level="warning")
