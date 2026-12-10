"""Shared chat helper for the hosted-model experiments (OpenAI-compatible API).

Configure the endpoint through the environment:

- ``OPENAI_API_KEY``: bearer token for the API.
- ``OPENAI_BASE_URL``: base URL of an OpenAI-compatible API, e.g.
  ``https://api.openai.com/v1``.
- ``https_proxy`` (optional): standard proxy variable, honored if set.
"""
import json, os, re, time, urllib.request

KEY = os.environ.get("OPENAI_API_KEY", "")
BASE_URL = os.environ.get("OPENAI_BASE_URL", "")
PROXY = os.environ.get("https_proxy") or ""
# Some providers reject the default "Python-urllib/x.y" User-Agent; send an
# explicit neutral one.
UA = "ccg-ndd-experiments/1.0"
_op = urllib.request.build_opener(urllib.request.ProxyHandler({"http": PROXY, "https": PROXY}))

READER_SYS = ("You are a memory retrieval assistant. Answer questions based only on the provided "
              "conversation logs. Be concise and give the direct answer without preamble.")
READER_USR = "Memory records:\n\n{context}\n\nQuestion: {question}"
JUDGE_PROMPT = ("Question: {question}\nGold answer: {gold}\nCandidate answer: {answer}\n\n"
    "Does the candidate correctly answer the question? A candidate is CORRECT if it conveys the same "
    "factual content as the gold (different wording, fuller sentence, or minor extra context are fine). "
    "INCORRECT only if the candidate states wrong facts or is clearly off-topic.\n\nRespond with exactly: CORRECT or INCORRECT")


def _endpoint():
    if not BASE_URL:
        raise RuntimeError("OPENAI_BASE_URL is required (base URL of an OpenAI-compatible API)")
    return BASE_URL.rstrip("/") + "/chat/completions"


def chat(messages, model, temperature=0, json_mode=False, retries=8):
    payload = {"model": model, "messages": messages}
    if temperature is not None:
        payload["temperature"] = temperature
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    last = None
    for a in range(retries):
        try:
            req = urllib.request.Request(_endpoint(), data=json.dumps(payload).encode(),
                headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json",
                         "User-Agent": UA})
            with _op.open(req, timeout=240) as r:
                out = json.loads(r.read())["choices"][0]["message"]["content"] or ""
                if out.strip().lower().startswith("<html"):
                    raise RuntimeError("unexpected non-JSON response")
                return out
        except urllib.error.HTTPError as e:
            b = e.read().decode()[:200]; last = f"HTTP {e.code}:{b}"
            if e.code == 400 and "temperature" in b and "temperature" in payload:
                payload.pop("temperature", None); continue
            if e.code == 400 and "response_format" in b and "response_format" in payload:
                payload.pop("response_format", None); continue
            time.sleep(2 * (a + 1))
        except Exception as e:
            last = str(e)[:150]; time.sleep(2 * (a + 1))
    raise RuntimeError(f"{model} failed: {last}")


def fmt_ctx_ts(entries):
    s = sorted(entries, key=lambda e: (str(e.get("timestamp", "")), str(e.get("session_id", "")),
                                       int(e.get("round_id", 0) or 0), int(e.get("chunk_idx", 0) or 0)))
    return "\n\n".join(f"[{i}]{(' (' + str(e.get('timestamp','')) + ')') if e.get('timestamp') else ''} "
                       f"{str(e.get('text','')).strip()}" for i, e in enumerate(s, 1))


def fmt_ctx_date(entries):
    return "\n\n".join(f"[{i}]{(' (' + str(e.get('date','')) + ')') if e.get('date') else ''} "
                       f"{str(e.get('text','')).strip()}" for i, e in enumerate(entries, 1))


def judge_once(question, gold, answer, judge_model):
    p = JUDGE_PROMPT.replace("{question}", question).replace("{gold}", gold).replace("{answer}", answer)
    jv = chat([{"role": "user", "content": p}], judge_model)
    return set(re.findall(r"\b(CORRECT|INCORRECT)\b", jv.upper())) == {"CORRECT"}


def read_once(question, entries, reader_model, natural=True):
    ctx = fmt_ctx_ts(entries) if natural else fmt_ctx_date(entries)
    usr = READER_USR.replace("{context}", ctx).replace("{question}", question)
    return chat([{"role": "system", "content": READER_SYS}, {"role": "user", "content": usr}], reader_model)
