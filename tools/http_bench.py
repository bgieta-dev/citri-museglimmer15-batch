import concurrent.futures as cf
import json
import sys
import time
import urllib.request

URL = "http://127.0.0.1:8090/v1/chat/completions"


def post(content, max_tokens, seed):
    body = {
        "model": "x",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "seed": seed,
    }
    request = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(request, timeout=900))


def short_prompt(i):
    topic = ["TCP congestion control", "B-tree indexes", "garbage collection", "TLS handshakes"][i % 4]
    return f"Session {i}: write a detailed technical explanation of {topic}, with a Python example."


def long_prompt(i):
    code = "".join(f"def handler_{i}_{n}(request): return request.get('field_{n}', {n * i})\n" for n in range(900))
    return code + f"\nRewrite the first 40 handlers of module {i} as methods of one class, with docstrings."


def measure(label, prompts, first_seed):
    start = time.monotonic()
    with cf.ThreadPoolExecutor(len(prompts)) as pool:
        out = list(pool.map(lambda p: post(p[1], 700, first_seed + p[0]), enumerate(prompts)))
    wall = time.monotonic() - start
    tokens = sum(r["usage"]["completion_tokens"] for r in out)
    prompt_tokens = out[0]["usage"]["prompt_tokens"]
    print(f"RESULT {label} tokens={tokens} wall={wall:.1f} tps={tokens / wall:.1f} prompt={prompt_tokens}", flush=True)


name = sys.argv[1]
post("Say hi.", 20, 0)
for width in (1, 2, 4):
    for rep in range(2):
        base = width * 10 + rep * width
        measure(f"{name} short w{width} r{rep}", [short_prompt(base + k) for k in range(width)], base)
for width in (1, 4):
    prompts = [long_prompt(width * 100 + k) for k in range(width)]
    for k, prompt in enumerate(prompts):
        start = time.monotonic()
        usage = post(prompt, 1, k)["usage"]
        print(f"PREFILL {name} tokens={usage['prompt_tokens']} seconds={time.monotonic() - start:.1f}", flush=True)
    measure(f"{name} long w{width} r0", prompts, width * 100)
