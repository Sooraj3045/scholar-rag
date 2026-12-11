from . import config

_client = None


def chat(messages, temperature=0.1, max_tokens=1500):
    global _client
    if _client is None:
        from openai import OpenAI
        local = "localhost" in config.LLM_BASE_URL or "127.0.0.1" in config.LLM_BASE_URL
        if not config.LLM_API_KEY and not local:
            raise RuntimeError("LLM_API_KEY is not set. copy .env.example to .env and fill it in.")
        _client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY or "ollama")
    resp = _client.chat.completions.create(
        model=config.LLM_MODEL, messages=messages,
        temperature=temperature, max_tokens=max_tokens,
    )
    return resp.choices[0].message.content.strip()
