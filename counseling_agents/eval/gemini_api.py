import asyncio
import random

from openai import AsyncOpenAI

async def get_completion_async(
    client: AsyncOpenAI,
    model_name: str,
    prompt,
    max_retry: int,
    temperature: float,
    top_p: float,
    max_completion_tokens: int,
    semaphore: asyncio.Semaphore,
):
    async with semaphore:
        backoff = 1.5
        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]

        for attempt in range(1, max_retry + 1):
            try:
                resp = await client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_completion_tokens,
                )
                return resp.choices[0].message.content or ""
            except Exception as e:
                if attempt == max_retry:
                    print(f"[{model_name}] Error on attempt {attempt}: {e}")
                    return None
                print(f"[{model_name}] Retry {attempt}/{max_retry}, error: {e}")
                await asyncio.sleep(backoff * (2 ** (attempt - 1)) + random.random())

        return None


async def call_with_index(index: int, **kwargs):
    try:
        result = await get_completion_async(**kwargs)
        return index, result
    except Exception:
        return index, None


async def api_call_async(
        model_name: str,
        user_prompt_list,
        api_list: list,
        base_url_list: list = None,
        api_call_limit: int = 5,
        max_retry: int = 5,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_completion_tokens: int = 512):

    gemini_base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"

    client_params_list = []
    for i, api_key in enumerate(api_list):
        url = base_url_list[i] if base_url_list and i < len(base_url_list) else gemini_base_url
        client_params_list.append({"api_key": api_key, "base_url": url})

    semaphore_list = [asyncio.Semaphore(api_call_limit) for _ in api_list]

    client_prompts = [[] for _ in api_list]
    for i, prompt in enumerate(user_prompt_list):
        client_prompts[i % len(api_list)].append((i, prompt))

    async def handle_batch(client_params, prompts_with_index, semaphore):
        async with AsyncOpenAI(**client_params) as client:
            tasks = [
                asyncio.create_task(call_with_index(
                    index=idx,
                    client=client,
                    model_name=model_name,
                    prompt=prompt,
                    max_retry=max_retry,
                    temperature=temperature,
                    top_p=top_p,
                    max_completion_tokens=max_completion_tokens,
                    semaphore=semaphore,
                ))
                for idx, prompt in prompts_with_index
            ]
            return await asyncio.gather(*tasks) if tasks else []

    all_results_nested = await asyncio.gather(*[
        handle_batch(params, prompts, sem)
        for params, prompts, sem in zip(client_params_list, client_prompts, semaphore_list)
        if prompts
    ])

    results = [None] * len(user_prompt_list)
    for batch in all_results_nested:
        for index, result in batch:
            results[index] = result

    return results


def api_call(
        model_name: str,
        user_prompt_list,
        api_list: list,
        api_call_limit: int,
        base_url_list: list = None,
        max_retry: int = 5,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_completion_tokens: int = 512):

    return asyncio.run(api_call_async(
        model_name=model_name,
        user_prompt_list=user_prompt_list,
        api_list=api_list,
        base_url_list=base_url_list,
        api_call_limit=api_call_limit,
        max_retry=max_retry,
        temperature=temperature,
        top_p=top_p,
        max_completion_tokens=max_completion_tokens,
    ))
