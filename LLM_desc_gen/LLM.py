import os
import time
import openai
from openai import OpenAI
from rich import print as rprint
from utility.utils import save_lines


class chatLLM:
    def __init__(self, prompt_system, temperature=0.7) -> None:
        self.prompt_system = prompt_system
        self.temperature = temperature

    def chat(self, prompt_user, model="gpt-6-luna", save_path=None, delay_seconds=0):
        self.prompt_user = prompt_user
        if delay_seconds > 0:
            time.sleep(delay_seconds)

        if "gemini" in model:
            from google import genai

            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError("Environment variable GEMINI_API_KEY is required for Gemini models.")
            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model=model,
                contents=self.prompt_user,
            )
            if save_path is not None:
                save_lines(save_path, [response.text])
                rprint(f"Successfully queried {model} and saved to {save_path}")
            return response.text

        if "qwen" in model or "llama" in model:
            api_key = os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("OPENAI_API_KEY")
            base_url = os.environ.get("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        else:
            api_key = os.environ.get("OPENAI_API_KEY")
            base_url = os.environ.get("OPENAI_BASE_URL")

        if not api_key:
            raise RuntimeError(
                f"API key not found for model '{model}'. Please set OPENAI_API_KEY (and optional OPENAI_BASE_URL)."
            )

        client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=120.0,
        )
        last_err = None
        for attempt in range(3):
            try:
                completion = client.chat.completions.create(
                    model=model,
                    temperature=self.temperature,
                    messages=[
                        {"role": "system", "content": self.prompt_system},
                        {"role": "user", "content": self.prompt_user},
                    ],
                )
                answer = completion.choices[0].message.content
                if save_path is not None:
                    save_lines(save_path, [answer])
                    rprint(f"Successfully queried {model} and saved to {save_path}")
                return answer
            except (
                openai.APITimeoutError,
                openai.APIConnectionError,
                openai.RateLimitError,
                openai.InternalServerError,
            ) as exc:
                last_err = exc
                time.sleep(2 * (attempt + 1))

        raise RuntimeError(f"Request to model {model} failed after 3 attempts: {last_err}")
