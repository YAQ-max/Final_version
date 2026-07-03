import base64
from io import BytesIO

import requests
from PIL import Image


CLOSEAI_MODEL = "gpt-4o"
CLOSEAI_KEY = "sk-ZTjMLsFYH5z3Kof7NR1rMnNi2yvLSK5R7VWDrY4kx82raysD"

# Fill ONE of these two fields:
# - CLOSEAI_BASE_URL: for a base URL, e.g. "https://your-closeai-domain"
# - CLOSEAI_ENDPOINT: for a full chat-completions endpoint, e.g.
#   "https://your-closeai-domain/v1/chat/completions"
CLOSEAI_BASE_URL = "https://api.openai-proxy.org"
CLOSEAI_ENDPOINT = ""


def build_closeai_endpoint(endpoint=None, base_url=None):
    endpoint = (endpoint or "").strip().rstrip("/")
    if endpoint:
        return endpoint

    base_url = (base_url or "").strip().rstrip("/")
    if not base_url:
        return ""

    if base_url.endswith("/chat/completions"):
        return base_url
    if base_url.endswith("/v1"):
        return f"{base_url}/chat/completions"
    return f"{base_url}/v1/chat/completions"


CloseAI_Config_GPT = {
    "agent_type": "CloseAI",
    "key": CLOSEAI_KEY,
    "endpoint": build_closeai_endpoint(CLOSEAI_ENDPOINT, CLOSEAI_BASE_URL),
    "model": CLOSEAI_MODEL,
}


def img2b64(img: Image):
    buffered = BytesIO()
    img = img.convert("RGB")
    img.save(buffered, format="JPEG")
    img_bytes = buffered.getvalue()
    return base64.b64encode(img_bytes).decode("ascii")


def submit(
    messages,
    endpoint,
    key,
    model=CLOSEAI_MODEL,
    temperature=0.2,
    top_p=0.95,
    max_tokens=800,
):
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {key}",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }

    try:
        response = requests.post(endpoint, headers=headers, json=payload)
        response.raise_for_status()
        results = response.json()
        return results["choices"][0]["message"]["content"]
    except requests.RequestException as exc:
        raise RuntimeError(f"Failed to make the CloseAI request. Error: {exc}")
    except (KeyError, IndexError) as exc:
        raise RuntimeError(f"Unexpected CloseAI response format. Error: {exc}")


def get_messages(instruct: str, text: str = None, image: Image = None, history=None):
    history = history or []
    messages = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": instruct,
                }
            ],
        }
    ]

    user_input = get_turn_user(text=text, image=image)
    for idx, msg in enumerate(history + [user_input]):
        role = "user" if idx % 2 == 0 else "assistant"
        msg_text = msg["text"] if "text" in msg else None
        msg_image = msg["image"] if "image" in msg else None
        content = []

        if msg_text:
            content.append({"type": "text", "text": msg_text})
        if msg_image:
            encoded_image = img2b64(msg_image)
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{encoded_image}",
                    },
                }
            )

        messages.append({"role": role, "content": content})

    return messages


def get_turn_user(text: str = None, image: Image = None):
    user_input = {}
    if text:
        user_input["text"] = text
    if image:
        user_input["image"] = image
    return user_input


def get_turn_assistant(response: str = None):
    assistant_output = {}
    if response:
        assistant_output["text"] = response
    return assistant_output


class Agent(object):
    def __init__(self, agent_type: str, key: str, endpoint: str, instruct: str, model: str):
        self.agent_type = agent_type
        self.key = key
        self.endpoint = endpoint
        self.instruct = instruct
        self.model = model
        self.history = []

    def chat(self, text: str = None, image: Image = None, add_history=False, use_history=False):
        history = self.history if use_history else []
        messages = get_messages(self.instruct, text, image, history)
        response = submit(
            messages=messages,
            endpoint=self.endpoint,
            key=self.key,
            model=self.model,
        )
        if add_history:
            self.add_turn(text=text, image=image, response=response)
        return response

    def add_turn(self, text: str = None, image: Image = None, response: str = None):
        self.history.append(get_turn_user(text=text, image=image))
        self.history.append(get_turn_assistant(response=response))

    @classmethod
    def from_config(cls, config, instruct: str):
        return cls(
            agent_type=config["agent_type"],
            key=config["key"],
            endpoint=config["endpoint"],
            instruct=instruct,
            model=config.get("model", CLOSEAI_MODEL),
        )
