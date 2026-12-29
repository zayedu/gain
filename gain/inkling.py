import json
import math
import os
import sys
from dataclasses import dataclass, field

from .policy import State, observation, score
from .transitions import Action

MINI = "thinkingmachines/Inkling-2-Mini"
FREE = MINI + ":peft:65536:free"
SMALL = "thinkingmachines/Inkling-Small"
# Uncached USD per million tokens, prefill, decode, train.
RATES = {
    FREE: (0.0, 0.0, 0.0),
    MINI: (0.15, 0.50, 0.75),
    SMALL: (0.58, 1.44, 1.73),
    "thinkingmachines/Inkling-2-Small": (0.30, 1.0, 1.50),
}
# Inkling can use reasoning tokens even at effort zero. The free-tier smoke
# test needed more than 1,800 tokens for a single short JSON decision.
MAX_REPLY = 4096


def price(model, counts):
    if model not in RATES:
        raise ValueError("No verified price for this model")
    return sum(x * y for x, y in zip(counts, RATES[model], strict=True)) / 1e6


@dataclass
class Budget:
    model: str = FREE
    allow_paid: bool = False
    limit: float = 0.0
    tokens: list[int] = field(default_factory=lambda: [0, 0, 0], init=False)

    def __post_init__(self):
        if self.model not in RATES:
            raise ValueError("No verified price for this model")
        if self.model != FREE and not (self.allow_paid and 0 < self.limit < math.inf):
            raise ValueError("Paid model requires --allow-paid and a positive --budget-usd")

    @property
    def spent(self):
        return price(self.model, self.tokens)

    def reserve(self, prefill=0, decode=0, train=0):
        counts = [prefill, decode, train]
        estimate = price(self.model, counts)
        if self.spent + estimate > self.limit:
            raise ValueError("Estimated token cost exceeds budget")
        if estimate:
            print(f"Reserving up to ${estimate:.6f} for {self.model}", file=sys.stderr)
        self.tokens = [x + y for x, y in zip(self.tokens, counts, strict=True)]


def service():
    if not os.environ.get("TINKER_API_KEY"):
        raise ValueError("Set TINKER_API_KEY for remote calls or use --policy heuristic")
    import tinker

    return tinker.ServiceClient()


def verify_weights(client, path, model):
    info = client.create_rest_client().get_weights_info_by_tinker_path(path).result()
    if info.base_model != model:
        raise ValueError("Checkpoint base model does not match configured pricing tier")


def renderer(model):
    from tinker_cookbook.model_info import get_default_renderer
    from tml_renderers.renderers import from_config

    return from_config(get_default_renderer(model).to_config() | {"effort": 0.0})


def messages(obs: dict, answer: dict | None = None):
    from tml_renderers import chat

    task = (
        "Choose one legal DJ transition. Return one exact action from actions as JSON only. "
        "Bars start at zero. Match the vibe, energy trajectory and musical compatibility."
        + (" Rows in effects estimate each action's result, in order." if "effects" in obs else "")
        if "actions" in obs
        else "Predict the requested cue fields in JSON. Return only the object."
    )
    user = chat.Author(chat.AuthorKind.User)
    result = [
        chat.Message(
            content=chat.Text(
                task + "\n" + json.dumps(obs, separators=(",", ":"), allow_nan=False)
            ),
            author=user,
        )
    ]
    if answer is not None:
        author = chat.Author(chat.AuthorKind.Model)
        result.extend(
            [
                chat.Message(
                    content=chat.Text(" " + json.dumps(answer, separators=(",", ":"))),
                    author=author,
                ),
                chat.Message(content=chat.ModelEndSampling(), author=author),
            ]
        )
    return result


def prompt(r, conversation):
    from tml_renderers.tinker import token_spans_to_tinker_model_input

    spans, parser = r.render_for_completion(conversation)
    context = token_spans_to_tinker_model_input(spans)
    if context.length + MAX_REPLY > 65536:
        raise ValueError("Prompt exceeds 64K context")
    return context, parser


def submit(client, r, context, budget, seed, count=1, temperature=0.4):
    import tinker

    budget.reserve(context.length * count, MAX_REPLY * count)
    params = tinker.SamplingParams(
        max_tokens=MAX_REPLY, stop=r.stop(), temperature=temperature, seed=seed
    )
    return client.sample(prompt=context, num_samples=count, sampling_params=params)


def collect(future, budget):
    sequences = future.result().sequences
    # Return the unused part of the reservation.
    budget.tokens[1] -= len(sequences) * MAX_REPLY - sum(len(s.tokens) for s in sequences)
    return sequences


def sample(client, r, context, budget, seed, count=1, temperature=0.4):
    return collect(submit(client, r, context, budget, seed, count, temperature), budget)


def reply(parser, tokens):
    from tinker_cookbook.messages import get_text_content
    from tinker_cookbook.parsing import parse_reply

    return get_text_content(parse_reply(parser, tokens))


def parse_action(text: str, actions: list[Action]):
    act = Action.model_validate_json(text)
    if act not in actions:
        raise ValueError("Action outside legal candidates")
    return act


def policy_prompt(r, s, options, mode, model):
    if mode == "features":
        conversation = messages(observation(s, options))
    else:
        from .audio_prompt import audio_messages

        conversation = audio_messages(s, options, mode, model)
    return prompt(r, conversation)


class Inkling:
    def __init__(self, budget: Budget, seed=0, weights=None, mode="features"):
        if mode != "features" and budget.model != SMALL:
            raise ValueError("Native audio requires thinkingmachines/Inkling-Small")
        self.budget = budget
        self.seed = seed
        self.mode = mode
        self.identifier = weights or budget.model
        self.last = {}
        client = service()
        self.renderer = renderer(budget.model)
        if weights:
            verify_weights(client, weights, budget.model)
            self.client = client.create_sampling_client(model_path=weights).result()
        else:
            self.client = client.create_sampling_client(base_model=budget.model).result()

    def choose(self, s: State, options: list[Action]):
        context, parser = policy_prompt(self.renderer, s, options, self.mode, self.budget.model)
        errors = []
        initial_tokens = self.budget.tokens.copy()
        initial = self.budget.spent
        for attempt in range(2):
            seq = sample(self.client, self.renderer, context, self.budget, self.seed + attempt)[0]
            try:
                if seq.stop_reason == "length":
                    raise ValueError(f"Reply reached the {MAX_REPLY}-token limit")
                act = parse_action(reply(parser, seq.tokens), options)
                break
            except ValueError as exc:
                errors.append(str(exc)[:350])
                print(f"Invalid model output: {errors[-1]}", file=sys.stderr)
        else:
            act = max(options, key=lambda a: score(s, a))
        self.last = {
            "invalid": errors,
            "fallback": len(errors) == 2,
            "model": self.budget.model,
            "mode": self.mode,
            "prompt_tokens": context.length,
            "prefill_tokens": self.budget.tokens[0] - initial_tokens[0],
            "sample_tokens": self.budget.tokens[1] - initial_tokens[1],
            "cost_usd": self.budget.spent - initial,
        }
        return act
