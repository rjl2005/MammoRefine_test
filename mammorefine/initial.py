import json
import re
import torch
from torch import nn
from torch.nn import functional


CHOICES = (
    "mass",
    "calcification",
    "asymmetry",
    "architectural distortion",
    "postoperative change",
    "no abnormality",
    "other",
)


PROMPT = (
    "The preceding tokens encode four-view mammography evidence. Generate exactly one JSON object "
    "with left and right breast fields: density (A/B/C/D/unknown), findings (a list chosen from "
    "mass, calcification, asymmetry, architectural distortion, postoperative change, no abnormality, other), "
    "and birads (1-6 or null). Output JSON only.\nAssistant:"
)


def clean(value):
    return re.sub(r"\s+", " ", str(value or "")).strip()


def parse_birads(value):
    values = [int(x) for x in re.findall(r"[1-6]", clean(value))]
    return max(values) if values else None


def extract_json(text):
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except Exception:
        return None


def canonical(raw):
    if not isinstance(raw, dict):
        return None
    output = {}
    for side in ("left", "right"):
        value = raw.get(side)
        if not isinstance(value, dict):
            return None
        density = clean(value.get("density")).upper()
        density = density if density in {"A", "B", "C", "D"} else "unknown"
        birads = parse_birads(value.get("birads"))
        findings = value.get("findings", [])
        if isinstance(findings, str):
            findings = [findings]
        found = set()
        for item in findings:
            item = clean(item).lower()
            for choice in CHOICES:
                if choice in item:
                    found.add(choice)
        if not found:
            found.add("other")
        if len(found) > 1:
            found.discard("no abnormality")
            found.discard("other")
        output[side] = {"density": density, "findings": sorted(found), "birads": birads}
    return output


class MammoFMNativeTower(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.spatial_merge_size = 2
        self.norm = nn.LayerNorm(2048)
        self.down = nn.Linear(2048, 64, bias=False)
        self.up = nn.Linear(64, hidden_size, bias=False)
        self.side = nn.Parameter(torch.randn(2, hidden_size) * 0.005)
        self.view = nn.Parameter(torch.randn(2, hidden_size) * 0.005)
        self.row = nn.Parameter(torch.randn(2, hidden_size) * 0.005)
        self.column = nn.Parameter(torch.randn(2, hidden_size) * 0.005)
        nn.init.normal_(self.down.weight, std=0.01)
        nn.init.normal_(self.up.weight, std=0.01)

    @property
    def dtype(self):
        return self.up.weight.dtype

    def forward(self, spatial_features, grid_thw=None):
        if spatial_features.ndim != 3 or spatial_features.shape[1:] != (16, 2048):
            raise ValueError(f"expected image features [N,16,2048], got {tuple(spatial_features.shape)}")
        if grid_thw is None or grid_thw.shape != (spatial_features.shape[0], 3):
            raise ValueError("Qwen image grid metadata does not match view count")
        expected = torch.tensor([1, 4, 4], device=grid_thw.device).expand_as(grid_thw)
        if not torch.equal(grid_thw, expected):
            raise ValueError("native 2x2 output requires image_grid_thw=[1,4,4]")
        values = spatial_features.reshape(-1, 4, 4, 2048).permute(0, 3, 1, 2)
        values = functional.adaptive_avg_pool2d(values, (2, 2)).flatten(2).transpose(1, 2)
        projected = self.up(functional.gelu(self.down(self.norm(values))))
        image_index = torch.arange(spatial_features.shape[0], device=spatial_features.device) % 4
        sides = image_index // 2
        views = image_index % 2
        coordinates = torch.arange(2, device=spatial_features.device)
        positions = self.row[coordinates][:, None] + self.column[coordinates][None, :]
        roles = self.side[sides] + self.view[views]
        return (projected + roles[:, None] + positions.reshape(1, 4, -1)).reshape(-1, projected.shape[-1])


def prompt_ids(processor, config):
    tokenizer = processor.tokenizer
    messages = [{"role": "user", "content": [
        *[{"type": "image"} for _ in range(4)],
        {"type": "text", "text": PROMPT},
    ]}]
    rendered = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    encoded = tokenizer(rendered, add_special_tokens=False).input_ids
    image_token = int(config.image_token_id)
    vision_start = int(config.vision_start_token_id)
    vision_end = int(config.vision_end_token_id)
    if encoded.count(image_token) != 4:
        raise ValueError(f"expected 4 image markers before expansion, got {encoded.count(image_token)}")
    if encoded.count(vision_start) != 4 or encoded.count(vision_end) != 4:
        raise ValueError("chat template must contain four vision boundary pairs")
    prefix = []
    for token_id in encoded:
        prefix.extend([image_token] * 4 if token_id == image_token else [token_id])
    if prefix.count(image_token) != 16:
        raise ValueError("expanded chat prompt must contain 16 native image slots")
    return prefix


def prepare_model(model_path, init_checkpoint):
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, quantization_config=quant, device_map="auto", attn_implementation="sdpa"
    ).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    device = model.get_input_embeddings().weight.device
    tower = MammoFMNativeTower(model.get_input_embeddings().weight.shape[-1]).to(device)
    state = torch.load(init_checkpoint, map_location="cpu", weights_only=True)
    tower.load_state_dict(state, strict=True)
    model.model.visual = tower
    return model, tower


@torch.inference_mode()
def generate(tokens, model_path, projector):
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(model_path)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    model, tower = prepare_model(model_path, projector)
    model.eval()
    tower.eval()
    device = model.get_input_embeddings().weight.device
    prefix = prompt_ids(processor, model.config)
    results = []
    for batch in tokens.split(8):
        inputs = torch.tensor([prefix] * len(batch), device=device)
        output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                pixel_values=batch.reshape(-1, 16, 2048).to(device),
                                image_grid_thw=torch.tensor([[1, 4, 4]] * (4 * len(batch)), device=device),
                                do_sample=False, use_cache=True, max_new_tokens=160)
        for text in processor.tokenizer.batch_decode(output[:, len(prefix):], skip_special_tokens=True):
            record = canonical(extract_json(text))
            if not record:
                raise ValueError('Unparseable assessment at index ' + str(len(results)))
            results.append([[int(field in record[side]['findings']) for field in ('mass', 'calcification')]
                            for side in ('left', 'right')])
    return results
