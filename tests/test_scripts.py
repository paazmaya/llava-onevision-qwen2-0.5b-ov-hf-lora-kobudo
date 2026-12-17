import argparse
import base64
import io
import json
import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

import compare_quant_inference
import infer_kobudo
import pre_describe_images
import pre_describe_images_minicpm
import train_kobudo_lora as training


class Tensor:
    def __init__(self, data: list[Any], *, shape: tuple[int, ...] | None = None):
        self.data = data
        self.shape = shape or (1, len(data))
        self.dtype = "float"

    def dim(self):
        return len(self.shape)

    def size(self, index: int):
        return self.shape[index]

    def squeeze(self, _index: int):
        return Tensor(self.data, shape=self.shape[1:])

    def clone(self):
        return Tensor(list(self.data), shape=self.shape)

    def __setitem__(self, key, value):
        self.masked = (key, value)

    def __getitem__(self, key):
        return self

    def __len__(self):
        return len(self.data)

    def __iter__(self):
        yield self.data

    def to(self, *args, **kwargs):
        self.moved = (args, kwargs)
        return self


class Batch(dict):
    def to(self, device):
        self.device = device
        return self

    @property
    def input_ids(self):
        return self["input_ids"]


class FakeImage:
    def __init__(self, size=(20, 10)):
        self.size = size

    def convert(self, _mode):
        return self

    def resize(self, size, _resampling):
        return FakeImage(size)

    @classmethod
    def open(cls, _path):
        return cls()

    @classmethod
    def new(cls, _mode, size, color=None):
        return cls(size)


def _install(monkeypatch: pytest.MonkeyPatch, **modules: Any) -> None:
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


def test_infer_loading_and_interactive_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    image = tmp_path / "photo.jpg"
    image.write_bytes(b"image")
    calls: list[str] = []

    class Model:
        def __init__(self):
            self.device = "cpu"

        def eval(self):
            calls.append("eval")

        def parameters(self):
            return iter([SimpleNamespace(device="cpu")])

        def generate(self, **_kwargs):
            return Tensor([[1, 2, 3, 4]], shape=(1, 4))

    model = Model()

    class Processor:
        def apply_chat_template(self, *_args, **_kwargs):
            return "prompt"

        def __call__(self, **_kwargs):
            return {"input_ids": Tensor([[1, 2]], shape=(1, 2))}

        def batch_decode(self, *_args, **_kwargs):
            return ["response"]

    processor = Processor()
    transformers = ModuleType("transformers")
    transformers.LlavaOnevisionForConditionalGeneration = SimpleNamespace(
        from_pretrained=lambda *_a, **_k: model
    )
    transformers.AutoProcessor = SimpleNamespace(from_pretrained=lambda *_a, **_k: processor)
    peft = ModuleType("peft")
    peft.PeftModel = SimpleNamespace(from_pretrained=lambda base, _path: base)
    torch = ModuleType("torch")
    torch.bfloat16 = "bf16"

    class NoGrad:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    torch.no_grad = NoGrad
    pil = ModuleType("PIL")
    pil.Image = FakeImage
    _install(monkeypatch, torch=torch, peft=peft, PIL=pil, transformers=transformers)

    answers = iter([str(image), "quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    infer_kobudo.interactive_inference(
        str(tmp_path), str(tmp_path), 8, 0.1, 0.9, None, False
    )
    assert calls == ["eval"]

    answers = iter(["missing.jpg", "quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    infer_kobudo.interactive_inference(
        str(tmp_path), "missing-lora", 8, 0.1, 0.9, None, False
    )
    answers = iter([])
    monkeypatch.setattr("builtins.input", lambda _prompt: (_ for _ in ()).throw(KeyboardInterrupt))
    infer_kobudo.interactive_inference(
        str(tmp_path), str(tmp_path), 8, 0.1, 0.9, None, False
    )
    monkeypatch.setattr("builtins.input", lambda _prompt: (_ for _ in ()).throw(ValueError("bad")))
    monkeypatch.setattr(
        transformers.LlavaOnevisionForConditionalGeneration,
        "from_pretrained",
        lambda *_a, **_k: (_ for _ in ()).throw(OSError("model"))[0],
    )
    with pytest.raises(OSError):
        infer_kobudo.interactive_inference(
            str(tmp_path), str(tmp_path), 8, 0.1, 0.9, None, False
        )


def test_infer_main_dispatch(monkeypatch: pytest.MonkeyPatch):
    called = {}
    monkeypatch.setattr(
        infer_kobudo,
        "interactive_inference",
        lambda **kwargs: called.update(kwargs),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["infer_kobudo.py", "--model-revision", "1" * 40, "--trust-remote-code"],
    )
    infer_kobudo.main()
    assert called["model_revision"] == "1" * 40 and called["trust_remote_code"]


@pytest.mark.parametrize("module", [pre_describe_images, pre_describe_images_minicpm])
def test_describe_common_helpers_and_folder(
    module: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    file = tmp_path / "photo.unknown"
    file.write_bytes(b"abc")
    assert module._mime_type(file) == "image/jpeg"
    assert base64.b64decode(module._image_data_uri(file).split(",", 1)[1]) == b"abc"
    llm = SimpleNamespace(
        create_chat_completion=lambda **_kwargs: {
            "choices": [{"message": {"content": "<think>hidden</think> visible "}}]
        }
    )
    text = module._describe_image_gguf(llm, file, 32)
    assert "visible" in text
    assert module._find_mmproj(file) is None
    if hasattr(module, "_strip_think"):
        assert module._strip_think("<think>x</think> y") == "y"
    image = tmp_path / "photo.jpg"
    image.write_bytes(b"image")
    existing = image.with_suffix(".txt" if module is pre_describe_images else ".minicpm.txt")
    existing.write_text("old")
    calls = []
    module.process_folder(lambda path, _tokens: calls.append(path.name) or "new", tmp_path, 10, False)
    assert calls == []
    if module is pre_describe_images:
        module.process_folder(
            lambda _path, _tokens: (_ for _ in ()).throw(RuntimeError("bad")),
            tmp_path,
            10,
            True,
        )
    else:
        with pytest.raises(RuntimeError):
            module.process_folder(
                lambda _path, _tokens: (_ for _ in ()).throw(RuntimeError("bad")),
                tmp_path,
                10,
                True,
            )
    empty = tmp_path / "empty"
    empty.mkdir()
    module.process_folder(lambda *_a: "x", empty, 10, True)


def test_describe_hf_helpers(monkeypatch: pytest.MonkeyPatch):
    pil = ModuleType("PIL")
    pil.Image = FakeImage
    _install(monkeypatch, PIL=pil)
    model = SimpleNamespace(device="cpu", generate=lambda **_kwargs: [[1, 2, 3, 4]])

    class Processor:
        def apply_chat_template(self, *_args, **_kwargs):
            return "prompt"

        def __call__(self, **_kwargs):
            return Batch(input_ids=Tensor([1, 2], shape=(1, 2)))

        def decode(self, *_args, **_kwargs):
            return " description "

        def batch_decode(self, *_args, **_kwargs):
            return ["<think>x</think> description"]

    processor = Processor()
    assert pre_describe_images._describe_image_hf(
        model, processor, Path("image.jpg"), 10
    ) == "description"

    minicpm_inputs = Batch(input_ids=Tensor([1, 2], shape=(1, 2)))
    processor.apply_chat_template = lambda *_a, **_k: minicpm_inputs
    assert pre_describe_images_minicpm._describe_image_hf(
        model, processor, Path("image.jpg"), 10
    ) == "description"


@pytest.mark.parametrize("module", [pre_describe_images, pre_describe_images_minicpm])
def test_describe_main_hf_and_gguf(
    module: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    images = tmp_path / "images"
    images.mkdir()
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"gguf")
    model = SimpleNamespace(eval=lambda: None)
    processor = object()
    transformers = ModuleType("transformers")
    transformers.LlavaOnevisionForConditionalGeneration = SimpleNamespace(
        from_pretrained=lambda *_a, **_k: model
    )
    transformers.AutoModelForImageTextToText = SimpleNamespace(
        from_pretrained=lambda *_a, **_k: model
    )
    transformers.AutoProcessor = SimpleNamespace(from_pretrained=lambda *_a, **_k: processor)
    llama = ModuleType("llama_cpp")
    llama.Llama = lambda **_kwargs: object()
    chat_format = ModuleType("llama_cpp.llama_chat_format")
    chat_format.Qwen25VLChatHandler = lambda **_kwargs: object()
    chat_format.Llava15ChatHandler = lambda **_kwargs: object()
    _install(
        monkeypatch,
        transformers=transformers,
        llama_cpp=llama,
        **{"llama_cpp.llama_chat_format": chat_format},
    )
    monkeypatch.setattr(module, "process_folder", lambda *_args: None)
    monkeypatch.setattr(
        sys, "argv", ["script", "--model", str(model_dir), "--image-dir", str(images)]
    )
    module.main()
    mmproj = tmp_path / ("mmproj-any.gguf" if module is pre_describe_images else "mmproj-minicpm-any.gguf")
    mmproj.write_bytes(b"mm")
    monkeypatch.setattr(
        sys, "argv", ["script", "--model", str(model_file), "--image-dir", str(images)]
    )
    module.main()
    monkeypatch.setattr(
        sys, "argv", ["script", "--model", str(tmp_path / "missing"), "--image-dir", str(images)]
    )
    with pytest.raises(SystemExit):
        module.main()


def test_compare_quantization_functions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    calls = []
    torch = ModuleType("torch")
    torch.float16 = "f16"
    torch.cuda = SimpleNamespace(empty_cache=lambda: calls.append("cache"))

    class NoGrad:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    torch.no_grad = NoGrad
    pil = ModuleType("PIL")
    pil.Image = FakeImage
    transformers = ModuleType("transformers")
    transformers.BitsAndBytesConfig = lambda **kwargs: SimpleNamespace(**kwargs)
    model = SimpleNamespace(
        device="cpu",
        eval=lambda: calls.append("eval"),
        generate=lambda **_kwargs: [[1, 2]],
    )
    transformers.LlavaOnevisionForConditionalGeneration = SimpleNamespace(
        from_pretrained=lambda *_a, **_k: model
    )
    transformers.AutoProcessor = SimpleNamespace(
        from_pretrained=lambda *_a, **_k: SimpleNamespace(
            __call__=lambda **_kwargs: Batch()
        )
    )
    peft = ModuleType("peft")
    peft.PeftModel = SimpleNamespace(from_pretrained=lambda base, _path: base)
    llama = ModuleType("llama_cpp")
    llama.Llama = lambda **_kwargs: SimpleNamespace(
        create_chat_completion=lambda **_k: {
            "choices": [{"message": {"content": "description"}}]
        }
    )
    chat_format = ModuleType("llama_cpp.llama_chat_format")
    chat_format.Qwen25VLChatHandler = lambda **_kwargs: object()
    _install(
        monkeypatch,
        torch=torch,
        peft=peft,
        transformers=transformers,
        PIL=pil,
        llama_cpp=llama,
        **{"llama_cpp.llama_chat_format": chat_format},
    )
    class ComparisonProcessor:
        def __call__(self, **_kwargs):
            return Batch()

        def decode(self, *_args, **_kwargs):
            return "output"

    processor = ComparisonProcessor()
    transformers.AutoProcessor.from_pretrained = lambda *_a, **_k: processor
    compare_quant_inference.run_transformers_quant(8)
    compare_quant_inference.run_transformers_quant(4)
    compare_quant_inference.run_llamacpp_2bit()
    assert "cache" in calls
    runpy.run_path(Path(compare_quant_inference.__file__), run_name="__main__")


def test_inference_successfully_generates_one_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    image = tmp_path / "photo.jpg"
    image.write_bytes(b"image")
    model = SimpleNamespace(
        parameters=lambda: iter([SimpleNamespace(device="cpu")]),
        eval=lambda: None,
        generate=lambda **_kwargs: Tensor([[1, 2, 3]], shape=(1, 3)),
    )
    class Processor:
        def apply_chat_template(self, *_a, **_k):
            return "prompt"

        def __call__(self, **_kwargs):
            return {"input_ids": Tensor([1, 2], shape=(1, 2))}

        def batch_decode(self, *_a, **_k):
            return ["answer"]

    processor = Processor()
    transformers = ModuleType("transformers")
    transformers.LlavaOnevisionForConditionalGeneration = SimpleNamespace(
        from_pretrained=lambda *_a, **_k: model
    )
    transformers.AutoProcessor = SimpleNamespace(from_pretrained=lambda *_a, **_k: processor)
    peft = ModuleType("peft")
    peft.PeftModel = SimpleNamespace(from_pretrained=lambda base, _path: base)
    torch = ModuleType("torch")
    torch.bfloat16 = "bf16"
    class NoGrad:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    torch.no_grad = NoGrad
    pil = ModuleType("PIL")
    pil.Image = FakeImage
    _install(monkeypatch, transformers=transformers, peft=peft, torch=torch, PIL=pil)
    answers = iter([str(image), "quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    infer_kobudo.interactive_inference(str(tmp_path), "missing", 4, 0.1, 0.9, None, False)
    assert "answer" in capsys.readouterr().out


def test_training_config_items_and_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    config = training.TrainingConfig()
    assert config.lora_target_modules
    training._load_items.cache_clear()
    assert training._load_items()[0]
    question, answer = training.auto_generate_caption("unknown.jpg")
    assert question and answer
    item_name = next(iter(training._load_items()[0]))
    assert item_name in training.auto_generate_caption(f"{item_name}_1.jpg")[1].lower()
    assert training.auto_generate_caption(
        "photo.jpg", tmp_path / item_name / "photo.jpg", tmp_path
    )[1]

    pil = ModuleType("PIL")
    pil.Image = FakeImage
    _install(monkeypatch, PIL=pil)
    image = tmp_path / "photo.jpg"
    image.write_bytes(b"image")
    image.with_suffix(".txt").write_text("caption")

    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            return "full" if len(messages) == 2 else "prompt"

        def __call__(self, **_kwargs):
            return {
                "input_ids": Tensor([1, 2, 3], shape=(1, 3)),
                "pixel_values": Tensor([1, 2], shape=(1, 2, 2, 2)),
            }

    dataset = training.KobudoDataset(str(tmp_path), Processor(), max_image_size=10)
    assert len(dataset) == 1
    row = dataset[0]
    assert "labels" in row
    with pytest.raises(ValueError):
        training.KobudoDataset(str(tmp_path / "missing"), Processor())

    monkeypatch.setattr(FakeImage, "open", lambda _path: (_ for _ in ()).throw(OSError("bad")))
    assert dataset[0]


def test_model_loading_and_collator(monkeypatch: pytest.MonkeyPatch):
    class Parameter:
        def __init__(self, requires):
            self.requires_grad = requires

        def numel(self):
            return 2

    class Model:
        def parameters(self):
            return [Parameter(True), Parameter(False)]

        def enable_input_require_grads(self):
            return None

        def gradient_checkpointing_enable(self):
            return None

    model = Model()
    torch = ModuleType("torch")
    torch.bfloat16 = "bf16"
    torch.float16 = "f16"
    torch.stack = lambda values: values
    torch.zeros = lambda shape, dtype=None: Tensor([0], shape=shape)
    torch.cat = lambda values, dim=0: values[0]
    torch.full = lambda shape, fill, dtype=None: Tensor([fill] * shape[1], shape=shape)
    transformers = ModuleType("transformers")
    transformers.AutoProcessor = SimpleNamespace(from_pretrained=lambda *_a, **_k: object())
    transformers.LlavaOnevisionForConditionalGeneration = SimpleNamespace(
        from_pretrained=lambda *_a, **_k: model
    )
    transformers.BitsAndBytesConfig = lambda **kwargs: SimpleNamespace(**kwargs)
    peft = ModuleType("peft")
    peft.LoraConfig = lambda **kwargs: SimpleNamespace(**kwargs)
    peft.prepare_model_for_kbit_training = lambda value, **_kwargs: value
    peft.get_peft_model = lambda value, _config: value
    _install(monkeypatch, torch=torch, transformers=transformers, peft=peft)
    loaded, _processor = training.load_model_and_processor(training.TrainingConfig())
    assert loaded is model
    with pytest.raises(ValueError, match="GGUF"):
        training.load_model_and_processor(training.TrainingConfig(base_model="model.gguf"))

    collator = training._VisionDataCollator(0)
    batch = collator(
        [
            {"input_ids": Tensor([1, 2]), "labels": Tensor([1, 2]), "pixel": Tensor([1], shape=(1, 2))},
            {"input_ids": Tensor([1]), "labels": Tensor([1]), "pixel": Tensor([1, 2], shape=(2, 2))},
        ]
    )
    assert "input_ids" in batch
    sequence_batch = collator(
        [
            {
                "input_ids": Tensor([1, 2], shape=(2,)),
                "labels": Tensor([1, 2], shape=(2,)),
                "offset": Tensor([1], shape=(1,)),
            },
            {
                "input_ids": Tensor([1], shape=(1,)),
                "labels": Tensor([1], shape=(1,)),
                "offset": Tensor([1], shape=(1,)),
            },
        ]
    )
    assert "offset" in sequence_batch
    collator([{"pixel": Tensor([1], shape=(2, 2))}, {"pixel": Tensor([1], shape=(2, 2))}])


def test_train_full_smoke_error_and_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    transformers = ModuleType("transformers")
    transformers.set_seed = lambda _seed: None
    transformers.TrainingArguments = lambda **kwargs: SimpleNamespace(**kwargs)
    trained = []

    class Trainer:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def train(self):
            trained.append(True)

        def save_model(self, path):
            Path(path).mkdir(parents=True, exist_ok=True)

    transformers.Trainer = Trainer
    data = ModuleType("torch.utils.data")
    data.Subset = lambda dataset, indices: [dataset[index] for index in indices]
    torch_utils = ModuleType("torch.utils")
    torch_utils.data = data
    torch = ModuleType("torch")
    torch.utils = torch_utils
    _install(
        monkeypatch,
        transformers=transformers,
        torch=torch,
        **{"torch.utils": torch_utils, "torch.utils.data": data},
    )
    processor = SimpleNamespace(
        tokenizer=SimpleNamespace(pad_token_id=None),
        save_pretrained=lambda path: Path(path).mkdir(parents=True, exist_ok=True),
    )
    model = object()
    monkeypatch.setattr(training, "load_model_and_processor", lambda _config: (model, processor))
    monkeypatch.setattr(training, "KobudoDataset", lambda *_a, **_k: list(range(10)))
    config = training.TrainingConfig(output_dir=str(tmp_path / "output"), smoke_test=True)
    assert training.train(config)[0] is model
    config = training.TrainingConfig(output_dir=str(tmp_path / "full"))
    assert training.train(config)[0] is model
    assert trained

    class BrokenTrainer(Trainer):
        def train(self):
            raise RuntimeError("train")

    transformers.Trainer = BrokenTrainer
    with pytest.raises(RuntimeError):
        training.train(training.TrainingConfig(output_dir=str(tmp_path / "broken")))

    monkeypatch.setattr(training, "train", lambda value: value)
    monkeypatch.setattr(
        sys,
        "argv",
        ["train", "--smoke-test", "--output-dir", str(tmp_path / "cli")],
    )
    training.main()


def test_training_seed_and_script_entry_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    seeded = []
    random = ModuleType("random")
    random.seed = lambda value: seeded.append(("random", value))
    numpy = ModuleType("numpy")
    numpy.random = SimpleNamespace(seed=lambda value: seeded.append(("numpy", value)))
    torch = ModuleType("torch")
    torch.manual_seed = lambda value: seeded.append(("torch", value))
    torch.cuda = SimpleNamespace(
        manual_seed_all=lambda value: seeded.append(("cuda", value))
    )
    _install(monkeypatch, random=random, numpy=numpy, torch=torch)
    training.set_seed(5)
    assert len(seeded) == 4

    script = Path(training.__file__)
    monkeypatch.setattr(sys, "argv", ["train.py", "--help"])
    with pytest.raises(SystemExit):
        runpy.run_path(script, run_name="__main__")
    script = Path(infer_kobudo.__file__)
    monkeypatch.setattr(sys, "argv", ["infer.py", "--help"])
    with pytest.raises(SystemExit):
        runpy.run_path(script, run_name="__main__")


@pytest.mark.parametrize("module", [pre_describe_images, pre_describe_images_minicpm])
def test_describe_write_main_branches_and_entry_guard(
    module: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    image = tmp_path / "photo.jpg"
    image.write_bytes(b"image")
    assert module._mime_type(image) == "image/jpeg"
    module.process_folder(lambda *_a: "caption", tmp_path, 10, True)
    suffix = ".txt" if module is pre_describe_images else ".minicpm.txt"
    assert image.with_suffix(suffix).exists()

    infer_functions = []
    monkeypatch.setattr(
        module, "process_folder", lambda infer_fn, *_args: infer_functions.append(infer_fn)
    )
    monkeypatch.setattr(module, "_describe_image_hf", lambda *_a: "hf")
    monkeypatch.setattr(module, "_describe_image_gguf", lambda *_a: "gguf")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    images = tmp_path / "images"
    images.mkdir()
    model = SimpleNamespace(eval=lambda: None)
    transformers = ModuleType("transformers")
    transformers.AutoProcessor = SimpleNamespace(from_pretrained=lambda *_a, **_k: object())
    transformers.LlavaOnevisionForConditionalGeneration = SimpleNamespace(
        from_pretrained=lambda *_a, **_k: model
    )
    transformers.AutoModelForImageTextToText = SimpleNamespace(
        from_pretrained=lambda *_a, **_k: model
    )
    _install(monkeypatch, transformers=transformers)
    monkeypatch.setattr(
        sys, "argv", ["script", "--model", str(model_dir), "--image-dir", str(images)]
    )
    module.main()
    assert infer_functions[-1](image, 10) == "hf"

    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"x")
    llama = ModuleType("llama_cpp")
    llama.Llama = lambda **_kwargs: object()
    chat_format = ModuleType("llama_cpp.llama_chat_format")
    chat_format.Qwen25VLChatHandler = lambda **_kwargs: object()
    chat_format.Llava15ChatHandler = lambda **_kwargs: object()
    _install(
        monkeypatch,
        llama_cpp=llama,
        **{"llama_cpp.llama_chat_format": chat_format},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["script", "--model", str(model_file), "--image-dir", str(images), "--mmproj", str(model_file)],
    )
    module.main()
    assert infer_functions[-1](image, 10) == "gguf"

    missing_images = tmp_path / "missing-images"
    monkeypatch.setattr(
        sys,
        "argv",
        ["script", "--model", str(model_dir), "--image-dir", str(missing_images)],
    )
    with pytest.raises(SystemExit):
        module.main()

    monkeypatch.setattr(sys, "argv", ["script", "--help"])
    with pytest.raises(SystemExit):
        runpy.run_path(Path(module.__file__), run_name="__main__")
