from pathlib import Path
import gradio as gr
import numpy as np
from PIL import Image
import torch

from src.config import CATEGORIES, CFG, CLASS_TO_ID, get_device
from src.dataset import load_raw_arrays, make_mask, pixel_mask
from src.inference import image_to_28x28_tensor, load_e3, restore_tensor
from src.model import E3

ROOT = Path(__file__).resolve().parent
DEFAULT_RAW_DIR = ROOT / "data" / "raw" if (ROOT / "data" / "raw" / "cat.npy").is_file() else ROOT
CHECKPOINT_DIR = (
    ROOT / "runs" / "E3" / "final" / "d668a33f372e9450b1a9614389b6286afa199660ba7dff1569c446aaae260b1a"
)
DEVICE = get_device()

_MODEL_CACHE: dict[str, E3] = {}
_RAW_CACHE: list[np.ndarray] | None = None


def _get_raw_arrays(raw_dir_str: str):
    global _RAW_CACHE
    raw_dir = Path(raw_dir_str)
    if _RAW_CACHE is None and (raw_dir / "cat.npy").is_file():
        _RAW_CACHE = load_raw_arrays(raw_dir)
    return _RAW_CACHE


def _get_model(checkpoint_path: str) -> tuple[E3, str]:
    key = checkpoint_path.strip()
    if key and Path(key).is_file():
        if key not in _MODEL_CACHE:
            _MODEL_CACHE[key] = load_e3(key, device=DEVICE)
        return _MODEL_CACHE[key], f"Loaded: {Path(key).name} ({DEVICE})"

    if "__untrained__" not in _MODEL_CACHE:
        _MODEL_CACHE["__untrained__"] = E3().to(DEVICE).eval()
    return (
        _MODEL_CACHE["__untrained__"],
        f"Mode Preview (bobot belum dilatih) — taruh E3-Best.pt di checkpoints/ ({DEVICE})",
    )


def _tensor_to_pil(t: torch.Tensor, scale: int = 10) -> Image.Image:
    arr = (t.squeeze().detach().cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr, mode="L").resize((28 * scale, 28 * scale), Image.Resampling.NEAREST)


def _best_and_latest_paths() -> tuple[str, str]:
    best = CHECKPOINT_DIR / "E3-Best.pt"
    latest = CHECKPOINT_DIR / "E3-Latest.pt"
    return (str(best) if best.is_file() else "", str(latest) if latest.is_file() else "")


def run_dataset_demo(
    raw_dir_str: str,
    best_path: str,
    latest_path: str,
    category: str,
    sample_index: int,
    mask_kind: str,
    renderer: str,
    seed: int,
    ablation_mode: str,
):
    arrays = _get_raw_arrays(raw_dir_str)
    if arrays is None:
        raise gr.Error(f"Dataset .npy tidak ditemukan di folder: {raw_dir_str}")

    cat_id = CLASS_TO_ID[category]
    arr = arrays[cat_id]
    idx = int(sample_index) % len(arr)
    x = torch.from_numpy(arr[idx].astype(np.float32)).view(1, 1, 28, 28) / 255.0

    ratio = 0.40 if mask_kind == "block" else 0.30
    sid = torch.tensor([(cat_id << 32) + idx], dtype=torch.long)
    h = pixel_mask(make_mask(1, CFG, ratio=ratio, kind=mask_kind, ids=sid), CFG)
    damaged = x.masked_fill(h, 0.0)

    net_best, st_best = _get_model(best_path)
    restored_best, trace_best = restore_tensor(
        net_best, damaged, h, category=category, seed=int(seed), renderer=renderer,
        mode=ablation_mode, return_trace=True,
    )

    net_latest, st_latest = _get_model(latest_path if latest_path.strip() else best_path)
    restored_latest = restore_tensor(
        net_latest, damaged, h, category=category, seed=int(seed), renderer=renderer,
        mode=ablation_mode, return_trace=False,
    )

    cov_img = _tensor_to_pil(trace_best["coverage"]) if "coverage" in trace_best else _tensor_to_pil(h.float())
    return (
        _tensor_to_pil(x),
        _tensor_to_pil(damaged),
        cov_img,
        _tensor_to_pil(restored_best),
        _tensor_to_pil(restored_latest),
        f"{st_best} | {st_latest} | Sampel: {category} #{idx} ({mask_kind} {int(ratio*100)}%)",
    )


def run_canvas_demo(
    best_path: str,
    latest_path: str,
    sketch_data,
    category: str,
    mask_kind: str,
    renderer: str,
    seed: int,
):
    if sketch_data is None:
        raise gr.Error("Gambar sketsa terlebih dahulu di kanvas.")
    composite = sketch_data["composite"] if isinstance(sketch_data, dict) else sketch_data
    if composite is None:
        raise gr.Error("Kanvas masih kosong.")
    img = Image.fromarray(composite) if not isinstance(composite, Image.Image) else composite
    # Konversi gambar kanvas (goresan hitam di latar putih -> invert ke stroke putih di latar hitam)
    gray = np.array(img.convert("L").resize((28, 28), Image.Resampling.NEAREST), dtype=np.float32) / 255.0
    if gray.mean() > 0.5:
        gray = 1.0 - gray
    x = torch.from_numpy(gray)[None, None]

    ratio = 0.40 if mask_kind == "block" else 0.30
    sid = torch.tensor([int(seed)], dtype=torch.long)
    h = pixel_mask(make_mask(1, CFG, ratio=ratio, kind=mask_kind, ids=sid), CFG)
    damaged = x.masked_fill(h, 0.0)

    net_best, st_best = _get_model(best_path)
    out_best, trace = restore_tensor(
        net_best, damaged, h, category=category, seed=int(seed), renderer=renderer, return_trace=True
    )
    net_latest, _ = _get_model(latest_path if latest_path.strip() else best_path)
    out_latest = restore_tensor(
        net_latest, damaged, h, category=category, seed=int(seed), renderer=renderer
    )
    cov_img = _tensor_to_pil(trace["coverage"]) if "coverage" in trace else _tensor_to_pil(h.float())
    return (
        _tensor_to_pil(x),
        _tensor_to_pil(damaged),
        cov_img,
        _tensor_to_pil(out_best),
        _tensor_to_pil(out_latest),
        f"{st_best} | Kanvas live ({category}, {mask_kind} {int(ratio*100)}%)",
    )


def run_upload_demo(
    best_path: str,
    latest_path: str,
    input_image: Image.Image | None,
    mask_image: Image.Image | None,
    category: str,
    renderer: str,
    seed: int,
):
    if input_image is None or mask_image is None:
        raise gr.Error("Unggah gambar doodle dan gambar mask terlebih dahulu.")
    damaged = image_to_28x28_tensor(input_image)
    mask = image_to_28x28_tensor(mask_image) >= 0.5
    if not mask.any() or mask.all():
        raise gr.Error("Mask harus memiliki area putih (hidden) dan hitam (visible).")

    net_best, st_best = _get_model(best_path)
    out_best, trace = restore_tensor(
        net_best, damaged, mask, category=category, seed=int(seed), renderer=renderer, return_trace=True
    )
    net_latest, _ = _get_model(latest_path if latest_path.strip() else best_path)
    out_latest = restore_tensor(
        net_latest, damaged, mask, category=category, seed=int(seed), renderer=renderer
    )
    cov_img = _tensor_to_pil(trace["coverage"]) if "coverage" in trace else _tensor_to_pil(mask.float())
    return (
        _tensor_to_pil(damaged.masked_fill(mask, 0.0)),
        cov_img,
        _tensor_to_pil(out_best),
        _tensor_to_pil(out_latest),
        st_best,
    )


def build_ui() -> gr.Blocks:
    default_best, default_latest = _best_and_latest_paths()
    with gr.Blocks(title="Doodle E3 · Unified Structure-Aware Diffusion Demo") as demo:
        gr.Markdown(
            "# Doodle E3 · Unified Structure-Aware Diffusion\n"
            "Demo interaktif restorasi sketsa 28×28 (`cat`, `fish`, `house`) dari nol (*from scratch*) "
            "dengan perbandingan langsung **E3-Best** (*Clean & Precise*) vs **E3-Latest** (*Complete & Detailed*)."
        )
        with gr.Row():
            best_box = gr.Textbox(label="Checkpoint E3-Best (.pt)", value=default_best)
            latest_box = gr.Textbox(label="Checkpoint E3-Latest (.pt)", value=default_latest)

        with gr.Tab("1. Eksplorasi Dataset (.npy)"):
            with gr.Row():
                raw_dir_box = gr.Textbox(label="Folder Dataset Raw (.npy)", value=str(DEFAULT_RAW_DIR))
                category = gr.Dropdown(list(CATEGORIES), value="cat", label="Kategori")
                sample_idx = gr.Number(value=0, precision=0, label="Indeks Sampel")
            with gr.Row():
                mask_kind = gr.Radio(["block", "random"], value="block", label="Jenis Mask (40% / 30%)")
                renderer = gr.Radio(["gate:.16", "raw"], value="gate:.16", label="Renderer")
                ablation_mode = gr.Radio(
                    ["complete", "no_attention", "neutral_coverage"],
                    value="complete",
                    label="Mode Ablation",
                )
                seed = gr.Number(value=42, precision=0, label="Seed")
            run_btn = gr.Button("Jalankan Restorasi E3-Best vs E3-Latest", variant="primary")
            status_out = gr.Textbox(label="Status", interactive=False)
            with gr.Row():
                img_orig = gr.Image(label="Original (28×28)", type="pil")
                img_masked = gr.Image(label="Masked Input", type="pil")
                img_cov = gr.Image(label="Coverage 14×14", type="pil")
                img_best = gr.Image(label="E3-Best", type="pil")
                img_latest = gr.Image(label="E3-Latest", type="pil")

            run_btn.click(
                fn=run_dataset_demo,
                inputs=[raw_dir_box, best_box, latest_box, category, sample_idx, mask_kind, renderer, seed, ablation_mode],
                outputs=[img_orig, img_masked, img_cov, img_best, img_latest, status_out],
            )

        with gr.Tab("2. Gambar Langsung di Kanvas"):
            gr.Markdown("Gambar sketsa kucing/ikan/rumah di kanvas, lalu sistem akan memberi mask otomatis dan merestorasinya.")
            with gr.Row():
                canvas = gr.Sketchpad(label="Kanvas Sketsa", type="pil", height=280, width=280)
                with gr.Column():
                    c_cat = gr.Dropdown(list(CATEGORIES), value="cat", label="Kategori")
                    c_mask = gr.Radio(["block", "random"], value="block", label="Jenis Mask")
                    c_renderer = gr.Radio(["gate:.16", "raw"], value="gate:.16", label="Renderer")
                    c_seed = gr.Number(value=42, precision=0, label="Seed")
                    c_btn = gr.Button("Restorasi Gambar Kanvas", variant="primary")
            c_status = gr.Textbox(label="Status", interactive=False)
            with gr.Row():
                c_orig = gr.Image(label="Input 28×28", type="pil")
                c_masked = gr.Image(label="Masked Input", type="pil")
                c_cov = gr.Image(label="Coverage 14×14", type="pil")
                c_best = gr.Image(label="E3-Best", type="pil")
                c_latest = gr.Image(label="E3-Latest", type="pil")

            c_btn.click(
                fn=run_canvas_demo,
                inputs=[best_box, latest_box, canvas, c_cat, c_mask, c_renderer, c_seed],
                outputs=[c_orig, c_masked, c_cov, c_best, c_latest, c_status],
            )

        with gr.Tab("3. Upload Gambar & Mask Eksternal"):
            with gr.Row():
                up_img = gr.Image(label="Gambar Sketsa (stroke putih di latar hitam)", type="pil")
                up_mask = gr.Image(label="Mask (Putih = Hidden)", type="pil")
            with gr.Row():
                up_cat = gr.Dropdown(list(CATEGORIES), value="cat", label="Kategori")
                up_renderer = gr.Radio(["gate:.16", "raw"], value="gate:.16", label="Renderer")
                up_seed = gr.Number(value=42, precision=0, label="Seed")
            up_btn = gr.Button("Restorasi Gambar Eksternal", variant="primary")
            up_status = gr.Textbox(label="Status", interactive=False)
            with gr.Row():
                up_damaged = gr.Image(label="Masked Input (28×28)", type="pil")
                up_cov = gr.Image(label="Coverage Prior", type="pil")
                up_best = gr.Image(label="E3-Best", type="pil")
                up_latest = gr.Image(label="E3-Latest", type="pil")

            up_btn.click(
                fn=run_upload_demo,
                inputs=[best_box, latest_box, up_img, up_mask, up_cat, up_renderer, up_seed],
                outputs=[up_damaged, up_cov, up_best, up_latest, up_status],
            )
    return demo


if __name__ == "__main__":
    build_ui().launch()
