"""Tiny random-init checkpoints for every non-LLM modality, saved in the same on-disk layout as the real ones.

They produce noise, not speech: these tests check plumbing and numerical parity against the reference library. Real
checkpoints are exercised by tests/live/modal_live.py.
"""
import json, os


def _dump(path, obj):
    with open(path, "w") as f: json.dump(obj, f)


def tiny_whisper(root):
    import torch
    from transformers import WhisperConfig, WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizer
    d = os.path.join(root, "tiny-whisper"); os.makedirs(d)
    chars = [chr(i) for i in list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))]
    vocab = {c: i for i, c in enumerate(chars)}
    n = 0
    for b in range(256):
        if b not in list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)):
            vocab[chr(256 + n)] = len(vocab); n += 1
    vocab["<|endoftext|>"] = len(vocab)
    _dump(os.path.join(d, "vocab.json"), vocab)
    open(os.path.join(d, "merges.txt"), "w").write("#version: 0.2\n")
    eot = vocab["<|endoftext|>"]
    WhisperTokenizer(os.path.join(d, "vocab.json"), os.path.join(d, "merges.txt")).save_pretrained(d)
    WhisperFeatureExtractor(feature_size=80).save_pretrained(d)
    torch.manual_seed(0)
    m = WhisperForConditionalGeneration(WhisperConfig(
        vocab_size=eot + 1, d_model=32, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
        decoder_attention_heads=2, encoder_ffn_dim=32, decoder_ffn_dim=32, max_target_positions=64,
        decoder_start_token_id=eot, bos_token_id=eot, eos_token_id=eot, pad_token_id=eot, suppress_tokens=None,
        begin_suppress_tokens=None))
    m.generation_config.max_new_tokens = 8
    m.save_pretrained(d, safe_serialization=True)
    return "tiny-whisper"


def tiny_vits(root):
    import torch
    from modalities import import_vits
    VitsModel = import_vits()
    from transformers import VitsConfig, VitsTokenizer
    d = os.path.join(root, "tiny-vits"); os.makedirs(d)
    vocab = {c: i for i, c in enumerate("_ abcdefghijklmnopqrstuvwxyz'-")}
    vocab["<unk>"] = len(vocab)
    _dump(os.path.join(d, "vocab.json"), vocab)
    VitsTokenizer(os.path.join(d, "vocab.json"), pad_token="_", unk_token="<unk>", phonemize=False,
                  is_uroman=False).save_pretrained(d)
    torch.manual_seed(0)
    VitsModel(VitsConfig(
        vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, ffn_dim=16, flow_size=16,
        spectrogram_bins=9, prior_encoder_num_flows=2, prior_encoder_num_wavenet_layers=1,
        posterior_encoder_num_wavenet_layers=1, upsample_initial_channel=16, upsample_rates=[8, 8],
        upsample_kernel_sizes=[16, 16], resblock_kernel_sizes=[3], resblock_dilation_sizes=[[1, 3]],
        depth_separable_num_layers=1, duration_predictor_num_flows=2, duration_predictor_filter_channels=16,
        sampling_rate=16000)).save_pretrained(d, safe_serialization=True)
    return "tiny-vits"


def tiny_vjepa2(root):
    import torch
    from transformers import VJEPA2Config, VJEPA2Model
    d = os.path.join(root, "tiny-vjepa2")
    torch.manual_seed(0)
    VJEPA2Model(VJEPA2Config(
        patch_size=16, crop_size=32, frames_per_clip=8, tubelet_size=2, hidden_size=48, num_attention_heads=2,
        num_hidden_layers=2, mlp_ratio=2, pred_hidden_size=48, pred_num_attention_heads=2, pred_num_hidden_layers=2,
        pred_num_mask_tokens=2)).save_pretrained(d, safe_serialization=True)
    _dump(os.path.join(d, "video_preprocessor_config.json"), {
        "video_processor_type": "VJEPA2VideoProcessor", "do_resize": True, "size": {"shortest_edge": 36},
        "do_center_crop": True, "crop_size": {"height": 32, "width": 32}, "do_rescale": True, "do_normalize": True,
        "image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225], "resample": 2})
    return "tiny-vjepa2"


LEWM_CONFIG = {
    "_target_": "stable_worldmodel.wm.lewm.LeWM",
    "encoder": {"size": "tiny", "patch_size": 14, "image_size": 28, "pretrained": False, "use_mask_token": False},
    "predictor": {"num_frames": 3, "input_dim": 192, "hidden_dim": 192, "output_dim": 192, "depth": 2, "heads": 4,
                  "mlp_dim": 64, "dim_head": 16, "dropout": 0.1, "emb_dropout": 0.0},
    "action_encoder": {"input_dim": 4, "emb_dim": 192},
    "projector": {"input_dim": 192, "output_dim": 192, "hidden_dim": 64},
    "pred_proj": {"input_dim": 192, "output_dim": 192, "hidden_dim": 64},
}


def tiny_lewm(root):
    import torch
    from modalities import LeWM
    d = os.path.join(root, "tiny-lewm"); os.makedirs(d)
    torch.manual_seed(0)
    m = LeWM(LEWM_CONFIG)
    for p in m.predictor.transformer.layers:  # AdaLN-zero starts as identity; give actions an effect
        torch.nn.init.normal_(p.adaLN_modulation[1].weight, std=0.05)
    _dump(os.path.join(d, "config.json"), LEWM_CONFIG)
    torch.save(m.state_dict(), os.path.join(d, "weights.pt"))
    return "tiny-lewm"


WORDS = "[PAD] [UNK] [CLS] [SEP] [MASK] the cat sat on a mat dog ran far red blue square circle . ,".split()


def tiny_bert(root, head="BertForSequenceClassification", name="tiny-bert"):
    import torch, transformers
    d = os.path.join(root, name); os.makedirs(d)
    open(os.path.join(d, "vocab.txt"), "w").write("\n".join(WORDS))
    transformers.BertTokenizer(os.path.join(d, "vocab.txt")).save_pretrained(d)
    torch.manual_seed(0)
    c = transformers.BertConfig(vocab_size=len(WORDS), hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                                max_position_embeddings=32, id2label={0: "bad", 1: "good"}, label2id={"bad": 0, "good": 1})
    getattr(transformers, head)(c).save_pretrained(d, safe_serialization=True)
    return name


def tiny_vit(root):
    import torch
    from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor
    d = os.path.join(root, "tiny-vit"); torch.manual_seed(0)
    ViTForImageClassification(ViTConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64, image_size=32,
                                        patch_size=8, num_labels=3)).save_pretrained(d, safe_serialization=True)
    ViTImageProcessor(size={"height": 32, "width": 32}).save_pretrained(d)
    return "tiny-vit"


def tiny_bart(root):
    """Encoder-decoder text generation."""
    import torch, transformers
    d = os.path.join(root, "tiny-bart"); os.makedirs(d)
    open(os.path.join(d, "vocab.txt"), "w").write("\n".join(WORDS))
    transformers.BertTokenizer(os.path.join(d, "vocab.txt")).save_pretrained(d)
    torch.manual_seed(0)
    transformers.BartForConditionalGeneration(transformers.BartConfig(
        vocab_size=len(WORDS), d_model=32, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2, decoder_attention_heads=2,
        encoder_ffn_dim=32, decoder_ffn_dim=32, max_position_embeddings=64, pad_token_id=0, bos_token_id=2, eos_token_id=3,
        decoder_start_token_id=2, forced_eos_token_id=3)).save_pretrained(d, safe_serialization=True)
    return "tiny-bart"
