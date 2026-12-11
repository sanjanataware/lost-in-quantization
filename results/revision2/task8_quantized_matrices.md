# Task 8 stage 2: which weights are quantized (REVISION2_PLAN.md §10.7)

Generated from the models' published configs on the meta device (`modal run ihc/revision2/modal_t8.py --inspect
qwen3.5-9b,gemma-4-12b-it`; transformers 5.22.2). The quantizer (`ihc/revision2/quant_dense.py`) locates the TEXT decoder
layer stack (`decoder_layers()`, here `model.language_model.layers`) and quantizes the `weight` of every `nn.Linear` in
it. Every other tensor keeps its native BF16 value; each saved checkpoint is checked tensor-by-tensor against the native
safetensors (identical key set; non-quantized tensors bit-identical; every quantized tensor changed).

Group-wise asymmetric quantization along the input dimension (the published `qom.rtn` / `qom.gptq_batched` kernels);
every quantized matrix's input dimension is divisible by 32 and 128. Stored as dequantized BF16 (as in the paper).

## Qwen/Qwen3.5-9B (`Qwen3_5ForConditionalGeneration`; 32 text layers: 24 Gated-DeltaNet + 8 full attention)

**Quantized: 6.92B parameters (73.5% of the 9.41B instantiated by transformers), 248 matrices**

| matrix | shape [out, in] | layers |
|---|---|---|
| `linear_attn.in_proj_qkv` | 8192 × 4096 | 24 (linear-attention layers) |
| `linear_attn.in_proj_z` | 4096 × 4096 | 24 |
| `linear_attn.in_proj_a` | 32 × 4096 | 24 |
| `linear_attn.in_proj_b` | 32 × 4096 | 24 |
| `linear_attn.out_proj` | 4096 × 4096 | 24 |
| `self_attn.q_proj` | 8192 × 4096 | 8 (full-attention layers) |
| `self_attn.k_proj`, `self_attn.v_proj` | 1024 × 4096 | 8 each |
| `self_attn.o_proj` | 4096 × 4096 | 8 |
| `mlp.gate_proj`, `mlp.up_proj` | 12288 × 4096 | 32 each |
| `mlp.down_proj` | 4096 × 12288 | 32 |

**Native BF16: 2.49B parameters**
- `embed_tokens` (1.02B) and the untied `lm_head` (1.02B);
- all RMSNorms (input/post-attention, `q_norm`/`k_norm`, the Gated-DeltaNet output norm, final norm);
- Gated-DeltaNet non-Linear parameters: `conv1d.weight` (depthwise causal convolution), `A_log`, `dt_bias`;
- the vision tower (`model.visual.*`, about 0.46B), unused by text-only prompts.

## google/gemma-4-12B-it (`Gemma4UnifiedForConditionalGeneration`; 48 text layers: 40 sliding + 8 full attention; no MoE)

**Quantized: 10.90B parameters (91.1% of 11.96B), 328 matrices**

| matrix | shape [out, in] | layers |
|---|---|---|
| `self_attn.q_proj` | 4096 × 3840 / 8192 × 3840 | 40 sliding / 8 full |
| `self_attn.k_proj` | 2048 × 3840 / 512 × 3840 | 40 sliding / 8 full |
| `self_attn.v_proj` | 2048 × 3840 | 40 sliding (full-attention layers share K and V: `attention_k_eq_v`) |
| `self_attn.o_proj` | 3840 × 4096 / 3840 × 8192 | 40 sliding / 8 full |
| `mlp.gate_proj`, `mlp.up_proj` | 15360 × 3840 | 48 each |
| `mlp.down_proj` | 3840 × 15360 | 48 |

**Native BF16: 1.06B parameters**
- `embed_tokens` (1.01B; tied to the output head, so the output projection is native too);
- all RMSNorms (four per layer, `q_norm`/`k_norm`, final norm);
- the vision and audio embedders (`model.embed_vision.*`, `model.embed_audio.*`), unused by text-only prompts.

## Relation to gpt-oss-20b
In the paper only the MoE expert weights were quantized (attention, router, embeddings and unembedding stayed BF16).
Here every decoder Linear, attention included, is quantized: these models have no experts, and the replication asks
whether the compliance-vs-ability asymmetry appears under standard dense weight-only quantization.
