import os
# GPUのメモリ断片化対策
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128"

import time
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint 
from transformers import PreTrainedTokenizerFast
from datasets import load_dataset, interleave_datasets
from torch.utils.data import DataLoader, Dataset
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

import triton
import triton.language as tl

# ==========================================
# ハイパーパラメータ (ガチ最適化仕様)
# ==========================================
TOKENIZER_JSON = "ore_tokenizer_v230.json"
BIN_PATH = "cosmopedia_code_cot_blend.bin"
CHECKPOINT_PATH = "ore_sron_v230_checkpoint.pt"

DIM = 512
NUM_LAYERS = 6
SEQ_LEN = 2048 

MICRO_BATCH = 4 
GRAD_ACCUM_STEPS = 4  # 実質バッチサイズ = 16 (4 x 4)

LEARNING_RATE = 4e-4
MIN_LR = 4e-5
WARMUP_STEPS = 200
MAX_GLOBAL_STEPS = 50000 

LOG_INTERVAL = 10
SAVE_INTERVAL = 200

# ==========================================
# 1. DATA PIPELINE
# ==========================================
def ensure_ore_tokenizer(tokenizer_json=TOKENIZER_JSON):
    if os.path.exists(tokenizer_json): return
    print("🎬 [ORE-Tokenizer] 最最適化ビルドを開始します...")
    train_txt_path = "tokenizer_train_corpus.txt"
    with open(train_txt_path, "w", encoding="utf-8") as f:
        for name in ["web_samples_v2", "auto_math_text", "stanford", "wikihow"]:
            try:
                ds = load_dataset("HuggingFaceTB/cosmopedia", name=name, split="train", streaming=True)
                for i, item in enumerate(ds):
                    f.write(item["text"] + "\n")
                    if i >= 1000: break
            except Exception: pass
                        
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    code_math_pattern = r"""'s|'t|'re|'ve|'m|'ll|'d|[ ]{4}|\t|==|!=|>=|<=|=>|\+\+|--| ?\p{L}+|[\p{N}]|[\+\-\*\/=\(\)\{\}\[\]\.,:;_<>\!\|&\^~%#@\?]|[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(code_math_pattern, behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False)
    ])
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train([train_txt_path], trainers.BpeTrainer(vocab_size=32000, special_tokens=["<pad>", "<unk>", "<s>", "</s>"]))
    tokenizer.save(tokenizer_json)
    if os.path.exists(train_txt_path): os.remove(train_txt_path)

def ensure_binary_dataset(tokenizer):
    if os.path.exists(BIN_PATH): return
    print(f"💾 4ドメイン・大容量データベイク中...")
    ds_web = load_dataset("HuggingFaceTB/cosmopedia", name="web_samples_v2", split="train", streaming=True)
    ds_math = load_dataset("HuggingFaceTB/cosmopedia", name="auto_math_text", split="train", streaming=True)
    ds_tech = load_dataset("HuggingFaceTB/cosmopedia", name="stanford", split="train", streaming=True)
    ds_step = load_dataset("HuggingFaceTB/cosmopedia", name="wikihow", split="train", streaming=True)
    ds = interleave_datasets([ds_web, ds_math, ds_tech, ds_step], probabilities=[0.25, 0.25, 0.25, 0.25], seed=42)
    
    MAX_TOKENS = 50_000_000
    total_tokens = 0
    with open(BIN_PATH, "wb") as f:
        buffer = []
        for i, item in enumerate(ds):
            tokens = tokenizer.encode(item["text"])
            buffer.extend(tokens)
            total_tokens += len(tokens)
            if len(buffer) >= 100_000:
                f.write(np.array(buffer, dtype=np.uint16).tobytes())
                buffer = []
            if total_tokens >= MAX_TOKENS: break
        if buffer: f.write(np.array(buffer, dtype=np.uint16).tobytes())

class MemoryMappedDataset(Dataset):
    def __init__(self, bin_path, seq_len=512):
        with open(bin_path, "rb") as f: self.data = np.fromfile(f, dtype=np.uint16)
        self.seq_len = seq_len
        self.num_samples = (len(self.data) - 1) // seq_len
    def __len__(self): return self.num_samples
    def __getitem__(self, idx):
        start_idx = idx * self.seq_len
        return torch.tensor(self.data[start_idx : start_idx + self.seq_len + 1].astype(np.int64))


# ==========================================
# 2. CORE SCAN OPERATOR (⚡️ 安全弁付き並列Triton)
# ==========================================
@triton.jit
def _sron_scan_kernel(
    qr_ptr, qi_ptr, kr_ptr, ki_ptr, vr_ptr, vi_ptr,
    beta_ptr, omega_l_ptr, omega_r_ptr, leak_ptr,
    out_r_ptr, out_i_ptr,
    stride_qb, stride_qhkv, stride_qg, stride_qt, stride_qd,
    stride_kb, stride_khkv, stride_kt, stride_kd,
    stride_bb, stride_bhkv, stride_bt,
    B, H_kv, GROUP, T, BLOCK_D: tl.constexpr
):
    pid = tl.program_id(0)
    b_idx = pid // (H_kv * GROUP)
    rem = pid % (H_kv * GROUP)
    h_idx = rem // GROUP
    g_idx = rem % GROUP

    d_offsets = tl.arange(0, BLOCK_D)

    M_r = tl.zeros((BLOCK_D, BLOCK_D), dtype=tl.float32)
    M_i = tl.zeros((BLOCK_D, BLOCK_D), dtype=tl.float32)

    leak = tl.load(leak_ptr + h_idx)

    for t in range(T):
        k_off = b_idx * stride_kb + h_idx * stride_khkv + t * stride_kt + d_offsets * stride_kd
        k_r = tl.load(kr_ptr + k_off)
        k_i = tl.load(ki_ptr + k_off)
        v_r = tl.load(vr_ptr + k_off)
        v_i = tl.load(vi_ptr + k_off)

        s_off = b_idx * stride_bb + h_idx * stride_bhkv + t * stride_bt
        beta = tl.load(beta_ptr + s_off)
        omega_l = tl.load(omega_l_ptr + s_off)
        omega_r = tl.load(omega_r_ptr + s_off)
        omega = omega_l + omega_r

        cos_w = tl.cos(omega)
        sin_w = tl.sin(omega)

        k_r_row = k_r[None, :]
        k_i_row = k_i[None, :]
        u_r = tl.sum(M_r * k_r_row, axis=1) - tl.sum(M_i * k_i_row, axis=1)
        u_i = tl.sum(M_r * k_i_row, axis=1) + tl.sum(M_i * k_r_row, axis=1)

        # 🛠️ 修正：tl.math.tanh を使わず、tl.sigmoid で代数的に展開 (Tritonのコンパイルエラーを回避)
        raw_E_r = v_r - u_r
        raw_E_i = v_i - u_i
        E_r = 2.0 * tl.sigmoid(2.0 * raw_E_r) - 1.0
        E_i = 2.0 * tl.sigmoid(2.0 * raw_E_i) - 1.0

        M_decay_r = leak * (M_r * cos_w - M_i * sin_w)
        M_decay_i = leak * (M_r * sin_w + M_i * cos_w)

        E_r_col = E_r[:, None]
        E_i_col = E_i[:, None]

        delta_M_r = beta * (E_r_col * k_r_row + E_i_col * k_i_row)
        delta_M_i = beta * (E_i_col * k_r_row - E_r_col * k_i_row)

        M_r = M_decay_r + delta_M_r
        M_i = M_decay_i + delta_M_i

        q_off = b_idx * stride_qb + h_idx * stride_qhkv + g_idx * stride_qg + t * stride_qt + d_offsets * stride_qd
        q_r = tl.load(qr_ptr + q_off)
        q_i = tl.load(qi_ptr + q_off)

        q_r_row = q_r[None, :]
        q_i_row = q_i[None, :]
        
        Y_r = tl.sum(M_r * q_r_row, axis=1) - tl.sum(M_i * q_i_row, axis=1)
        Y_i = tl.sum(M_r * q_i_row, axis=1) + tl.sum(M_i * q_r_row, axis=1)

        tl.store(out_r_ptr + q_off, Y_r)
        tl.store(out_i_ptr + q_off, Y_i)

def triton_delta_scan(qr, qi, kr, ki, vr, vi, beta, omega_l, omega_r, leak_decay):
    B, H_kv, GROUP, T, D = qr.shape
    assert D == 64
    
    out_r = torch.empty_like(qr)
    out_i = torch.empty_like(qi)
    
    grid = (B * H_kv * GROUP,)
    _sron_scan_kernel[grid](
        qr, qi, kr, ki, vr, vi,
        beta, omega_l, omega_r, leak_decay,
        out_r, out_i,
        qr.stride(0), qr.stride(1), qr.stride(2), qr.stride(3), qr.stride(4),
        kr.stride(0), kr.stride(1), kr.stride(2), kr.stride(3),
        beta.stride(0), beta.stride(1), beta.stride(2),
        B, H_kv, GROUP, T, BLOCK_D=64
    )
    
    res_r = out_r.permute(0, 3, 1, 2, 4).contiguous().view(B, T, -1)
    res_i = out_i.permute(0, 3, 1, 2, 4).contiguous().view(B, T, -1)
    return res_r, res_i


# ==========================================
# 3. COMPONENT MODULES
# ==========================================
class QuantumSmoothDeltaMemoryV23(nn.Module):
    def __init__(self, dim, num_heads=8, num_kv_heads=2):
        super().__init__()
        self.num_heads, self.num_kv_heads = num_heads, num_kv_heads
        self.group_size, self.head_dim = num_heads // num_kv_heads, dim // num_heads
        
        self.q_proj = nn.Linear(dim, num_heads * self.head_dim * 2, bias=False, dtype=torch.float32)
        self.k_proj = nn.Linear(dim, num_kv_heads * self.head_dim * 2, bias=False, dtype=torch.float32)
        self.v_proj = nn.Linear(dim, num_kv_heads * self.head_dim * 2, bias=False, dtype=torch.float32)
        
        self.beta_proj = nn.Linear(dim, num_kv_heads, bias=False, dtype=torch.float32) 
        self.out_proj = nn.Linear(num_heads * self.head_dim * 2, dim, bias=False, dtype=torch.float32)
        self.omega_l_proj = nn.Linear(dim, num_kv_heads, bias=False, dtype=torch.float32)
        self.omega_r_proj = nn.Linear(dim, num_kv_heads, bias=False, dtype=torch.float32)
        self.leak_param = nn.Parameter(torch.ones(1, num_kv_heads, 1, dtype=torch.float32) * -3.0)
        self.gate = nn.Sequential(nn.Linear(dim, dim), nn.Sigmoid())

    def _split_ri(self, tensor, h_num):
        B, T, _ = tensor.shape
        r, i = tensor.chunk(2, dim=-1)
        r = r.view(B, T, h_num, self.head_dim).permute(0, 2, 1, 3).contiguous()
        i = i.view(B, T, h_num, self.head_dim).permute(0, 2, 1, 3).contiguous()
        return r, i

    def forward(self, x):
        B, T, D = x.shape
        gate_out = self.gate(x)
        with torch.amp.autocast('cuda', enabled=False):
            x_f32 = x.to(torch.float32)
            qr, qi = self._split_ri(self.q_proj(x_f32), self.num_heads)
            kr, ki = self._split_ri(self.k_proj(x_f32), self.num_kv_heads)
            vr, vi = self._split_ri(self.v_proj(x_f32), self.num_kv_heads)
            
            qr = qr.view(B, self.num_kv_heads, self.group_size, T, self.head_dim).contiguous()
            qi = qi.view(B, self.num_kv_heads, self.group_size, T, self.head_dim).contiguous()
            
            k_norm = torch.sqrt(kr**2 + ki**2 + 1e-12)
            kr, ki = kr / k_norm, ki / k_norm
            
            beta = torch.sigmoid(self.beta_proj(x_f32)).permute(0, 2, 1).contiguous() / math.sqrt(self.head_dim)
            omega_l = (torch.sigmoid(self.omega_l_proj(x_f32)) * math.pi).permute(0, 2, 1).contiguous()
            omega_r = (torch.sigmoid(self.omega_r_proj(x_f32)) * math.pi).permute(0, 2, 1).contiguous()
            leak_decay = torch.exp(-torch.exp(self.leak_param)).view(self.num_kv_heads).contiguous()
            
            res_r, res_i = triton_delta_scan(qr, qi, kr, ki, vr, vi, beta, omega_l, omega_r, leak_decay)
            
            out_buffer = torch.cat([torch.tanh(res_r), torch.tanh(res_i)], dim=-1)
            out_f32 = self.out_proj(out_buffer)
        return out_f32.to(x.dtype) * gate_out

    def step(self, x, state):
        B, T, D = x.shape  
        gate_out = self.gate(x)
        with torch.amp.autocast('cuda', enabled=False):
            x_f32 = x.to(torch.float32)
            qr, qi = self._split_ri(self.q_proj(x_f32), self.num_heads)
            kr, ki = self._split_ri(self.k_proj(x_f32), self.num_kv_heads)
            vr, vi = self._split_ri(self.v_proj(x_f32), self.num_kv_heads)
            
            qr = qr.view(B, self.num_kv_heads, self.group_size, self.head_dim).contiguous()
            qi = qi.view(B, self.num_kv_heads, self.group_size, self.head_dim).contiguous()
            kr, ki, vr, vi = kr.squeeze(2), ki.squeeze(2), vr.squeeze(2), vi.squeeze(2)
            
            k_norm = torch.sqrt(kr**2 + ki**2 + 1e-12)
            kr, ki = kr / k_norm, ki / k_norm
            
            q, k, v = torch.complex(qr, qi), torch.complex(kr, ki), torch.complex(vr, vi)
            
            beta = torch.sigmoid(self.beta_proj(x_f32)).view(B, self.num_kv_heads, 1) / math.sqrt(self.head_dim)
            omega_l = torch.sigmoid(self.omega_l_proj(x_f32)).view(B, self.num_kv_heads, 1) * math.pi
            omega_r = torch.sigmoid(self.omega_r_proj(x_f32)).view(B, self.num_kv_heads, 1) * math.pi
            leak_decay = torch.exp(-torch.exp(self.leak_param)).view(1, self.num_kv_heads, 1, 1)
            
            M = state 
            u = torch.matmul(M, k.unsqueeze(-1)).squeeze(-1)
            
            # 推論時も安定性のために有界化
            E = torch.tanh(v - u)
            
            phase_factor = torch.exp(1j * (omega_l + omega_r)).unsqueeze(-1) 
            M_next = leak_decay * M * phase_factor + beta.unsqueeze(-1) * torch.matmul(E.unsqueeze(-1), torch.conj(k).unsqueeze(-2))
            
            Y = torch.matmul(M_next.unsqueeze(2), q.unsqueeze(-1)).squeeze(-1) 
            res_r, res_i = torch.real(Y).permute(0, 2, 1, 3).contiguous().view(B, T, -1), torch.imag(Y).permute(0, 2, 1, 3).contiguous().view(B, T, -1)
            
            out_buffer = torch.cat([torch.tanh(res_r), torch.tanh(res_i)], dim=-1)
            out_f32 = self.out_proj(out_buffer)
            
        return out_f32.to(x.dtype) * gate_out, M_next


class GatedTokenPackingMoEV22(nn.Module):
    def __init__(self, dim, num_experts=4, top_k=2):
        super().__init__()
        self.num_experts, self.top_k, self.dim = num_experts, top_k, dim
        self.h = int(dim * 4 * 2 / 3)
        
        self.w1 = nn.Parameter(torch.randn(num_experts, dim, self.h) * (1.0 / math.sqrt(dim)))
        self.w2 = nn.Parameter(torch.randn(num_experts, dim, self.h) * (1.0 / math.sqrt(dim)))
        self.w3 = nn.Parameter(torch.randn(num_experts, self.h, dim) * (1.0 / math.sqrt(self.h)))
        self.router = nn.Linear(dim, num_experts, bias=False)

    def forward(self, x):
        B, L, D = x.shape
        x_flat = x.view(-1, D) 
        N = x_flat.shape[0]
        
        logits = self.router(x_flat)
        probs = F.softmax(logits, dim=-1)
        top_weights, top_indices = torch.topk(probs, self.top_k, dim=-1) 
        top_weights = top_weights / (top_weights.sum(dim=-1, keepdim=True) + 1e-4) 
        
        capacity = int((N * self.top_k / self.num_experts) * 1.2)
        expert_mask = F.one_hot(top_indices, num_classes=self.num_experts) 
        expanded_weights = top_weights.unsqueeze(-1) * expert_mask
        
        flat_mask = expert_mask.view(-1, self.num_experts) 
        flat_cumsum = torch.cumsum(flat_mask, dim=0) - 1 
        valid_mask = (flat_mask == 1) & (flat_cumsum < capacity) 
        
        packed_x = torch.zeros(self.num_experts, capacity, D, dtype=x.dtype, device=x.device)
        packed_weights = torch.zeros(self.num_experts, capacity, dtype=x.dtype, device=x.device)
        
        flat_x = x_flat.unsqueeze(1).expand(-1, self.top_k, -1).reshape(-1, D) 
        flat_weights_raw = expanded_weights.view(-1, self.num_experts) 
        
        for e in range(self.num_experts):
            e_valid = valid_mask[:, e]
            e_slots = flat_cumsum[:, e][e_valid]
            packed_x[e, e_slots] = flat_x[e_valid]
            packed_weights[e, e_slots] = flat_weights_raw[:, e][e_valid]
            
        out1 = torch.matmul(packed_x, self.w1)
        out2 = torch.matmul(packed_x, self.w2)
        hidden = F.silu(out1) * out2
        out3 = torch.matmul(hidden, self.w3) * packed_weights.unsqueeze(-1)
        
        final_output_flat = torch.zeros_like(flat_x)
        for e in range(self.num_experts):
            e_valid = valid_mask[:, e]
            e_slots = flat_cumsum[:, e][e_valid]
            final_output_flat[e_valid] += out3[e, e_slots]
            
        final_output = final_output_flat.view(N, self.top_k, D).sum(dim=1)
        return final_output.view(B, L, D)


class StatefulNoetherGateV22(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.mass_head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.mass_head.weight)
        
    def forward(self, x_current, x_orig):
        x_curr_f32, x_orig_f32 = x_current.to(torch.float32), x_orig.to(torch.float32)
        inst_energy = torch.norm(x_orig_f32, p=2, dim=-1, keepdim=True) 
        total_energy = inst_energy.sum(dim=1, keepdim=True) + 1e-6
        mass = self.mass_head(x_curr_f32) 
        mass_ratio = F.softmax(mass, dim=1) 
        curr_norm = torch.norm(x_curr_f32, p=2, dim=-1, keepdim=True) + 1e-6
        
        raw_scale = (total_energy * mass_ratio) / curr_norm
        scale = 0.8 + 0.4 * torch.sigmoid(raw_scale)
        return x_current * scale.to(x_current.dtype)


class ApexSRONBlockV23(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.resonance = QuantumSmoothDeltaMemoryV23(dim, num_heads=8, num_kv_heads=2)
        self.noether1 = StatefulNoetherGateV22(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.moe = GatedTokenPackingMoEV22(dim, num_experts=4, top_k=2)
        self.noether2 = StatefulNoetherGateV22(dim)
        self.gamma1 = nn.Parameter(torch.ones(dim) * 0.2)
        self.gamma2 = nn.Parameter(torch.ones(dim) * 0.2)

    def forward(self, x, state=None):
        if state is not None:
            x_norm1 = self.norm1(x)
            res_out, next_state = self.resonance.step(x_norm1, state)
            x_next = self.noether1(x + self.gamma1 * res_out, x)
            x_norm2 = self.norm2(x_next)
            return self.noether2(x_next + self.gamma2 * self.moe(x_norm2), x_next), next_state
        else:
            x_norm1 = self.norm1(x)
            res_out = self.resonance(x_norm1)
            x_next = self.noether1(x + self.gamma1 * res_out, x)
            x_norm2 = self.norm2(x_next)
            return self.noether2(x_next + self.gamma2 * self.moe(x_norm2), x_next)


# ==========================================
# 4. MAIN ARCHITECTURE
# ==========================================
class ORE_SRON_MoE_v23(nn.Module):
    def __init__(self, vocab_size, dim=512, num_layers=6):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList([ApexSRONBlockV23(dim) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)
        self.apply(self._init_weights)
        self.head.weight = self.token_emb.weight  

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding): 
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x):
        x = self.token_emb(x)
        for layer in self.layers: 
            if self.training:
                if not x.requires_grad:
                    x = x.detach().requires_grad_(True)
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        return self.head(self.norm(x))

    @torch.no_grad()
    def generate(self, start_tokens, max_new_tokens, tokenizer, temperature=0.7):
        self.eval()
        device = start_tokens.device
        B, T = start_tokens.shape
        
        states = []
        for layer in self.layers:
            M = torch.zeros(B, layer.resonance.num_kv_heads, layer.resonance.head_dim, layer.resonance.head_dim, 
                            dtype=torch.complex64, device=device)
            states.append(M)
            
        generated = start_tokens
        next_token = start_tokens
        
        for t_idx in range(T):
            x = self.token_emb(next_token[:, t_idx:t_idx+1])
            next_states = []
            for l_idx, layer in enumerate(self.layers):
                x, n_s = layer(x, state=states[l_idx])
                next_states.append(n_s)
            states = next_states

        out_token_id = next_token[:, -1:]
        for _ in range(max_new_tokens):
            x = self.token_emb(out_token_id)
            next_states = []
            for l_idx, layer in enumerate(self.layers):
                x, n_s = layer(x, state=states[l_idx])
                next_states.append(n_s)
            states = next_states
            
            logits = self.head(self.norm(x))[:, -1, :] / (temperature + 1e-6)
            probs = F.softmax(logits, dim=-1)
            out_token_id = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, out_token_id], dim=-1)
            
            if out_token_id.item() == tokenizer.eos_token_id:
                break
                
        self.train()
        return generated


# ==========================================
# 5. PRODUCTION TRAINING ENGINE 
# ==========================================
def get_lr(global_step):
    if global_step < WARMUP_STEPS:
        return LEARNING_RATE * (global_step / WARMUP_STEPS)
    if global_step > MAX_GLOBAL_STEPS:
        return MIN_LR
    decay_ratio = (global_step - WARMUP_STEPS) / (MAX_GLOBAL_STEPS - WARMUP_STEPS)
    coefficient = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return MIN_LR + coefficient * (LEARNING_RATE - MIN_LR)

def run_production_pipeline():
    print("=============================================================")
    print("  🌌 ORE-SRON v23.0 | Complete Hybrid Production Engine     ")
    print("=============================================================")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda": torch.set_float32_matmul_precision('high')
        
    ensure_ore_tokenizer(TOKENIZER_JSON)
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=TOKENIZER_JSON, bos_token="<s>", eos_token="</s>", unk_token="<unk>", pad_token="<pad>")
    ensure_binary_dataset(tokenizer)
    
    model = ORE_SRON_MoE_v23(tokenizer.vocab_size, dim=DIM, num_layers=NUM_LAYERS).to(device)
    
    if hasattr(torch, "compile") and device.type == "cuda":
        print("⚡ torch.compile(mode='max-autotune') による極限最適化を有効化します...")
        model = torch.compile(model, mode="max-autotune")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01, betas=(0.9, 0.95))
    
    start_global_step = 0
    if os.path.exists(CHECKPOINT_PATH):
        print(f"🔄 既存のチェックポイントを検出しました: {CHECKPOINT_PATH}")
        checkpoint_data = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint_data['model_state_dict'])
        optimizer.load_state_dict(checkpoint_data['optimizer_state_dict'])
        start_global_step = checkpoint_data['global_step']

    dataset = MemoryMappedDataset(BIN_PATH, seq_len=SEQ_LEN)
    dataloader = DataLoader(dataset, batch_size=MICRO_BATCH, shuffle=True, num_workers=2, pin_memory=True)
    
    model.train()
    global_step = start_global_step
    step = global_step * GRAD_ACCUM_STEPS + 1
    
    running_loss = 0.0
    t0 = time.time()
    
    print(f"🚀 正則化・超並列トレーニングループ開始 (目標上限: {MAX_GLOBAL_STEPS} Steps)...")
    
    while global_step < MAX_GLOBAL_STEPS:
        for batch in dataloader:
            input_ids = batch.to(device, non_blocking=True)
            inputs, targets = input_ids[:, :-1].contiguous(), input_ids[:, 1:].contiguous()
                
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                logits = model(inputs)
                loss = F.cross_entropy(logits.view(-1, tokenizer.vocab_size), targets.view(-1), ignore_index=tokenizer.pad_token_id) / GRAD_ACCUM_STEPS
                
            loss.backward()
            running_loss += loss.item() * GRAD_ACCUM_STEPS
            
            if step % GRAD_ACCUM_STEPS == 0:
                global_step = step // GRAD_ACCUM_STEPS
                
                lr = get_lr(global_step)
                for param_group in optimizer.param_groups:
                    param_group['lr'] = lr

                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                
                if global_step % LOG_INTERVAL == 0:
                    dt = time.time() - t0
                    avg_loss = running_loss / (GRAD_ACCUM_STEPS * LOG_INTERVAL)
                    print(f"Update {global_step:6d}/{MAX_GLOBAL_STEPS} | Loss: {avg_loss:.4f} | LR: {lr:.2e} | スピード: {(MICRO_BATCH * GRAD_ACCUM_STEPS * LOG_INTERVAL * SEQ_LEN) / dt:.0f} tok/s")
                    
                    running_loss = 0.0
                    t0 = time.time()
                    
                if global_step % SAVE_INTERVAL == 0:
                    print(f"\n🔮 [Update {global_step}] 生成精度テストを実行中...")
                    test_prompt = "def fibonacci(n):"
                    prompt_tokens = torch.tensor([tokenizer.encode(test_prompt)], device=device)
                    gen_tokens = model.generate(prompt_tokens, max_new_tokens=40, tokenizer=tokenizer)
                    print(f"OUTPUT: {tokenizer.decode(gen_tokens[0].tolist())}\n")
                    
                    torch.save({
                        'global_step': global_step,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                    }, CHECKPOINT_PATH)
                    print(f"💾 チェックポイント保存完了 -> {CHECKPOINT_PATH}\n")
                    t0 = time.time() 
                    
            step += 1
            if global_step >= MAX_GLOBAL_STEPS:
                break

    print("🎉 すべてのトレーニングプロセスが完全正常終了しました。")

if __name__ == "__main__":
    run_production_pipeline()