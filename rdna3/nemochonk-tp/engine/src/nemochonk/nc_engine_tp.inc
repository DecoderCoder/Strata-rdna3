// engine/src/nemochonk/nc_engine_tp.inc - Tensor + Expert Parallelism (TP=2/4 + EP=2/4)
// + Whole-Pass CUDA Graphs for Mistral 5 NemoChonk-Nano-95B-A7B.
// Included inside nc_engine.cu (namespace strata::nemochonk).

namespace {

static std::vector<int> parse_ep_split_env(int tp, int E) {
    if (const char* env = std::getenv("STRATA_NC_EP_SPLIT"); env && *env) {
        std::vector<int> counts;
        const char* p = env;
        while (*p) {
            char* end = nullptr;
            long v = std::strtol(p, &end, 10);
            if (end == p) break;
            counts.push_back((int)v);
            p = (*end == ',') ? (end + 1) : end;
        }
        int sum = 0;
        for (int c : counts) sum += c;
        if ((int)counts.size() == tp && sum == E) return counts;
    }
    // Even EP split (128x4 for 512 experts): all 4 RTX 2080 Ti cards have identical 68 SMs,
    // so equal expert counts eliminate per-MoE-layer straggler skew in both decode and TC prefill.
    std::vector<int> counts((size_t)tp, E / tp);
    int rem = E % tp;
    for (int r = 0; r < rem; ++r) counts[(size_t)(tp - 1 - r)]++;
    return counts;
}

} // anonymous namespace

bool NcEngine::tp_load(const NcEngineOpts& opts, int Tmax, int64_t t0_ns, std::string& err) {
    const int TP = impl_->tp_size;
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    const int E = cfg_.num_experts;
    const int K = cfg_.num_experts_per_tok;
    const int V = cfg_.vocab_size;
    const int n_blocks = cfg_.num_blocks();

    // Validate exact divisibility of sharded axes
    if (!impl_->is_gguf) {
        err = "--tp " + std::to_string(TP) + " currently requires native GGUF model";
        return false;
    }
    if ((int)impl_->gpus.size() != TP) {
        err = "--tp " + std::to_string(TP) + " requires exactly " + std::to_string(TP) +
              " GPUs (got " + std::to_string(impl_->gpus.size()) + ")";
        return false;
    }
    if (cfg_.gdp_n_v_heads % TP != 0 || cfg_.n_heads % TP != 0 ||
        cfg_.hidden_dim % TP != 0 || I % TP != 0 || V % TP != 0) {
        err = "--tp " + std::to_string(TP) + " does not evenly divide model dimensions";
        return false;
    }

    if (!impl_->tp_ar.init(opts.gpu_ids, err)) return false;
    impl_->tp_pool.start(opts.gpu_ids);

    const int l_gdp_h  = cfg_.gdp_n_v_heads / TP;
    const int l_dq     = l_gdp_h * cfg_.gdp_qk_head_dim;
    const int l_dk     = l_gdp_h * cfg_.gdp_num_householder * cfg_.gdp_qk_head_dim;
    const int l_dv     = l_gdp_h * cfg_.gdp_num_householder * cfg_.gdp_v_head_dim;
    const int l_dg     = l_gdp_h * cfg_.gdp_v_head_dim;
    const int l_dd     = l_gdp_h;
    const int l_db     = l_gdp_h * cfg_.gdp_num_householder;
    const int l_dsa_h  = cfg_.n_heads / TP;
    const int l_q_dim  = l_dsa_h * cfg_.head_dim;
    const int kv_dim   = cfg_.n_kv_heads * cfg_.head_dim;
    const int idx_k_d  = cfg_.dsa_head_dim;
    const int idx_w_d  = cfg_.dsa_n_heads;
    const int l_dense_I = cfg_.hidden_dim / TP;
    const int l_sh_I    = I / TP;
    const int l_V       = V / TP;

    impl_->tp_local_gdp_h   = l_gdp_h;
    impl_->tp_local_dsa_h   = l_dsa_h;
    impl_->tp_local_dense_I = l_dense_I;
    impl_->tp_local_sh_I    = l_sh_I;
    impl_->tp_local_V       = l_V;

    // Bandwidth-balanced EP split across ranks
    std::vector<int> ep_counts = parse_ep_split_env(TP, E);
    impl_->tp_exp_start.resize((size_t)TP);
    impl_->tp_exp_end.resize((size_t)TP);
    int cur_e = 0;
    for (int r = 0; r < TP; ++r) {
        impl_->tp_exp_start[(size_t)r] = cur_e;
        cur_e += ep_counts[(size_t)r];
        impl_->tp_exp_end[(size_t)r] = cur_e;
    }

    // Clamp Tmax nicely if auto (default up to 4096 with plenty of headroom in TP=4)
    opts_.max_chunk = Tmax;

    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_emb_stage, (size_t)Tmax * H * sizeof(uint16_t)));
    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_pos_ring, 32u * sizeof(int32_t)));
    std::memset(impl_->h_pos_ring, 0, 32u * sizeof(int32_t));
    impl_->pos_ring_cur = 0;

    placement_.block_start.assign((size_t)TP, 0);
    placement_.block_end.assign((size_t)TP, n_blocks);
    placement_.dense_gib.assign((size_t)TP, 0.0);
    placement_.kv_state_gib.assign((size_t)TP, 0.0);
    placement_.expert_vram_gib.assign((size_t)TP, 0.0);
    placement_.vram_slots_per_moe.assign((size_t)TP, 0);

    // 1. Allocate per-rank scratch & activation buffers
    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        if (!(g.d_streams       = g.dev_alloc<float>((size_t)Tmax * R * H, err))) return false;
        if (!(g.d_emb_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_normed        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_shortcut      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_mixer_out     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_ffn_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_ffn_out       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_shared_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_routed_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;

        const int gdp_fused_dim = l_dq + l_dk + l_dv + l_dg + l_dd + l_db;
        const int dsa_fused_dim = l_q_dim + 2 * kv_dim + idx_k_d + idx_w_d;
        if (!(g.d_gdp_fused     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * gdp_fused_dim, err))) return false;
        if (!(g.d_dsa_fused     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * dsa_fused_dim, err))) return false;
        if (!(g.d_gdp_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_dq, err))) return false;
        if (!(g.d_gdp_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_dk, err))) return false;
        if (!(g.d_gdp_v         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_dv, err))) return false;
        if (!(g.d_gdp_q_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_dq, err))) return false;
        if (!(g.d_gdp_k_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_dk, err))) return false;
        if (!(g.d_gdp_v_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_dv, err))) return false;
        if (!(g.d_gdp_gate      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_dg, err))) return false;
        if (!(g.d_gdp_decay     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_dd, err))) return false;
        if (!(g.d_gdp_beta      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_db, err))) return false;
        if (!(g.d_gdp_o         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_dg, err))) return false;
        if (!(g.d_gdp_onorm     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_dg, err))) return false;

        if (!(g.d_dsa_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_q_dim, err))) return false;
        if (!(g.d_dsa_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * kv_dim, err))) return false;
        if (!(g.d_dsa_v         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * kv_dim, err))) return false;
        if (!(g.d_dsa_o         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_q_dim, err))) return false;
        if (!(g.d_idx_qin       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_idx_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * idx_w_d * idx_k_d, err))) return false;
        if (!(g.d_idx_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * idx_k_d, err))) return false;
        if (!(g.d_idx_kn        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * idx_k_d, err))) return false;
        if (!(g.d_idx_w         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * idx_w_d, err))) return false;
        const size_t idx_tile_rows = (size_t)std::min(Tmax, GpuCtx::IDX_TILE);
        if (!(g.d_idx_scores       = g.dev_alloc<float>(idx_tile_rows * (size_t)opts.max_ctx, err))) return false;
        if (!(g.d_idx_topk_scratch = g.dev_alloc<uint32_t>((size_t)2052 + (size_t)opts.max_ctx, err))) return false;
        if (!(g.d_idx_topk         = g.dev_alloc<int32_t>((size_t)Tmax * cfg_.dsa_topk, err))) return false;
        const size_t max_split_slots = std::max<size_t>((size_t)Tmax, 256u);
        if (!(g.d_attn_split_o  = g.dev_alloc<float>(max_split_slots * l_dsa_h * cfg_.head_dim, err))) return false;
        if (!(g.d_attn_split_ml = g.dev_alloc<float>(max_split_slots * l_dsa_h * 2, err))) return false;

        if (!(g.d_dense_inter   = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_dense_I, err))) return false;
        if (!(g.d_shared_inter  = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_sh_I, err))) return false;
        if (!(g.d_router_logits = g.dev_alloc<float>((size_t)Tmax * E, err))) return false;
        if (!(g.d_topk_ids      = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_topk_wts      = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_latent_in     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_accum  = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_normed = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(g.d_moe_inter     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * K * I, err))) return false;

        if (!(g.d_task_tok = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_task_wt  = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_groups   = g.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;

        const int max_act_k = std::max({2 * H, l_dense_I, l_sh_I, l_q_dim, l_dg, I});
        const size_t s8k_act_b = (size_t)6 * (size_t)max_act_k * 2u + (size_t)6 * (size_t)(max_act_k >> 7) * 4u + 256u;
        const size_t act_b = std::max((size_t)6 * nc_act_img_col_bytes(max_act_k), s8k_act_b);
        const size_t q4_pf_b = (size_t)Tmax * (size_t)max_act_k +
                               (size_t)Tmax * (size_t)(max_act_k >> 7) * 4u + 256u;
        if (!(g.d_act_q8 = g.dev_alloc<uint8_t>(std::max(act_b, q4_pf_b), err))) return false;
        if (!(g.d_act_q8_aux = g.dev_alloc<uint8_t>(act_b, err))) return false;

        if (!(g.d_final_h      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_saved_last_h = g.dev_alloc<__nv_bfloat16>(H, err))) return false;
        if (!(g.d_logits       = g.dev_alloc<float>((size_t)6 * l_V, err))) return false;
        if (!(g.d_argmax_id    = g.dev_alloc<int32_t>(64, err))) return false;
        if (!(g.d_argmax_val   = g.dev_alloc<float>(64, err))) return false;
        if (!(g.d_pos          = g.dev_alloc<int32_t>(1, err))) return false;
        if (!(g.d_mtp_pos      = g.dev_alloc<int32_t>(1, err))) return false;

        NC_CUDA_CHECK(cudaMallocHost(&g.h_argmax_id,  64u * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_argmax_val, 64u * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_ids, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_wts, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_wt,  (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_groups,   (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_router, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_handoff, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_h2d_groups, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_aux_start, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_aux_read_done, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_routed_done, cudaEventDisableTiming));

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        placement_.kv_state_gib[(size_t)r] += (double)(fb0 - fb1) / (1024.0 * 1024.0 * 1024.0);
    }

    // Helpers to upload BF16 host buffer (optionally S8_K / packed INT4 quantized) to a GPU
    const bool dense_q4 = [] {
        const char* e = std::getenv("STRATA_NC_DENSE_Q4");
        return e && *e && std::atoi(e) != 0;
    }();
    auto upload_bf16_mat = [&](GpuCtx& g, const uint16_t* h_mat, int N, int K_in,
                               NcLinearWeight& out, bool track_deq, std::string& lerr,
                               bool allow_q4 = true) -> bool {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K_in;
        if (track_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K_in);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K_in));
        }
        if (dense_q4 && allow_q4 && (K_in & 255) == 0) {
            return impl_->quantize_bf16_host_to_q4(g, h_mat, N, K_in, out, lerr);
        }
        if (impl_->quant_cur_s8k && (K_in & 127) == 0) {
            return impl_->quantize_bf16_host_to_s8k(g, h_mat, N, K_in, out, lerr);
        }
        out.qtype = NcQuantType::BF16;
        out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)N * (size_t)K_in, lerr);
        if (!out.bf16) return false;
        NC_CUDA_CHECK(cudaMemcpy(out.bf16, h_mat, (size_t)N * (size_t)K_in * 2u, cudaMemcpyHostToDevice));
        return true;
    };

    auto read_bf16_matrix = [&](const NcGgufDir& src, const std::string& name, int N, int K_in,
                                std::vector<uint16_t>& dst, std::string& lerr) -> bool {
        const GgufTensorInfo* ti = src.find(name);
        if (!ti) { lerr = "TP load: missing GGUF tensor " + name; return false; }
        if (ti->qtype == NcQuantType::BF16) {
            dst.resize((size_t)N * (size_t)K_in);
            return src.read_tensor(name, dst.data(), dst.size() * 2u, lerr);
        }
        std::vector<float> tmp;
        if (!src.read_tensor_f32(name, tmp, lerr)) return false;
        if (tmp.size() != (size_t)N * (size_t)K_in) {
            lerr = "TP load: size mismatch for " + name;
            return false;
        }
        dst.resize(tmp.size());
        for (size_t i = 0; i < tmp.size(); ++i) dst[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
        return true;
    };

    auto col_slice_bf16 = [](const std::vector<uint16_t>& full, int N, int full_K,
                             int col0, int local_K, std::vector<uint16_t>& out) {
        out.resize((size_t)N * (size_t)local_K);
        for (int row = 0; row < N; ++row) {
            std::memcpy(out.data() + (size_t)row * local_K,
                        full.data() + (size_t)row * full_K + col0,
                        (size_t)local_K * 2u);
        }
    };

    auto load_dsa_tp_all = [&](const NcGgufDir& src, const std::string& bpref,
                               std::vector<DsaWeights*>& dst_ptrs, std::string& lerr) -> bool {
        const int full_q = cfg_.n_heads * cfg_.head_dim;
        std::vector<uint16_t> wq_all, wk_all, wv_all, wik_all, wiw_all, wo_all, wiqb_all;
        if (!read_bf16_matrix(src, bpref + ".attn_q.weight", full_q, H, wq_all, lerr)) return false;
        if (!read_bf16_matrix(src, bpref + ".attn_k.weight", kv_dim, H, wk_all, lerr)) return false;
        if (!read_bf16_matrix(src, bpref + ".attn_v.weight", kv_dim, H, wv_all, lerr)) return false;
        if (!read_bf16_matrix(src, bpref + ".indexer.attn_k.weight", idx_k_d, H, wik_all, lerr)) return false;
        if (!read_bf16_matrix(src, bpref + ".indexer.proj.weight", idx_w_d, H, wiw_all, lerr)) return false;
        if (!read_bf16_matrix(src, bpref + ".attn_output.weight", H, full_q, wo_all, lerr)) return false;
        if (!read_bf16_matrix(src, bpref + ".indexer.attn_q_b.weight", idx_w_d * idx_k_d, H, wiqb_all, lerr)) return false;

        std::vector<uint16_t> stacked, wo_s;
        const int fused_rows = l_q_dim + 2 * kv_dim + idx_k_d + idx_w_d;
        stacked.resize((size_t)fused_rows * (size_t)H);

        for (int r = 0; r < TP; ++r) {
            auto& g = impl_->gpus[(size_t)r];
            auto& d = *dst_ptrs[(size_t)r];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

            uint16_t* sp = stacked.data();
            std::memcpy(sp, wq_all.data() + (size_t)r * l_q_dim * H, (size_t)l_q_dim * H * 2u); sp += (size_t)l_q_dim * H;
            std::memcpy(sp, wk_all.data(), (size_t)kv_dim * H * 2u); sp += (size_t)kv_dim * H;
            std::memcpy(sp, wv_all.data(), (size_t)kv_dim * H * 2u); sp += (size_t)kv_dim * H;
            std::memcpy(sp, wik_all.data(), (size_t)idx_k_d * H * 2u); sp += (size_t)idx_k_d * H;
            std::memcpy(sp, wiw_all.data(), (size_t)idx_w_d * H * 2u);
            d.fused_in_mode = 5;
            if (!upload_bf16_mat(g, stacked.data(), fused_rows, H, d.w_fused_in, true, lerr)) return false;

            col_slice_bf16(wo_all, H, full_q, r * l_q_dim, l_q_dim, wo_s);
            if (!upload_bf16_mat(g, wo_s.data(), H, l_q_dim, d.wo, true, lerr)) return false;
            if (!upload_bf16_mat(g, wiqb_all.data(), idx_w_d * idx_k_d, H, d.idx_wq_b, true, lerr)) return false;

            if (!impl_->gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.weight", (size_t)H, d.idx_q_norm_w, lerr)) return false;
            if (!impl_->gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.bias",   (size_t)H, d.idx_q_norm_b, lerr)) return false;
            if (!impl_->gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.weight", (size_t)idx_k_d, d.idx_k_norm_w, lerr)) return false;
            if (!impl_->gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.bias",   (size_t)idx_k_d, d.idx_k_norm_b, lerr)) return false;
        }
        return true;
    };

    auto load_moe_tp_all = [&](const NcGgufDir& src, const std::string& bpref,
                               std::vector<MoeLayerWeights*>& dst_ptrs, bool wide_shortcut, std::string& lerr) -> bool {
        std::vector<uint16_t> w_gate, w_down, w_up, w_sh1, w_sh2, sh2_s;
        if (!read_bf16_matrix(src, bpref + ".ffn_gate_inp.weight", E, H, w_gate, lerr)) return false;
        if (!read_bf16_matrix(src, bpref + ".ffn_latent_down.weight", L, H, w_down, lerr)) return false;
        if (!read_bf16_matrix(src, bpref + ".ffn_latent_up.weight", H, L, w_up, lerr)) return false;
        if (!read_bf16_matrix(src, bpref + ".ffn_up_shexp.weight", I, H, w_sh1, lerr)) return false;
        if (!read_bf16_matrix(src, bpref + ".ffn_down_shexp.weight", H, I, w_sh2, lerr)) return false;

        const std::string up_exps_name = bpref + ".ffn_up_exps.weight";
        const std::string dn_exps_name = bpref + ".ffn_down_exps.weight";
        const GgufTensorInfo* tu = src.find(up_exps_name);
        const GgufTensorInfo* td = src.find(dn_exps_name);
        if (!tu || !td || tu->qtype != NcQuantType::MXFP4_BLK || td->qtype != NcQuantType::MXFP4_BLK) {
            lerr = "TP+EP load requires MXFP4_BLK routed experts for " + bpref;
            return false;
        }
        ExpertBytes layer_eb = impl_->eb;
        layer_eb.raw_w1 = (size_t)I * nc_qtype_row_bytes(tu->qtype, L);
        layer_eb.raw_w2 = (size_t)L * nc_qtype_row_bytes(td->qtype, I);
        impl_->max_eb_total = std::max(impl_->max_eb_total, layer_eb.total());

        for (int r = 0; r < TP; ++r) {
            auto& g = impl_->gpus[(size_t)r];
            auto& m = *dst_ptrs[(size_t)r];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

            if (wide_shortcut) {
                if (!impl_->gguf_upload_f32(src, g, bpref + ".hc_moe_read.weight", (size_t)R, m.d_shortcut_read_logit, lerr)) return false;
            }
            if ((wide_shortcut || cfg_.mtp_shortcut_moe) && src.has(bpref + ".ffn_pre_exp_norm.weight")) {
                if (!impl_->gguf_upload_bf16(src, g, bpref + ".ffn_pre_exp_norm.weight", (size_t)H, m.shortcut_pre_norm, lerr)) return false;
            }
            if (!upload_bf16_mat(g, w_gate.data(), E, H, m.gate, true, lerr)) return false;
            if (!impl_->gguf_upload_f32(src, g, bpref + ".exp_probs_b.bias", (size_t)E, m.router_biases, lerr)) return false;
            if (!upload_bf16_mat(g, w_down.data(), L, H, m.down_proj, true, lerr)) return false;
            if (!impl_->gguf_upload_bf16(src, g, bpref + ".ffn_routed_norm.weight", (size_t)L, m.latent_norm, lerr)) return false;
            if (!upload_bf16_mat(g, w_up.data(), H, L, m.up_proj, true, lerr)) return false;

            // TP-sharded shared expert
            if (!upload_bf16_mat(g, w_sh1.data() + (size_t)r * l_sh_I * H, l_sh_I, H, m.shared_w1, true, lerr)) return false;
            col_slice_bf16(w_sh2, H, I, r * l_sh_I, l_sh_I, sh2_s);
            if (!upload_bf16_mat(g, sh2_s.data(), H, l_sh_I, m.shared_w2, true, lerr)) return false;

            m.gguf_src = &src;
            m.gguf_up_exps = up_exps_name;
            m.gguf_down_exps = dn_exps_name;
            m.is_kquant = false;
            m.w1_qtype = NcQuantType::MXFP4_OCP;
            m.w2_qtype = NcQuantType::MXFP4_OCP;
            m.eb = layer_eb;
            m.pinned_mxfp4_no_host = true;
            m.all_vram_identity = true;

            const int e0 = impl_->tp_exp_start[(size_t)r];
            const int e1 = impl_->tp_exp_end[(size_t)r];
            const int local_E = e1 - e0;
            m.vram_slots = local_E;
            m.expert_to_slot.assign((size_t)E, -1);
            m.slot_to_expert.assign((size_t)local_E, -1);
            for (int e = e0; e < e1; ++e) {
                m.expert_to_slot[(size_t)e] = e - e0;
                m.slot_to_expert[(size_t)(e - e0)] = e;
            }
            m.slices.assign((size_t)E, HostExpertSlice{});
            for (int e = 0; e < E; ++e) {
                m.slices[(size_t)e].fmt = ExpertFmt::MXFP4;
                m.slices[(size_t)e].nbytes = m.eb.total();
            }
        }
        return true;
    };

    // 2. Load all 40 trunk blocks sharded across TP ranks
    impl_->tp_blocks.clear();     impl_->tp_blocks.resize((size_t)TP);
    impl_->tp_gdp_states.clear(); impl_->tp_gdp_states.resize((size_t)TP);
    impl_->tp_dsa_caches.clear(); impl_->tp_dsa_caches.resize((size_t)TP);
    for (int r = 0; r < TP; ++r) {
        impl_->tp_blocks[(size_t)r].resize((size_t)n_blocks);
        impl_->tp_gdp_states[(size_t)r].resize((size_t)cfg_.num_gdp_layers);
        impl_->tp_dsa_caches[(size_t)r].resize((size_t)cfg_.num_dsa_layers);
    }

    for (int b = 0; b < n_blocks; ++b) {
        const auto& spec = cfg_.blocks[(size_t)b];
        const std::string bpref = "blk." + std::to_string(b);

        std::vector<size_t> fb0_r((size_t)TP, 0);
        for (int r = 0; r < TP; ++r) {
            NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[(size_t)r].dev_id));
            size_t tb = 0;
            cudaMemGetInfo(&fb0_r[(size_t)r], &tb);
            auto& bw = impl_->tp_blocks[(size_t)r][(size_t)b];
            bw.gpu_slot = r;
            bw.spec = spec;
            if (!impl_->gguf_upload_bf16(impl_->gpus[(size_t)r], bpref + ".attn_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->gguf_load_wide_conn(impl_->gpus[(size_t)r], bpref, "attn", R, bw.attn_conn, err)) return false;
        }

        if (spec.mixer == MixerKind::GDP) {
            const int nh = cfg_.gdp_n_v_heads;
            const int hh = cfg_.gdp_num_householder;
            const int dk_h = cfg_.gdp_qk_head_dim;
            const int dv_h = cfg_.gdp_v_head_dim;
            const int fq = cfg_.gdp_q_dim();
            const int fk = cfg_.gdp_k_dim();
            const int fv = cfg_.gdp_v_dim();
            const int fg = cfg_.gdp_o_dim();
            const int fd = nh;
            const int fb_dim = nh * hh;

            std::vector<uint16_t> wq_a, wk_a, wv_a, wg_a, wd_a, wb_a, wo_a;
            if (!read_bf16_matrix(impl_->gguf, bpref + ".attn_q.weight", fq, H, wq_a, err)) return false;
            if (!read_bf16_matrix(impl_->gguf, bpref + ".attn_k.weight", fk, H, wk_a, err)) return false;
            if (!read_bf16_matrix(impl_->gguf, bpref + ".attn_v.weight", fv, H, wv_a, err)) return false;
            if (!read_bf16_matrix(impl_->gguf, bpref + ".attn_gate.weight", fg, H, wg_a, err)) return false;
            if (!read_bf16_matrix(impl_->gguf, bpref + ".ssm_alpha.weight", fd, H, wd_a, err)) return false;
            if (!read_bf16_matrix(impl_->gguf, bpref + ".ssm_beta.weight", fb_dim, H, wb_a, err)) return false;
            if (!read_bf16_matrix(impl_->gguf, bpref + ".attn_output.weight", H, fg, wo_a, err)) return false;

            std::vector<float> conv_f32, a_log_f32, dt_bias_f32, o_norm_f32;
            if (!impl_->gguf.read_tensor_f32(bpref + ".ssm_conv1d.weight", conv_f32, err)) return false;
            if (!impl_->gguf.read_tensor_f32(bpref + ".ssm_a.weight", a_log_f32, err)) return false;
            if (!impl_->gguf.read_tensor_f32(bpref + ".ssm_dt.bias", dt_bias_f32, err)) return false;
            if (!impl_->gguf.read_tensor_f32(bpref + ".ssm_norm.weight", o_norm_f32, err)) return false;

            const int fused_rows = l_dq + l_dk + l_dv + l_dg + l_dd + l_db;
            std::vector<uint16_t> stacked((size_t)fused_rows * (size_t)H), wo_s;
            std::vector<uint16_t> qc((size_t)l_dq * 4), kc((size_t)l_dk * 4), vc((size_t)l_dv * 4), onorm((size_t)l_dg);

            for (int r = 0; r < TP; ++r) {
                auto& g = impl_->gpus[(size_t)r];
                auto& w = impl_->tp_blocks[(size_t)r][(size_t)b].gdp;
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                const int h0 = r * l_gdp_h;

                uint16_t* sp = stacked.data();
                // Q: [nh, dk_h, H]
                std::memcpy(sp, wq_a.data() + (size_t)h0 * dk_h * H, (size_t)l_dq * H * 2u); sp += (size_t)l_dq * H;
                // K: [hh, nh, dk_h, H] if hh_outer else [nh, hh, dk_h, H]
                if (cfg_.gdp_hh_outer) {
                    for (int u = 0; u < hh; ++u) {
                        std::memcpy(sp + (size_t)u * l_gdp_h * dk_h * H,
                                    wk_a.data() + (size_t)(u * nh + h0) * dk_h * H,
                                    (size_t)l_gdp_h * dk_h * H * 2u);
                    }
                } else {
                    std::memcpy(sp, wk_a.data() + (size_t)h0 * hh * dk_h * H, (size_t)l_dk * H * 2u);
                }
                sp += (size_t)l_dk * H;
                // V: [hh, nh, dv_h, H] if hh_outer else [nh, hh, dv_h, H]
                if (cfg_.gdp_hh_outer) {
                    for (int u = 0; u < hh; ++u) {
                        std::memcpy(sp + (size_t)u * l_gdp_h * dv_h * H,
                                    wv_a.data() + (size_t)(u * nh + h0) * dv_h * H,
                                    (size_t)l_gdp_h * dv_h * H * 2u);
                    }
                } else {
                    std::memcpy(sp, wv_a.data() + (size_t)h0 * hh * dv_h * H, (size_t)l_dv * H * 2u);
                }
                sp += (size_t)l_dv * H;
                // Gate: [nh, dv_h, H]
                std::memcpy(sp, wg_a.data() + (size_t)h0 * dv_h * H, (size_t)l_dg * H * 2u); sp += (size_t)l_dg * H;
                // Decay alpha: [nh, H]
                std::memcpy(sp, wd_a.data() + (size_t)h0 * H, (size_t)l_dd * H * 2u); sp += (size_t)l_dd * H;
                // Beta: [hh, nh, H] if hh_outer else [nh, hh, H]
                if (cfg_.gdp_hh_outer) {
                    for (int u = 0; u < hh; ++u) {
                        std::memcpy(sp + (size_t)u * l_gdp_h * H,
                                    wb_a.data() + (size_t)(u * nh + h0) * H,
                                    (size_t)l_gdp_h * H * 2u);
                    }
                } else {
                    std::memcpy(sp, wb_a.data() + (size_t)h0 * hh * H, (size_t)l_db * H * 2u);
                }

                w.fused_in_mode = 6;
                if (!upload_bf16_mat(g, stacked.data(), fused_rows, H, w.w_fused_in, true, err)) return false;

                // Conv1d slices (matching Q, K, V channel order)
                const float* qcf = conv_f32.data();
                const float* kcf = conv_f32.data() + (size_t)fq * 4;
                const float* vcf = conv_f32.data() + (size_t)(fq + fk) * 4;
                for (size_t i = 0; i < (size_t)l_dq * 4; ++i)
                    qc[i] = nc_dq::f32_to_bf16_rn(qcf[(size_t)h0 * dk_h * 4 + i]);
                if (cfg_.gdp_hh_outer) {
                    for (int u = 0; u < hh; ++u) {
                        for (size_t i = 0; i < (size_t)l_gdp_h * dk_h * 4; ++i)
                            kc[(size_t)u * l_gdp_h * dk_h * 4 + i] = nc_dq::f32_to_bf16_rn(kcf[(size_t)(u * nh + h0) * dk_h * 4 + i]);
                        for (size_t i = 0; i < (size_t)l_gdp_h * dv_h * 4; ++i)
                            vc[(size_t)u * l_gdp_h * dv_h * 4 + i] = nc_dq::f32_to_bf16_rn(vcf[(size_t)(u * nh + h0) * dv_h * 4 + i]);
                    }
                } else {
                    for (size_t i = 0; i < (size_t)l_dk * 4; ++i)
                        kc[i] = nc_dq::f32_to_bf16_rn(kcf[(size_t)h0 * hh * dk_h * 4 + i]);
                    for (size_t i = 0; i < (size_t)l_dv * 4; ++i)
                        vc[i] = nc_dq::f32_to_bf16_rn(vcf[(size_t)h0 * hh * dv_h * 4 + i]);
                }
                w.q_conv1d = g.dev_alloc<__nv_bfloat16>(qc.size(), err); if (!w.q_conv1d) return false;
                w.k_conv1d = g.dev_alloc<__nv_bfloat16>(kc.size(), err); if (!w.k_conv1d) return false;
                w.v_conv1d = g.dev_alloc<__nv_bfloat16>(vc.size(), err); if (!w.v_conv1d) return false;
                NC_CUDA_CHECK(cudaMemcpy(w.q_conv1d, qc.data(), qc.size() * 2u, cudaMemcpyHostToDevice));
                NC_CUDA_CHECK(cudaMemcpy(w.k_conv1d, kc.data(), kc.size() * 2u, cudaMemcpyHostToDevice));
                NC_CUDA_CHECK(cudaMemcpy(w.v_conv1d, vc.data(), vc.size() * 2u, cudaMemcpyHostToDevice));

                w.A_log   = g.dev_alloc<float>((size_t)l_gdp_h, err); if (!w.A_log) return false;
                w.dt_bias = g.dev_alloc<float>((size_t)l_gdp_h, err); if (!w.dt_bias) return false;
                NC_CUDA_CHECK(cudaMemcpy(w.A_log,   a_log_f32.data() + h0,   (size_t)l_gdp_h * 4u, cudaMemcpyHostToDevice));
                NC_CUDA_CHECK(cudaMemcpy(w.dt_bias, dt_bias_f32.data() + h0, (size_t)l_gdp_h * 4u, cudaMemcpyHostToDevice));

                for (int i = 0; i < l_dg; ++i) onorm[(size_t)i] = nc_dq::f32_to_bf16_rn(o_norm_f32[(size_t)(h0 * dv_h + i)]);
                w.o_norm = g.dev_alloc<__nv_bfloat16>((size_t)l_dg, err); if (!w.o_norm) return false;
                NC_CUDA_CHECK(cudaMemcpy(w.o_norm, onorm.data(), (size_t)l_dg * 2u, cudaMemcpyHostToDevice));

                col_slice_bf16(wo_a, H, fg, h0 * dv_h, l_dg, wo_s);
                if (!upload_bf16_mat(g, wo_s.data(), H, l_dg, w.wo, true, err)) return false;

                // Sharded GDP state + MTP rollback history
                auto& gs = impl_->tp_gdp_states[(size_t)r][(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)l_dq * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)l_dk * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)l_dv * 3, err))) return false;
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)l_gdp_h * dv_h * dk_h, err))) return false;
                if ((opts.load_mtp && cfg_.has_mtp) || opts.lookup_min_match > 0) {
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * l_dq * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * l_dk * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * l_dv * 3, err))) return false;
                    if (!(gs.ssm_hist    = g.dev_alloc<float>((size_t)6 * l_gdp_h * dv_h * dk_h, err))) return false;
                }
            }
        } else {
            std::vector<DsaWeights*> dptrs((size_t)TP);
            for (int r = 0; r < TP; ++r) dptrs[(size_t)r] = &impl_->tp_blocks[(size_t)r][(size_t)b].dsa;
            if (!load_dsa_tp_all(impl_->gguf, bpref, dptrs, err)) return false;
            for (int r = 0; r < TP; ++r) {
                auto& g = impl_->gpus[(size_t)r];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                size_t k0 = 0, k1 = 0, tb = 0;
                cudaMemGetInfo(&k0, &tb);
                if (!impl_->alloc_dsa_cache(g, impl_->tp_dsa_caches[(size_t)r][(size_t)spec.dsa_idx], cfg_, opts, err)) return false;
                cudaMemGetInfo(&k1, &tb);
                placement_.kv_state_gib[(size_t)r] += (double)(k0 > k1 ? k0 - k1 : 0) / (1024.0 * 1024.0 * 1024.0);
                fb0_r[(size_t)r] -= (k0 > k1 ? k0 - k1 : 0);
            }
        }

        if (spec.ffn == FfnKind::DENSE) {
            std::vector<uint16_t> w1_a, w2_a, w2_s;
            if (!read_bf16_matrix(impl_->gguf, bpref + ".ffn_up.weight", cfg_.hidden_dim, H, w1_a, err)) return false;
            if (!read_bf16_matrix(impl_->gguf, bpref + ".ffn_down.weight", H, cfg_.hidden_dim, w2_a, err)) return false;
            for (int r = 0; r < TP; ++r) {
                auto& g = impl_->gpus[(size_t)r];
                auto& bw = impl_->tp_blocks[(size_t)r][(size_t)b];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                if (!upload_bf16_mat(g, w1_a.data() + (size_t)r * l_dense_I * H, l_dense_I, H, bw.dense.w1, true, err)) return false;
                col_slice_bf16(w2_a, H, cfg_.hidden_dim, r * l_dense_I, l_dense_I, w2_s);
                if (!upload_bf16_mat(g, w2_s.data(), H, l_dense_I, bw.dense.w2, true, err)) return false;
            }
        } else if (spec.ffn == FfnKind::MOE) {
            std::vector<MoeLayerWeights*> mptrs((size_t)TP);
            for (int r = 0; r < TP; ++r) {
                auto& g = impl_->gpus[(size_t)r];
                auto& bw = impl_->tp_blocks[(size_t)r][(size_t)b];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                mptrs[(size_t)r] = &bw.moe;
            }
            if (!load_moe_tp_all(impl_->gguf, bpref, mptrs, true, err)) return false;
        }

        for (int r = 0; r < TP; ++r) {
            NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[(size_t)r].dev_id));
            size_t fb1 = 0, tb = 0;
            cudaMemGetInfo(&fb1, &tb);
            if (fb0_r[(size_t)r] > fb1) {
                placement_.dense_gib[(size_t)r] += (double)(fb0_r[(size_t)r] - fb1) / (1024.0 * 1024.0 * 1024.0);
            }
        }
    }

    // 3. Load 4-way vocab-sharded LM head + Q4/Q8 draft head + TP/EP-sharded MTP on all ranks!
    {
        std::vector<uint16_t> out_bf_all;
        if (!read_bf16_matrix(impl_->gguf, "output.weight", V, H, out_bf_all, err)) return false;

        const char* dhe = std::getenv("STRATA_NC_DRAFT_HEAD");
        int draft_mode = 0;
        if (dhe && *dhe) {
            if (std::strcmp(dhe, "q4") == 0 || std::strcmp(dhe, "4") == 0) draft_mode = 4;
            else if (std::strcmp(dhe, "q8") == 0 || std::strcmp(dhe, "8") == 0) draft_mode = 8;
        }

        const bool embedded_mtp = cfg_.gguf_mtp_block >= 0 && opts.mtp_dir.empty();
        const bool want_mtp = opts.load_mtp && cfg_.has_mtp && (impl_->has_mtp_gguf || embedded_mtp);

        for (int r = 0; r < TP; ++r) {
            auto& g = impl_->gpus[(size_t)r];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            size_t fb0 = 0, tb = 0;
            cudaMemGetInfo(&fb0, &tb);

            if (!impl_->gguf_upload_f32(g, "hc_head_read.weight", (size_t)R, g.d_readout_logit, err)) return false;
            if (!impl_->gguf_upload_bf16(g, "output_norm.weight", (size_t)H, g.d_final_norm_w, err)) return false;

            const uint16_t* shard_ptr = out_bf_all.data() + (size_t)r * l_V * H;
            impl_->quant_cur_s8k = impl_->lm_q8;
            if (!upload_bf16_mat(g, shard_ptr, l_V, H, g.output_w, false, err)) return false;

            if (want_mtp && (draft_mode == 4 || draft_mode == 8) && (H & 31) == 0) {
                __nv_bfloat16* d_tmp = nullptr;
                NC_CUDA_CHECK(cudaMalloc(&d_tmp, (size_t)l_V * H * 2u));
                NC_CUDA_CHECK(cudaMemcpy(d_tmp, shard_ptr, (size_t)l_V * H * 2u, cudaMemcpyHostToDevice));
                const size_t q_bytes = (size_t)l_V * (size_t)(draft_mode == 4 ? (H >> 1) : H);
                const size_t s_elems = (size_t)l_V * (size_t)(H >> 5);
                g.d_draft_head_q = g.dev_alloc<uint8_t>(q_bytes, err);
                g.d_draft_head_s = g.d_draft_head_q ? g.dev_alloc<__half>(s_elems, err) : nullptr;
                if (!g.d_draft_head_q || !g.d_draft_head_s) { cudaFree(d_tmp); return false; }
                if (draft_mode == 4) {
                    nc_quantize_draft_head_q4(d_tmp, g.d_draft_head_q, g.d_draft_head_s, l_V, H, g.stream);
                } else {
                    nc_quantize_draft_head_q8(d_tmp, reinterpret_cast<int8_t*>(g.d_draft_head_q), g.d_draft_head_s, l_V, H, g.stream);
                }
                NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                cudaFree(d_tmp);
                g.draft_head_mode = draft_mode;
            }

            size_t fb1 = 0;
            cudaMemGetInfo(&fb1, &tb);
            if (fb0 > fb1) placement_.dense_gib[(size_t)r] += (double)(fb0 - fb1) / (1024.0 * 1024.0 * 1024.0);
        }

        if (want_mtp) {
            impl_->quant_cur_s8k = impl_->mtp_q8;
            impl_->tp_mtp.resize((size_t)TP);
            const NcGgufDir& msrc = impl_->has_mtp_gguf ? impl_->mtp_gguf : impl_->gguf;
            const std::string bp = impl_->has_mtp_gguf
                ? impl_->mtp_gguf_bpref
                : ("blk." + std::to_string(cfg_.gguf_mtp_block));

            std::vector<uint16_t> eh_all;
            if (!read_bf16_matrix(msrc, bp + ".nextn.eh_proj.weight", H, 2 * H, eh_all, err)) return false;

            std::vector<DsaWeights*> mtp_dptrs((size_t)TP);
            std::vector<MoeLayerWeights*> mtp_mptrs((size_t)TP);
            for (int r = 0; r < TP; ++r) {
                auto& g = impl_->gpus[(size_t)r];
                auto& m = impl_->tp_mtp[(size_t)r];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                size_t fb0 = 0, tb = 0;
                cudaMemGetInfo(&fb0, &tb);

                m.gpu_slot = r;
                if (!impl_->gguf_upload_bf16(msrc, g, bp + ".nextn.enorm.weight", H, m.norm_e, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, g, bp + ".nextn.hnorm.weight", H, m.norm_h, err)) return false;
                if (!upload_bf16_mat(g, eh_all.data(), H, 2 * H, m.linear, true, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, g, bp + ".nextn.shared_head_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, g, bp + ".attn_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, g, bp + ".ffn_norm.weight", H, m.ffn_norm, err)) return false;

                if (!(g.d_mtp_concat = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * 2 * H, err))) return false;
                if (!(g.d_mtp_x      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
                if (!(g.d_mtp_res    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;

                size_t k0 = 0, k1 = 0;
                cudaMemGetInfo(&k0, &tb);
                if (!impl_->alloc_dsa_cache(g, m.cache, cfg_, opts, err)) return false;
                cudaMemGetInfo(&k1, &tb);
                placement_.kv_state_gib[(size_t)r] += (double)(k0 > k1 ? k0 - k1 : 0) / (1024.0 * 1024.0 * 1024.0);
                if (fb0 > k0) placement_.dense_gib[(size_t)r] += (double)(fb0 - k0) / (1024.0 * 1024.0 * 1024.0);

                mtp_dptrs[(size_t)r] = &m.dsa;
                mtp_mptrs[(size_t)r] = &m.moe;
                m.loaded = true;
            }
            if (!load_dsa_tp_all(msrc, bp, mtp_dptrs, err)) return false;
            if (!load_moe_tp_all(msrc, bp, mtp_mptrs, false, err)) return false;
            impl_->mtp.loaded = true; // flag used by caller checks
            placement_.mtp_loaded = true;
        }
        impl_->quant_cur_s8k = impl_->dense_q8;
    }

    // 4. Allocate reusable prefill dequant / S8_K / WY scratch on each GPU
    for (int r = 0; r < TP; ++r) {
        auto& dg = impl_->gpus[(size_t)r];
        NC_CUDA_CHECK(cudaSetDevice(dg.dev_id));
        size_t dbg_free = 0, dbg_total = 0;
        cudaMemGetInfo(&dbg_free, &dbg_total);
        std::fprintf(stderr, "[nc-tp] pre-scratch rank %d GPU %d free %.2f / %.2f GiB dense_accounted %.2f GiB max_lin_elems=%zu max_lin_io=%zu\n",
                     r, dg.dev_id, dbg_free / 1073741824.0, dbg_total / 1073741824.0,
                     placement_.dense_gib[(size_t)r], dg.max_linear_elems, dg.max_linear_io);
    }
    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        // All TP dense linears are quantized (S8_K or packed INT4): the BF16
        // dequant scratch is never read, so do not reserve ~60-80 MiB per GPU.
        if (impl_->dense_q8 || dense_q4) continue;
        size_t need = std::max(g.max_linear_elems + (size_t)Tmax * g.max_linear_io,
                               (size_t)2 * (size_t)Tmax * g.max_linear_io);
        if (need > 0) {
            if (!(g.d_fp8_deq = g.dev_alloc<__nv_bfloat16>(need, err))) return false;
            g.fp8_deq_elems = need;
        }
        if (cfg_.num_gdp_layers > 0 && cfg_.gdp_qk_head_dim == 128 && cfg_.gdp_v_head_dim == 64 && cfg_.gdp_num_householder == 3) {
            const size_t wy_min = nc_gdp_wy_workspace_bytes(32, l_gdp_h);
            const size_t wy_compact = nc_gdp_wy_workspace_bytes(64, l_gdp_h);
            const size_t idx_bytes = (size_t)std::min(Tmax, GpuCtx::IDX_TILE) * (size_t)opts.max_ctx * sizeof(float);
            if (g.d_fp8_deq != nullptr && g.fp8_deq_elems * sizeof(__nv_bfloat16) >= wy_min) {
                g.d_gdp_wy = g.d_fp8_deq;
                g.gdp_wy_bytes = g.fp8_deq_elems * sizeof(__nv_bfloat16);
            } else if (g.d_idx_scores != nullptr && idx_bytes >= wy_min) {
                g.d_gdp_wy = g.d_idx_scores;
                g.gdp_wy_bytes = idx_bytes;
            } else if ((g.d_gdp_wy = g.dev_alloc<uint8_t>(wy_compact, err)) != nullptr) {
                g.gdp_wy_bytes = wy_compact;
            } else {
                err.clear();
            }
            if (g.d_gdp_wy != nullptr && g.cublas != nullptr) {
                float* wf = static_cast<float*>(g.d_gdp_wy);
                const float one = 1.0f, zero = 0.0f;
                cudaMemsetAsync(wf, 0, 768u * sizeof(float), g.stream);
                cublasSetStream(g.cublas, g.stream);
                cublasSgemmStridedBatched(g.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                          16, 16, 16, &one, wf, 16, 256, wf + 256, 16, 256, &zero, wf + 512, 16, 256, 1);
                cudaStreamSynchronize(g.stream);
            }
        }
    }

    for (int r = 0; r < TP; ++r) {
        auto& dg = impl_->gpus[(size_t)r];
        NC_CUDA_CHECK(cudaSetDevice(dg.dev_id));
        size_t dbg_free = 0, dbg_total = 0;
        cudaMemGetInfo(&dbg_free, &dbg_total);
        std::fprintf(stderr, "[nc-tp] post-scratch rank %d free %.2f GiB Tmax=%d\n",
                     r, dbg_free / 1073741824.0, Tmax);
    }
    // 5. Load EP-sharded MXFP4 routed experts. Default: all in VRAM. STRATA_NC_TP_SPILL=N keeps
    // N tail experts per rank in pinned host memory and stages selected ones into K VRAM slots.
    const int tp_spill_req = [] { const char* e = std::getenv("STRATA_NC_TP_SPILL"); return e ? std::max(0, std::atoi(e)) : 0; }();
    auto upload_moe_experts_ep = [&](std::vector<MoeLayerWeights*>& mptrs, std::string& lerr) -> bool {
        const ExpertBytes& leb = mptrs[0]->eb;
        const size_t e_bytes = leb.total();
        for (int r = 0; r < TP; ++r) {
            auto& g = impl_->gpus[(size_t)r];
            auto& m = *mptrs[(size_t)r];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            const int e0 = impl_->tp_exp_start[(size_t)r];
            const int local_E = impl_->tp_exp_end[(size_t)r] - e0;
            // MTP expert kernels (draft T<=5) index the resident pool by global
            // local expert id and have no staging path. Keep every MTP expert
            // resident; only base trunk layers may spill tail experts.
            const bool is_mtp_layer = !impl_->tp_mtp.empty() &&
                (&m == &impl_->tp_mtp[(size_t)r].moe);
            const int spill_req = is_mtp_layer ? 0 : tp_spill_req;
            if (spill_req >= local_E && spill_req > 0) {
                lerr = "STRATA_NC_TP_SPILL must be smaller than local experts per rank (" + std::to_string(local_E) + ")";
                return false;
            }
            const char* stage_env = std::getenv("STRATA_NC_TP_SPILL_STAGE");
            const int stage_req = (stage_env && *stage_env) ? std::max(1, std::atoi(stage_env)) : cfg_.num_experts_per_tok;
            const int stage_slots = spill_req > 0 ? stage_req : 0;
            const int keep = local_E - spill_req;
            const int pool_slots = keep + stage_slots;
            m.tp_spill_count = spill_req;
            m.tp_spill_keep = keep;
            m.tp_spill_stage = stage_slots;
            m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)pool_slots * e_bytes, lerr);
            if (!m.d_expert_pool) return false;
            if (spill_req > 0) {
                if (cudaMallocHost((void**)&m.tp_host_spill, (size_t)spill_req * e_bytes) != cudaSuccess) {
                    lerr = "TP spill pinned host allocation failed";
                    return false;
                }
                m.tp_stage_expert.assign((size_t)stage_slots, -1);
                m.tp_stage_next = 0;
            }
            placement_.expert_vram_gib[(size_t)r] += (double)((size_t)pool_slots * e_bytes) / (1024.0 * 1024.0 * 1024.0);
        }

        // Convert all E experts in parallel across CPU threads into a single reusable staging buffer, then scatter.
        constexpr int BATCH = 32;
        std::vector<uint8_t> stage((size_t)BATCH * e_bytes);
        for (int r = 0; r < TP; ++r) {
            auto& g = impl_->gpus[(size_t)r];
            auto& m = *mptrs[(size_t)r];
            const int e0 = impl_->tp_exp_start[(size_t)r];
            const int local_E = impl_->tp_exp_end[(size_t)r] - e0;
            const int keep = m.tp_spill_keep;
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            for (int s0 = 0; s0 < local_E; s0 += BATCH) {
                const int cnt = std::min(BATCH, local_E - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        std::string terr;
                        if (!impl_->gguf_read_one_expert(m, e0 + s0 + j, cfg_, stage.data() + (size_t)j * e_bytes, terr)) {
                            berrs[(size_t)j] = terr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { lerr = be; return false; }
                const int vend = std::min(s0 + cnt, keep);
                if (vend > s0) {
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, m.eb), stage.data(),
                                             (size_t)(vend - s0) * e_bytes, cudaMemcpyHostToDevice));
                }
                const int hs = std::max(s0, keep);
                if (hs < s0 + cnt) {
                    std::memcpy(m.tp_host_spill + (size_t)(hs - keep) * e_bytes,
                                stage.data() + (size_t)(hs - s0) * e_bytes,
                                (size_t)(s0 + cnt - hs) * e_bytes);
                }
            }
        }
        return true;
    };

    int n_moe_total_layers = 0;
    for (int b = 0; b < n_blocks; ++b) {
        if (cfg_.blocks[(size_t)b].ffn != FfnKind::MOE) continue;
        std::vector<MoeLayerWeights*> mptrs((size_t)TP);
        for (int r = 0; r < TP; ++r) mptrs[(size_t)r] = &impl_->tp_blocks[(size_t)r][(size_t)b].moe;
        if (!upload_moe_experts_ep(mptrs, err)) return false;
        n_moe_total_layers++;
    }
    if (impl_->mtp.loaded) {
        std::vector<MoeLayerWeights*> mptrs((size_t)TP);
        for (int r = 0; r < TP; ++r) mptrs[(size_t)r] = &impl_->tp_mtp[(size_t)r].moe;
        if (!upload_moe_experts_ep(mptrs, err)) return false;
        n_moe_total_layers++;
    }

    for (int r = 0; r < TP; ++r) {
        placement_.vram_slots_per_moe[(size_t)r] = impl_->tp_exp_end[(size_t)r] - impl_->tp_exp_start[(size_t)r];
    }
    placement_.total_vram_experts = n_moe_total_layers * E;
    placement_.total_moe_experts  = n_moe_total_layers * E;
    placement_.expert_ram_gib     = 0.0;

    impl_->cpu_pool = std::make_unique<CpuMxfp4Pool>(opts.cpu_threads);
    if (opts.lookup_min_match > 0) {
        const int min_m = std::max(3, opts.lookup_min_match);
        impl_->suffix_drafter = std::make_unique<strata::spec::SuffixDrafter>(
            min_m, 32, (size_t)std::max(opts.max_ctx, 16384));
        impl_->suffix_drafter->configure_from_env();
        impl_->suffix_synced_len = 0;
    }
    if (!opts.mmproj_path.empty()) {
        if (!impl_->mmproj.load(opts.mmproj_path, opts.gpu_ids[0], err)) return false;
        if (impl_->mmproj.config().projection_dim != cfg_.dim) {
            err = "mmproj projection_dim (" + std::to_string(impl_->mmproj.config().projection_dim) +
                  ") != model dim (" + std::to_string(cfg_.dim) + ")";
            return false;
        }
    }
    reset_state();

    const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count();
    double load_s = (double)(now_ns - t0_ns) * 1e-9;
    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loaded TP=%d+EP=%d in %.2fs | S8_K(trunk=%d,lm=%d,mtp=%d) | DraftHead=Q%d | WholeGraph=%d | MTP=%d | kv=%s | chunk=%d\n",
                     TP, TP, load_s, (int)impl_->dense_q8, (int)impl_->lm_q8, (int)impl_->mtp_q8,
                     impl_->gpus[0].draft_head_mode, (int)impl_->seg_graphs_on, (int)impl_->mtp.loaded,
                     nc_kv_type_name(opts.kv_type), opts_.max_chunk);
        for (int r = 0; r < TP; ++r) {
            const auto& g = impl_->gpus[(size_t)r];
            std::fprintf(stderr, "[nc]   Rank %d GPU %d (%s, sm_%d): dense=%.2f GiB, kv+scratch=%.2f GiB, EP=[%d..%d) %.2f GiB (100%% VRAM)\n",
                         r, g.dev_id, g.dev_name.c_str(), g.sm_version,
                         placement_.dense_gib[(size_t)r], placement_.kv_state_gib[(size_t)r],
                         impl_->tp_exp_start[(size_t)r], impl_->tp_exp_end[(size_t)r],
                         placement_.expert_vram_gib[(size_t)r]);
        }
    }
    return true;
}

void NcEngine::tp_reset_state() {
    const int TP = impl_->tp_size;
    const int l_gdp_h = impl_->tp_local_gdp_h;
    const size_t q_b = (size_t)l_gdp_h * cfg_.gdp_qk_head_dim * 3 * 2;
    const size_t k_b = (size_t)l_gdp_h * cfg_.gdp_num_householder * cfg_.gdp_qk_head_dim * 3 * 2;
    const size_t v_b = (size_t)l_gdp_h * cfg_.gdp_num_householder * cfg_.gdp_v_head_dim * 3 * 2;
    const size_t s_b = (size_t)l_gdp_h * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);

    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        cudaSetDevice(g.dev_id);
        for (auto& gs : impl_->tp_gdp_states[(size_t)r]) {
            if (gs.q_conv) cudaMemsetAsync(gs.q_conv, 0, q_b, g.stream);
            if (gs.k_conv) cudaMemsetAsync(gs.k_conv, 0, k_b, g.stream);
            if (gs.v_conv) cudaMemsetAsync(gs.v_conv, 0, v_b, g.stream);
            if (gs.ssm)    cudaMemsetAsync(gs.ssm,    0, s_b, g.stream);
        }
        if (impl_->mtp.loaded) impl_->tp_mtp[(size_t)r].pos = 0;
    }
    if (impl_->mtp.loaded) impl_->mtp.pos = 0;
    for (int r = 0; r < TP; ++r) {
        cudaSetDevice(impl_->gpus[(size_t)r].dev_id);
        cudaStreamSynchronize(impl_->gpus[(size_t)r].stream);
    }
}

bool NcEngine::tp_save_prefix_checkpoint() {
    std::string err;
    if (cur_pos_ <= 0 || (int)active_tokens_.size() != cur_pos_) return false;
    if ((int)impl_->prefix_kv.kv_tokens.size() < cur_pos_) return false;
    for (int i = 0; i < cur_pos_; ++i) {
        int t = active_tokens_[(size_t)i];
        if (t < 0 || impl_->prefix_kv.kv_tokens[(size_t)i] != t) return false;
    }
    if (impl_->mtp.loaded && (impl_->mtp.pos < 0 || impl_->mtp.pos > (int)impl_->prefix_kv.mtp_kv_tokens.size())) {
        return false;
    }

    const int TP = impl_->tp_size;
    const int l_gdp_h = impl_->tp_local_gdp_h;
    const size_t q_b = (size_t)l_gdp_h * cfg_.gdp_qk_head_dim * 3 * 2;
    const size_t k_b = (size_t)l_gdp_h * cfg_.gdp_num_householder * cfg_.gdp_qk_head_dim * 3 * 2;
    const size_t v_b = (size_t)l_gdp_h * cfg_.gdp_num_householder * cfg_.gdp_v_head_dim * 3 * 2;
    const size_t s_b = (size_t)l_gdp_h * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);

    Impl::PrefixCheckpoint cp;
    cp.pos = cur_pos_;
    cp.mtp_pos = impl_->mtp.loaded ? impl_->mtp.pos : 0;
    cp.tokens = active_tokens_;
    if (impl_->mtp.loaded && cp.mtp_pos > 0) {
        cp.mtp_tokens.assign(impl_->prefix_kv.mtp_kv_tokens.begin(),
                             impl_->prefix_kv.mtp_kv_tokens.begin() + cp.mtp_pos);
    }
    cp.tp_gdp.assign((size_t)TP, std::vector<Impl::GdpLayerSnap>((size_t)cfg_.num_gdp_layers));
    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        for (int gi = 0; gi < cfg_.num_gdp_layers; ++gi) {
            const auto& gs = impl_->tp_gdp_states[(size_t)r][(size_t)gi];
            auto& snap = cp.tp_gdp[(size_t)r][(size_t)gi];
            snap.q_conv.resize(q_b); snap.k_conv.resize(k_b); snap.v_conv.resize(v_b); snap.ssm.resize(s_b);
            NC_CUDA_CHECK(cudaMemcpyAsync(snap.q_conv.data(), gs.q_conv, q_b, cudaMemcpyDeviceToHost, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(snap.k_conv.data(), gs.k_conv, k_b, cudaMemcpyDeviceToHost, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(snap.v_conv.data(), gs.v_conv, v_b, cudaMemcpyDeviceToHost, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(snap.ssm.data(),    gs.ssm,    s_b, cudaMemcpyDeviceToHost, g.stream));
        }
    }
    auto& g0 = impl_->gpus[0];
    NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
    cp.saved_last_h.resize((size_t)cfg_.dim);
    NC_CUDA_CHECK(cudaMemcpyAsync(cp.saved_last_h.data(), g0.d_saved_last_h, (size_t)cfg_.dim * 2u, cudaMemcpyDeviceToHost, g0.stream));

    for (int r = 0; r < TP; ++r) {
        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[(size_t)r].dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(impl_->gpus[(size_t)r].stream));
    }

    for (auto& existing : impl_->checkpoints) {
        if (existing.pos == cp.pos && existing.tokens == cp.tokens) { existing = std::move(cp); return true; }
    }
    if (impl_->checkpoints.size() >= Impl::kMaxCheckpoints) impl_->checkpoints.erase(impl_->checkpoints.begin());
    impl_->checkpoints.push_back(std::move(cp));
    return true;
}

int NcEngine::tp_reuse_prefix(const int* token_ids, int prompt_len, std::string& err) {
    if (!token_ids || prompt_len <= 1) { reset_state(); return 0; }
    const int max_match = prompt_len - 1;
    if (cur_pos_ > 0 && cur_pos_ <= max_match &&
        (int)active_tokens_.size() == cur_pos_ &&
        (int)impl_->prefix_kv.kv_tokens.size() >= cur_pos_ &&
        (!impl_->mtp.loaded || (impl_->mtp.pos >= 0 && impl_->mtp.pos <= (int)impl_->prefix_kv.mtp_kv_tokens.size()))) {
        bool match = true;
        for (int i = 0; i < cur_pos_; ++i) {
            if (active_tokens_[(size_t)i] < 0 || active_tokens_[(size_t)i] != token_ids[i] ||
                impl_->prefix_kv.kv_tokens[(size_t)i] != token_ids[i]) { match = false; break; }
        }
        if (match) return cur_pos_;
    }

    const int best_idx = impl_->prefix_kv.find_best_checkpoint_idx(
        token_ids, max_match, impl_->mtp.loaded, impl_->checkpoints);
    const Impl::PrefixCheckpoint* best = (best_idx >= 0) ? &impl_->checkpoints[(size_t)best_idx] : nullptr;
    if (!best || (int)best->tp_gdp.size() != impl_->tp_size) { reset_state(); return 0; }

    const int TP = impl_->tp_size;
    const int l_gdp_h = impl_->tp_local_gdp_h;
    const size_t q_b = (size_t)l_gdp_h * cfg_.gdp_qk_head_dim * 3 * 2;
    const size_t k_b = (size_t)l_gdp_h * cfg_.gdp_num_householder * cfg_.gdp_qk_head_dim * 3 * 2;
    const size_t v_b = (size_t)l_gdp_h * cfg_.gdp_num_householder * cfg_.gdp_v_head_dim * 3 * 2;
    const size_t s_b = (size_t)l_gdp_h * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);

    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        if (cudaSetDevice(g.dev_id) != cudaSuccess) { reset_state(); return -1; }
        for (int gi = 0; gi < cfg_.num_gdp_layers; ++gi) {
            auto& gs = impl_->tp_gdp_states[(size_t)r][(size_t)gi];
            const auto& snap = best->tp_gdp[(size_t)r][(size_t)gi];
            cudaMemcpyAsync(gs.q_conv, snap.q_conv.data(), q_b, cudaMemcpyHostToDevice, g.stream);
            cudaMemcpyAsync(gs.k_conv, snap.k_conv.data(), k_b, cudaMemcpyHostToDevice, g.stream);
            cudaMemcpyAsync(gs.v_conv, snap.v_conv.data(), v_b, cudaMemcpyHostToDevice, g.stream);
            cudaMemcpyAsync(gs.ssm,    snap.ssm.data(),    s_b, cudaMemcpyHostToDevice, g.stream);
        }
        cudaMemcpyAsync(g.d_saved_last_h, best->saved_last_h.data(), (size_t)cfg_.dim * 2u, cudaMemcpyHostToDevice, g.stream);
    }
    for (int r = 0; r < TP; ++r) {
        cudaSetDevice(impl_->gpus[(size_t)r].dev_id);
        if (cudaStreamSynchronize(impl_->gpus[(size_t)r].stream) != cudaSuccess) {
            err = "tp_reuse_prefix CUDA error";
            reset_state();
            return -1;
        }
    }
    cur_pos_ = best->pos;
    if (impl_->mtp.loaded) {
        impl_->mtp.pos = best->mtp_pos;
        for (int r = 0; r < TP; ++r) impl_->tp_mtp[(size_t)r].pos = best->mtp_pos;
    }
    active_tokens_ = best->tokens;
    if (impl_->suffix_drafter) { impl_->suffix_drafter->reset(); impl_->suffix_synced_len = 0; }
    impl_->mtp_accept_ema = 0.70;
    impl_->mtp_eff_depth = opts_.mtp_depth;
    impl_->mtp_cooldown = 0;
    return best->pos;
}

// ---- Per-rank mixer helpers for TP mode ----
void NcEngine::tp_enqueue_gdp_rank(int r, int b, const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int T,
                                   const NcTpProducerAr* ar_out, bool input_act_ready) {
    auto& g = impl_->gpus[(size_t)r];
    auto& bw = impl_->tp_blocks[(size_t)r][(size_t)b];
    const auto& w = bw.gdp;
    auto& st = impl_->tp_gdp_states[(size_t)r][(size_t)bw.spec.gdp_idx];
    const int lh = impl_->tp_local_gdp_h;
    const int dq = lh * cfg_.gdp_qk_head_dim;
    const int dk = lh * cfg_.gdp_num_householder * cfg_.gdp_qk_head_dim;
    const int dv = lh * cfg_.gdp_num_householder * cfg_.gdp_v_head_dim;
    const int dg = lh * cfg_.gdp_v_head_dim;
    const int dd = lh;
    const int db = lh * cfg_.gdp_num_householder;

    const __nv_bfloat16* p_q = g.d_gdp_q;
    const __nv_bfloat16* p_k = g.d_gdp_k;
    const __nv_bfloat16* p_v = g.d_gdp_v;
    const __nv_bfloat16* p_g = g.d_gdp_gate;
    const __nv_bfloat16* p_d = g.d_gdp_decay;
    const __nv_bfloat16* p_b = g.d_gdp_beta;

    nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems,
              nullptr, input_act_ready);
    if (T == 1) {
        p_q = g.d_gdp_fused;
        p_k = p_q + dq;
        p_v = p_k + dk;
        p_g = p_v + dv;
        p_d = p_g + dg;
        p_b = p_d + dd;
    } else {
        nc_split_6_bf16(g.d_gdp_fused,
                        g.d_gdp_q, dq, g.d_gdp_k, dk, g.d_gdp_v, dv,
                        g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
    }

    const bool rec = impl_->record_gdp_hist && (T <= 6) && (st.ssm_hist != nullptr);
    const bool gdp_t1_fused_ok =
        (T == 1) && !rec && !cfg_.gdp_hh_outer &&
        cfg_.gdp_qk_head_dim == 128 && cfg_.gdp_v_head_dim == 64 && cfg_.gdp_num_householder == 3;
    if (gdp_t1_fused_ok) {
        nc_gdp_t1_fused(p_q, g.d_gdp_q_c, w.q_conv1d,
                        p_k, g.d_gdp_k_c, w.k_conv1d,
                        p_v, g.d_gdp_v_c, w.v_conv1d,
                        p_d, p_b, w.A_log, w.dt_bias, st.ssm,
                        p_g, w.o_norm, g.d_gdp_onorm,
                        lh, cfg_.gdp_decay_lower_bound, cfg_.norm_eps, g.stream);
    } else {
        nc_gdp_conv1d_silu_qkv(p_q, g.d_gdp_q_c, st.q_conv, w.q_conv1d, dq,
                               p_k, g.d_gdp_k_c, st.k_conv, w.k_conv1d, dk,
                               p_v, g.d_gdp_v_c, st.v_conv, w.v_conv1d, dv,
                               T, g.stream,
                               rec ? st.q_conv_hist : nullptr,
                               rec ? st.k_conv_hist : nullptr,
                               rec ? st.v_conv_hist : nullptr);

        static const int env_wy_min_t = []() {
            const char* e = std::getenv("STRATA_NC_GDP_WY_MIN_T");
            return (e && *e) ? std::atoi(e) : -1;
        }();
        const int wy_min_t = (env_wy_min_t >= 0) ? env_wy_min_t : 2048;
        const bool use_wy = (T >= wy_min_t && !rec && g.d_gdp_wy != nullptr &&
                             cfg_.gdp_qk_head_dim == 128 && cfg_.gdp_v_head_dim == 64 &&
                             cfg_.gdp_num_householder == 3);
        if (!use_wy ||
            !nc_gdp_wy_prefill(g.cublas, g.d_gdp_wy, g.gdp_wy_bytes,
                               g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                               p_d, p_b, w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                               T, lh, cfg_.gdp_decay_lower_bound, g.stream,
                               cfg_.is_gguf, cfg_.gdp_hh_outer)) {
            nc_gdp_recurrence(g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                              p_d, p_b, w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                              T, lh, cfg_.gdp_qk_head_dim, cfg_.gdp_v_head_dim,
                              cfg_.gdp_num_householder, cfg_.gdp_decay_lower_bound, g.stream,
                              rec ? st.ssm_hist : nullptr, cfg_.is_gguf, cfg_.gdp_hh_outer);
        }

        nc_gdp_o_norm_gated(g.d_gdp_o, p_g, w.o_norm, g.d_gdp_onorm,
                            T, lh, cfg_.gdp_v_head_dim, cfg_.norm_eps, g.stream, nullptr);
    }
    nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems, ar_out);
}

void NcEngine::tp_enqueue_dsa_rank(int r, int b, bool is_mtp,
                                   const __nv_bfloat16* x_in, __nv_bfloat16* x_out,
                                   int pos_start, int T,
                                   const int32_t* d_pos, bool force_sparse, int seq_bucket,
                                   const NcTpProducerAr* ar_out, bool input_act_ready) {
    auto& g = impl_->gpus[(size_t)r];
    const auto& d = is_mtp ? impl_->tp_mtp[(size_t)r].dsa : impl_->tp_blocks[(size_t)r][(size_t)b].dsa;
    auto& c = is_mtp ? impl_->tp_mtp[(size_t)r].cache
                     : impl_->tp_dsa_caches[(size_t)r][(size_t)impl_->tp_blocks[(size_t)r][(size_t)b].spec.dsa_idx];
    const int l_nh    = impl_->tp_local_dsa_h;
    const int q_dim   = l_nh * cfg_.head_dim;
    const int kv_dim  = cfg_.n_kv_heads * cfg_.head_dim;
    const int idx_k_d = cfg_.dsa_head_dim;
    const int idx_w_d = cfg_.dsa_n_heads;

    const __nv_bfloat16* p_q  = g.d_dsa_q;
    const __nv_bfloat16* p_k  = g.d_dsa_k;
    const __nv_bfloat16* p_v  = g.d_dsa_v;
    const __nv_bfloat16* p_ik = g.d_idx_k;
    const __nv_bfloat16* p_iw = g.d_idx_w;

    nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems,
              nullptr, input_act_ready);
    if (T == 1) {
        p_q  = g.d_dsa_fused;
        p_k  = p_q  + q_dim;
        p_v  = p_k  + kv_dim;
        p_ik = p_v  + kv_dim;
        p_iw = p_ik + idx_k_d;
    } else {
        nc_split_5_bf16(g.d_dsa_fused,
                        g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim,
                        g.d_idx_k, idx_k_d, g.d_idx_w, idx_w_d, T, g.stream);
    }

    nc_kv_cache_append(p_k, p_v, c.k_cache, c.v_cache, pos_start, T, cfg_.head_dim, g.stream, c.kv_type, d_pos);
    nc_layernorm_bf16(p_ik, d.idx_k_norm_w, d.idx_k_norm_b, g.d_idx_kn, T, idx_k_d, cfg_.dsa_norm_eps, g.stream);
    nc_idx_k_cache_append(g.d_idx_kn, c.idx_k_cache, pos_start, T, idx_k_d, g.stream, d_pos);

    const bool is_sparse = d_pos ? force_sparse : (pos_start + T > cfg_.dsa_topk);
    const int32_t* sparse_ptr = nullptr;
    if (is_sparse) {
        nc_layernorm_bf16(x_in, d.idx_q_norm_w, d.idx_q_norm_b, g.d_idx_qin, T, cfg_.dim, cfg_.dsa_norm_eps, g.stream, nullptr);
        nc_linear(g.cublas, g.d_idx_qin, d.idx_wq_b, g.d_idx_q, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
        const int idx_q_stride = idx_w_d * idx_k_d;
        if (d_pos) {
            nc_dsa_indexer_topk(g.d_idx_q, p_iw, c.idx_k_cache, g.d_idx_scores, g.d_idx_topk,
                                pos_start, T, idx_w_d, idx_k_d, cfg_.dsa_topk,
                                g.stream, g.d_idx_topk_scratch, false, false, d_pos, seq_bucket);
        } else {
            for (int t0 = 0; t0 < T; t0 += GpuCtx::IDX_TILE) {
                const int tc = std::min(GpuCtx::IDX_TILE, T - t0);
                nc_dsa_indexer_topk(g.d_idx_q + (size_t)t0 * idx_q_stride,
                                    p_iw + (size_t)t0 * idx_w_d,
                                    c.idx_k_cache, g.d_idx_scores,
                                    g.d_idx_topk + (size_t)t0 * cfg_.dsa_topk,
                                    pos_start + t0, tc, idx_w_d, idx_k_d, cfg_.dsa_topk,
                                    g.stream, g.d_idx_topk_scratch, nc_wmma_tc_ok(g.sm_version));
            }
        }
        sparse_ptr = g.d_idx_topk;
    }

    nc_mqa_attention(p_q, c.k_cache, c.v_cache, sparse_ptr, cfg_.dsa_topk,
                     g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml,
                     pos_start, T, l_nh, cfg_.head_dim, g.stream, nullptr, c.kv_type,
                     nc_wmma_tc_ok(g.sm_version), d_pos);
    nc_linear(g.cublas, g.d_dsa_o, d.wo, x_out, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems, ar_out);
}

// Enqueue the entire 40-layer trunk + final norm + optional LM head on rank `r` (used for Whole-Pass CUDA Graph capture!)
void NcEngine::tp_enqueue_whole_trunk_rank(int r, int T, bool is_sparse, int seq_bucket, int lm_mode) {
    auto& g = impl_->gpus[(size_t)r];
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    const int E = cfg_.num_experts;
    const int K = cfg_.num_experts_per_tok;
    const int l_dense_I = impl_->tp_local_dense_I;
    const int l_sh_I    = impl_->tp_local_sh_I;
    const int l_V       = impl_->tp_local_V;
    const int e0        = impl_->tp_exp_start[(size_t)r];
    const int e1        = impl_->tp_exp_end[(size_t)r];
    const bool pb       = cfg_.is_gguf;

    nc_embed_to_wide_streams(g.d_emb_in, g.d_streams, T, H, R, g.stream);

    const int n_blocks = cfg_.num_blocks();
    for (int b = 0; b < n_blocks; ++b) {
        auto& bw = impl_->tp_blocks[(size_t)r][(size_t)b];
        const auto& spec = bw.spec;

        if (spec.ffn == FfnKind::MOE) {
            nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                 bw.moe.shortcut_pre_norm, g.d_shortcut,
                                 T, H, R, cfg_.norm_eps, g.stream, pb, nullptr);
            impl_->queue_moe_router_direct(g, bw.moe, cfg_, g.d_shortcut, T, nullptr);
        }

        nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                             bw.attn_norm, g.d_normed,
                             T, H, R, cfg_.norm_eps, g.stream, pb, nullptr);
        if (spec.mixer == MixerKind::GDP) {
            tp_enqueue_gdp_rank(r, b, g.d_normed, g.d_mixer_out, T);
        } else {
            tp_enqueue_dsa_rank(r, b, false, g.d_normed, g.d_mixer_out, 0, T, g.d_pos, is_sparse, seq_bucket);
        }
        impl_->tp_ar.launch_fast_bf16(r, g.d_mixer_out, (int64_t)T * H, g.stream);
        nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                      bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                      cfg_.wide_max_forget, T, H, R, g.stream, pb);

        if (spec.ffn == FfnKind::DENSE) {
            nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                 bw.ffn_norm, g.d_ffn_in,
                                 T, H, R, cfg_.norm_eps, g.stream, pb, nullptr);
            nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)T * l_dense_I, cfg_.clamp_scale, g.stream, nullptr, l_dense_I);
            nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            impl_->tp_ar.launch_fast_bf16(r, g.d_ffn_out, (int64_t)T * H, g.stream);
            nc_wide_write(g.d_streams, g.d_ffn_out, nullptr,
                          bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                          cfg_.wide_max_forget, T, H, R, g.stream, pb);
        } else if (spec.ffn == FfnKind::MOE) {
            auto& m = bw.moe;
            nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                 bw.ffn_norm, g.d_ffn_in,
                                 T, H, R, cfg_.norm_eps, g.stream, pb, nullptr);
            nc_linear(g.cublas, g.d_ffn_in, m.shared_w1, g.d_shared_inter, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)T * l_sh_I, cfg_.clamp_scale, g.stream, nullptr, l_sh_I);
            nc_linear(g.cublas, g.d_shared_inter, m.shared_w2, g.d_shared_out, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);

            const size_t eb_total = m.eb.total();
            const size_t off_s1   = m.eb.w1_packed;
            const size_t off_w2   = off_s1 + m.eb.w1_scale;
            const size_t off_s2   = off_w2 + m.eb.w2_packed;
            if (T == 1) {
                nc_mxfp4_experts_gpu_direct_t1(
                    g.d_latent_in, m.d_expert_pool, eb_total, off_s1, off_w2, off_s2,
                    g.d_topk_ids, g.d_topk_wts, g.d_moe_inter, g.d_latent_accum,
                    E, K, L, I, cfg_.clamp_scale, g.stream, e0, e1);
            } else {
                nc_mxfp4_experts_gpu_direct_small(
                    g.d_latent_in, m.d_expert_pool, eb_total, off_s1, off_w2, off_s2,
                    g.d_topk_ids, g.d_topk_wts, g.d_groups, g.d_task_tok, g.d_task_wt,
                    g.d_moe_inter, g.d_latent_accum,
                    T, E, K, L, I, cfg_.clamp_scale, g.stream, e0, e1);
            }
            // ONE fused AllReduce for [latent_accum (T*768 f32) | shared_out (T*3072 bf16)]!
            impl_->tp_ar.launch_fast_f32_bf16(r, g.d_latent_accum, (int64_t)T * L,
                                              g.d_shared_out, (int64_t)T * H, g.stream);
            nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.latent_norm, g.d_latent_normed, T, L, cfg_.norm_eps, g.stream, nullptr);
            nc_linear(g.cublas, g.d_latent_normed, m.up_proj, g.d_routed_out, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                          bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                          cfg_.wide_max_forget, T, H, R, g.stream, pb);
        }
    }

    nc_wide_read_rmsnorm(g.d_streams, g.d_readout_logit, g.d_final_norm_w, g.d_final_h,
                         T, H, R, cfg_.norm_eps, g.stream, pb, nullptr);
    const __nv_bfloat16* last_h = g.d_final_h + (size_t)(T - 1) * H;

    if (lm_mode == 1) {
        nc_linear_f32(g.cublas, last_h, g.output_w, g.d_logits, 1, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
        nc_argmax_f32(g.d_logits, l_V, g.d_argmax_id, g.d_argmax_val, g.stream);
    } else if (lm_mode == 2) {
        nc_linear_f32(g.cublas, g.d_final_h, g.output_w, g.d_logits, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
        for (int i = 0; i < T; ++i) {
            nc_argmax_f32(g.d_logits + (size_t)i * l_V, l_V, g.d_argmax_id + i, g.d_argmax_val + i, g.stream);
        }
    } else if (lm_mode == 3) {
        nc_linear_f32(g.cublas, g.d_final_h, g.output_w, g.d_logits, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
    }
}

// Helper: build EP=4 prefill GpuExpertGroup lists on host from GPU 0's router output and run TC MXFP4 in parallel on all GPUs
void NcEngine::tp_dispatch_and_run_moe_prefill(int b, bool is_mtp, int T) {
    const int TP = impl_->tp_size;
    const int E = cfg_.num_experts;
    const int K = cfg_.num_experts_per_tok;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;

    auto& g0 = impl_->gpus[0];
    cudaSetDevice(g0.dev_id);
    cudaEventSynchronize(g0.ev_router);

    for (int e = 0; e < E; ++e) impl_->gpu_buckets[(size_t)e].clear();
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            int e = g0.h_topk_ids[t * K + k];
            if (e >= 0 && e < E) {
                impl_->gpu_buckets[(size_t)e].push_back({t, g0.h_topk_wts[t * K + k]});
                stats_.total_expert_lookups++;
                stats_.vram_expert_hits++;
            }
        }
    }

    const size_t max_g = (T >= 32 && nc_wmma_tc_ok(g0.sm_version)) ? 64u : 8u;
    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        auto& m = is_mtp ? impl_->tp_mtp[(size_t)r].moe : impl_->tp_blocks[(size_t)r][(size_t)b].moe;
        const int e0 = impl_->tp_exp_start[(size_t)r];
        const int e1 = impl_->tp_exp_end[(size_t)r];
        const int e_res_end = m.tp_spill_count > 0 ? e0 + m.tp_spill_keep : e1;

        cudaSetDevice(g.dev_id);
        if (g.h2d_groups_pending) {
            cudaEventSynchronize(g.ev_h2d_groups);
            g.h2d_groups_pending = false;
        }
        // All grouped launches accumulate atomically into latent_accum; clear it first (the CUDA TC path
        // in the prototype assumed a fresh buffer here, while the scalar HIP path requires zero init).
        cudaMemsetAsync(g.d_latent_accum, 0, (size_t)T * (size_t)L * sizeof(float), g.stream);
        int n_groups = 0, tok_off = 0;
        for (int e = e0; e < e_res_end; ++e) {
            const auto& bk = impl_->gpu_buckets[(size_t)e];
            if (bk.empty()) continue;
            const int slot = e - e0;
            for (size_t off = 0; off < bk.size(); off += max_g) {
                const int cnt = (int)std::min(max_g, bk.size() - off);
                GpuExpertGroup& grp = g.h_groups[n_groups++];
                grp.w1_packed  = m.gpu_w1_p(slot, m.eb);
                grp.w1_scale   = m.gpu_w1_s(slot, m.eb);
                grp.w2_packed  = m.gpu_w2_p(slot, m.eb);
                grp.w2_scale   = m.gpu_w2_s(slot, m.eb);
                grp.tok_offset = tok_off;
                grp.count      = cnt;
                for (int j = 0; j < cnt; ++j) {
                    g.h_task_tok[tok_off + j] = bk[off + (size_t)j].first;
                    g.h_task_wt[tok_off + j]  = bk[off + (size_t)j].second;
                }
                tok_off += cnt;
            }
        }
        if (n_groups > 0) {
            cudaMemcpyAsync(g.d_groups,   g.h_groups,   (size_t)n_groups * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, g.stream);
            cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)tok_off  * sizeof(int32_t),        cudaMemcpyHostToDevice, g.stream);
            cudaMemcpyAsync(g.d_task_wt,  g.h_task_wt,  (size_t)tok_off  * sizeof(float),          cudaMemcpyHostToDevice, g.stream);
            cudaEventRecord(g.ev_h2d_groups, g.stream);
            g.h2d_groups_pending = true;
            nc_mxfp4_experts_gpu_grouped(
                g.d_latent_in, g.d_groups, n_groups, g.d_task_tok, g.d_task_wt,
                g.d_moe_inter, g.d_latent_accum, L, I, cfg_.clamp_scale,
                g.stream, nc_wmma_tc_ok(g.sm_version));
        }
        if (m.tp_spill_count > 0) {
            const size_t eb_total = m.eb.total();
            const int stage = std::max(1, m.tp_spill_stage);
            int next_e = e_res_end;
            while (next_e < e1) {
                std::vector<int> chosen;
                while (next_e < e1 && (int)chosen.size() < stage) {
                    const int e = next_e++;
                    if (!impl_->gpu_buckets[(size_t)e].empty()) chosen.push_back(e);
                }
                if (chosen.empty()) continue;
                if (g.h2d_groups_pending) {
                    cudaEventSynchronize(g.ev_h2d_groups);
                    g.h2d_groups_pending = false;
                }
                int s_ng = 0, s_off = 0;
                for (size_t si = 0; si < chosen.size(); ++si) {
                    const int e = chosen[si];
                    const int idx = e - e0;
                    const int slot = m.tp_spill_keep + (int)si;
                    cudaMemcpyAsync(m.gpu_slot_base(slot, m.eb),
                                    m.tp_host_spill + (size_t)(idx - m.tp_spill_keep) * eb_total,
                                    eb_total, cudaMemcpyHostToDevice, g.stream);
                    const auto& bk = impl_->gpu_buckets[(size_t)e];
                    for (size_t off = 0; off < bk.size(); off += max_g) {
                        const int cnt = (int)std::min(max_g, bk.size() - off);
                        GpuExpertGroup& grp = g.h_groups[s_ng++];
                        grp.w1_packed  = m.gpu_w1_p(slot, m.eb);
                        grp.w1_scale   = m.gpu_w1_s(slot, m.eb);
                        grp.w2_packed  = m.gpu_w2_p(slot, m.eb);
                        grp.w2_scale   = m.gpu_w2_s(slot, m.eb);
                        grp.tok_offset = s_off;
                        grp.count      = cnt;
                        for (int j = 0; j < cnt; ++j) {
                            g.h_task_tok[s_off + j] = bk[off + (size_t)j].first;
                            g.h_task_wt[s_off + j]  = bk[off + (size_t)j].second;
                        }
                        s_off += cnt;
                    }
                }
                if (s_ng > 0) {
                    cudaMemcpyAsync(g.d_groups,   g.h_groups,   (size_t)s_ng * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)s_off * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt,  g.h_task_wt,  (size_t)s_off * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                    cudaEventRecord(g.ev_h2d_groups, g.stream);
                    g.h2d_groups_pending = true;
                    nc_mxfp4_experts_gpu_grouped(
                        g.d_latent_in, g.d_groups, s_ng, g.d_task_tok, g.d_task_wt,
                        g.d_moe_inter, g.d_latent_accum, L, I, cfg_.clamp_scale,
                        g.stream, false);
                }
            }
            // Prefill reused the staging slots for other spilled experts; invalidate the decode cache.
            std::fill(m.tp_stage_expert.begin(), m.tp_stage_expert.end(), -1);
            m.tp_stage_next = 0;
        }
    }
}

// ---- Batched MTP forward across all TP ranks (T=1 drafting in CUDA graph, or T>=1 prefill KV catchup!) ----
bool NcEngine::tp_run_mtp_batch(const int* tok_ids, int prev_h_mode, int T,
                                bool run_draft_argmax, int* out_pred_id,
                                bool is_speculative_draft, std::string& err,
                                int prev_h_row_offset) {
    if (T <= 0) return true;
    const int TP = impl_->tp_size;
    const int H = cfg_.dim;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    const int E = cfg_.num_experts;
    const int K = cfg_.num_experts_per_tok;
    const int l_sh_I = impl_->tp_local_sh_I;
    const int l_V    = impl_->tp_local_V;
    const int mtp_pos = impl_->mtp.pos;
    const bool has_sc = (impl_->tp_mtp[0].moe.shortcut_pre_norm != nullptr) && cfg_.mtp_shortcut_moe;

    impl_->prefix_kv.on_mtp_write(mtp_pos, tok_ids, T, is_speculative_draft, impl_->checkpoints);
    const int pslot = impl_->pos_ring_cur;
    const int emb_slots = (opts_.max_chunk >= 48) ? 8 : ((opts_.max_chunk >= 24) ? 4 : 1);
    uint16_t* emb_dst = (T <= 6 && emb_slots > 1)
        ? (impl_->h_emb_stage + (size_t)(pslot & (emb_slots - 1)) * 6u * (size_t)H)
        : impl_->h_emb_stage;
    impl_->stage_token_embeddings(tok_ids, T, H, cfg_.vocab_size, emb_dst);

    // Fast path: T <= 5 MTP draft / catchup inside ONE Whole-Step CUDA Graph per GPU!
    if (T <= 5 && impl_->seg_graphs_on && prev_h_row_offset <= 5) {
        const bool is_sparse = (mtp_pos + T > cfg_.dsa_topk);
        const int seq_bucket = is_sparse ? std::min(opts_.max_ctx, ((mtp_pos + T + 4095) / 4096) * 4096) : 0;
        const uint64_t key = (2ULL << 60)
                           | ((uint64_t)prev_h_mode << 0)
                           | ((uint64_t)(run_draft_argmax ? 1 : 0) << 3)
                           | ((uint64_t)(is_sparse ? 1 : 0) << 4)
                           | ((uint64_t)T << 5)
                           | ((uint64_t)prev_h_row_offset << 8)
                           | ((uint64_t)(seq_bucket >> 12) << 16);

        bool need_capture = (impl_->gpus[0].seg_graphs.find(key) == impl_->gpus[0].seg_graphs.end());
        if (need_capture) {
            for (int r = 0; r < TP; ++r) {
                auto& g = impl_->gpus[(size_t)r];
                auto& m = impl_->tp_mtp[(size_t)r];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                NC_CUDA_CHECK(cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeRelaxed));
                const __nv_bfloat16* prev_h = (prev_h_mode == 0) ? g.d_saved_last_h
                                            : ((prev_h_mode == 1) ? (g.d_final_h + (size_t)prev_h_row_offset * H) : g.d_mtp_x);
                nc_rmsnorm_bf16(g.d_emb_in, m.norm_e, g.d_normed, T, H, cfg_.norm_eps, g.stream);
                nc_rmsnorm_bf16(prev_h, m.norm_h, g.d_ffn_in, T, H, cfg_.norm_eps, g.stream);
                nc_concat_bf16(g.d_normed, g.d_ffn_in, g.d_mtp_concat, T, H, g.stream);
                nc_linear(g.cublas, g.d_mtp_concat, m.linear, g.d_mtp_x, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                cudaMemcpyAsync(g.d_mtp_res, g.d_mtp_x, (size_t)T * H * 2u, cudaMemcpyDeviceToDevice, g.stream);
                nc_rmsnorm_bf16(g.d_mtp_x, m.attn_norm, g.d_normed, T, H, cfg_.norm_eps, g.stream);
                if (has_sc) {
                    nc_rmsnorm_bf16(g.d_mtp_res, m.moe.shortcut_pre_norm, g.d_shortcut, T, H, cfg_.norm_eps, g.stream);
                    impl_->queue_moe_router_direct(g, m.moe, cfg_, g.d_shortcut, T, nullptr);
                }
                tp_enqueue_dsa_rank(r, 0, true, g.d_normed, g.d_mixer_out, 0, T, g.d_mtp_pos, is_sparse, seq_bucket);
                impl_->tp_ar.launch_fast_bf16(r, g.d_mixer_out, (int64_t)T * H, g.stream);
                nc_add_bf16(g.d_mtp_res, g.d_mixer_out, g.d_mtp_res, (int64_t)T * H, g.stream);
                nc_rmsnorm_bf16(g.d_mtp_res, m.ffn_norm, g.d_ffn_in, T, H, cfg_.norm_eps, g.stream);
                if (!has_sc) impl_->queue_moe_router_direct(g, m.moe, cfg_, g.d_ffn_in, T, nullptr);
                nc_linear(g.cublas, g.d_ffn_in, m.moe.shared_w1, g.d_shared_inter, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)T * l_sh_I, cfg_.clamp_scale, g.stream, nullptr, l_sh_I);
                nc_linear(g.cublas, g.d_shared_inter, m.moe.shared_w2, g.d_shared_out, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                const size_t eb_total = m.moe.eb.total(), off_s1 = m.moe.eb.w1_packed, off_w2 = off_s1 + m.moe.eb.w1_scale, off_s2 = off_w2 + m.moe.eb.w2_packed;
                if (T == 1) {
                    nc_mxfp4_experts_gpu_direct_t1(
                        g.d_latent_in, m.moe.d_expert_pool, eb_total, off_s1, off_w2, off_s2,
                        g.d_topk_ids, g.d_topk_wts, g.d_moe_inter, g.d_latent_accum,
                        E, K, L, I, cfg_.clamp_scale, g.stream,
                        impl_->tp_exp_start[(size_t)r], impl_->tp_exp_end[(size_t)r]);
                } else {
                    nc_mxfp4_experts_gpu_direct_small(
                        g.d_latent_in, m.moe.d_expert_pool, eb_total, off_s1, off_w2, off_s2,
                        g.d_topk_ids, g.d_topk_wts, g.d_groups, g.d_task_tok, g.d_task_wt,
                        g.d_moe_inter, g.d_latent_accum, T, E, K, L, I, cfg_.clamp_scale, g.stream,
                        impl_->tp_exp_start[(size_t)r], impl_->tp_exp_end[(size_t)r]);
                }
                impl_->tp_ar.launch_fast_f32_bf16(r, g.d_latent_accum, (int64_t)T * L, g.d_shared_out, (int64_t)T * H, g.stream);
                nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.moe.latent_norm, g.d_latent_normed, T, L, cfg_.norm_eps, g.stream, nullptr);
                nc_linear(g.cublas, g.d_latent_normed, m.moe.up_proj, g.d_routed_out, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                nc_add_bf16(g.d_routed_out, g.d_shared_out, g.d_ffn_out, (int64_t)T * H, g.stream);
                nc_add_bf16(g.d_mtp_res, g.d_ffn_out, g.d_mtp_res, (int64_t)T * H, g.stream);
                if (run_draft_argmax) {
                    nc_rmsnorm_bf16(g.d_mtp_res + (size_t)(T - 1) * H, m.final_norm, g.d_final_h, 1, H, cfg_.norm_eps, g.stream);
                    if (g.draft_head_mode == 4 && g.d_draft_head_q != nullptr) {
                        nc_draft_head_q4_gemv_f32(g.d_final_h, g.d_draft_head_q, g.d_draft_head_s, g.d_act_q8, g.d_logits, l_V, H, g.stream);
                    } else if (g.draft_head_mode == 8 && g.d_draft_head_q != nullptr) {
                        nc_draft_head_q8_gemv_f32(g.d_final_h, reinterpret_cast<const int8_t*>(g.d_draft_head_q), g.d_draft_head_s, g.d_act_q8, g.d_logits, l_V, H, g.stream);
                    } else {
                        nc_linear_f32(g.cublas, g.d_final_h, g.output_w, g.d_logits, 1, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                    }
                    nc_argmax_f32(g.d_logits, l_V, g.d_argmax_id, g.d_argmax_val, g.stream);
                }
                NC_CUDA_CHECK(cudaStreamEndCapture(g.stream, &graph));
                NC_CUDA_CHECK(cudaGraphInstantiateWithFlags(&exec, graph, 0));
                cudaGraphDestroy(graph);
                g.seg_graphs.emplace(key, exec);
            }
        }

        impl_->pos_ring_cur = (pslot + 1) & 31;
        impl_->h_pos_ring[pslot] = mtp_pos;

        cudaError_t r_errs[4] = {};
        impl_->tp_pool.run([&](int r) {
            auto& g = impl_->gpus[(size_t)r];
            cudaError_t ce = cudaMemcpyAsync(g.d_emb_in, emb_dst, (size_t)T * H * 2u, cudaMemcpyHostToDevice, g.stream);
            if (ce == cudaSuccess) ce = cudaMemcpyAsync(g.d_mtp_pos, impl_->h_pos_ring + pslot, sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
            if (ce == cudaSuccess) ce = cudaGraphLaunch(g.seg_graphs[key], g.stream);
            if (ce == cudaSuccess && run_draft_argmax) {
                ce = cudaMemcpyAsync(g.h_argmax_id,  g.d_argmax_id,  sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
                if (ce == cudaSuccess) ce = cudaMemcpyAsync(g.h_argmax_val, g.d_argmax_val, sizeof(float), cudaMemcpyDeviceToHost, g.stream);
            }
            r_errs[r] = ce;
        });
        for (int r = 0; r < TP; ++r) { NC_CUDA_CHECK(r_errs[r]); }
        impl_->mtp.pos += T;
        for (int r = 0; r < TP; ++r) impl_->tp_mtp[(size_t)r].pos = impl_->mtp.pos;
        stats_.total_expert_lookups += (uint64_t)T * (uint64_t)K;
        stats_.vram_expert_hits     += (uint64_t)T * (uint64_t)K;

        if (run_draft_argmax && out_pred_id) {
            impl_->tp_pool.run([&](int r) {
                r_errs[r] = cudaStreamSynchronize(impl_->gpus[(size_t)r].stream);
            });
            int best_id = 0;
            float best_val = -1e38f;
            for (int r = 0; r < TP; ++r) {
                NC_CUDA_CHECK(r_errs[r]);
                auto& g = impl_->gpus[(size_t)r];
                if (g.h_argmax_val[0] > best_val) {
                    best_val = g.h_argmax_val[0];
                    best_id  = r * l_V + g.h_argmax_id[0];
                }
            }
            *out_pred_id = best_id;
        }
        return true;
    }

    // Eager / batched path (prefill KV catchup T >= 1 or non-graph drafting)
    cudaStream_t streams[4] = {};
    __nv_bfloat16* mix_ptrs[4] = {};
    __nv_bfloat16* sh_ptrs[4] = {};
    float* lat_ptrs[4] = {};
    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        streams[r]  = g.stream;
        mix_ptrs[r] = g.d_mixer_out;
        sh_ptrs[r]  = g.d_shared_out;
        lat_ptrs[r] = g.d_latent_accum;
    }
    const bool use_fast_ar = (T <= 16) && (NcTpAllReduce::packed_fast_bytes((int64_t)T * L, (int64_t)T * H) <= NcTpAllReduce::FAST_MAX_BYTES);
    const bool direct_moe  = (T <= 6);

    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        auto& m = impl_->tp_mtp[(size_t)r];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        const __nv_bfloat16* prev_h = (prev_h_mode == 0) ? g.d_saved_last_h
                                    : ((prev_h_mode == 1) ? (g.d_final_h + (size_t)prev_h_row_offset * H) : g.d_mtp_x);
        NC_CUDA_CHECK(cudaMemcpyAsync(g.d_emb_in, emb_dst, (size_t)T * H * 2u, cudaMemcpyHostToDevice, g.stream));
        nc_rmsnorm_bf16(g.d_emb_in, m.norm_e, g.d_normed, T, H, cfg_.norm_eps, g.stream);
        nc_rmsnorm_bf16(prev_h, m.norm_h, g.d_ffn_in, T, H, cfg_.norm_eps, g.stream);
        nc_concat_bf16(g.d_normed, g.d_ffn_in, g.d_mtp_concat, T, H, g.stream);
        nc_linear(g.cublas, g.d_mtp_concat, m.linear, g.d_mtp_x, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
        cudaMemcpyAsync(g.d_mtp_res, g.d_mtp_x, (size_t)T * H * 2u, cudaMemcpyDeviceToDevice, g.stream);
        nc_rmsnorm_bf16(g.d_mtp_x, m.attn_norm, g.d_normed, T, H, cfg_.norm_eps, g.stream);
        if (has_sc) {
            nc_rmsnorm_bf16(g.d_mtp_res, m.moe.shortcut_pre_norm, g.d_shortcut, T, H, cfg_.norm_eps, g.stream);
            impl_->queue_moe_router_direct(g, m.moe, cfg_, g.d_shortcut, T, nullptr);
            if (!direct_moe && r == 0) {
                cudaMemcpyAsync(g.h_topk_ids, g.d_topk_ids, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
                cudaMemcpyAsync(g.h_topk_wts, g.d_topk_wts, (size_t)T * K * sizeof(float),   cudaMemcpyDeviceToHost, g.stream);
                cudaEventRecord(g.ev_router, g.stream);
            }
        }
        tp_enqueue_dsa_rank(r, 0, true, g.d_normed, g.d_mixer_out, mtp_pos, T, nullptr, false, 0);
        if (use_fast_ar) impl_->tp_ar.launch_fast_bf16(r, g.d_mixer_out, (int64_t)T * H, g.stream);
    }
    if (!use_fast_ar) impl_->tp_ar.allreduce_large_bf16(mix_ptrs, (int64_t)T * H, streams);

    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        auto& m = impl_->tp_mtp[(size_t)r];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        nc_add_bf16(g.d_mtp_res, g.d_mixer_out, g.d_mtp_res, (int64_t)T * H, g.stream);
        nc_rmsnorm_bf16(g.d_mtp_res, m.ffn_norm, g.d_ffn_in, T, H, cfg_.norm_eps, g.stream);
        if (!has_sc) {
            impl_->queue_moe_router_direct(g, m.moe, cfg_, g.d_ffn_in, T, nullptr);
            if (!direct_moe && r == 0) {
                cudaMemcpyAsync(g.h_topk_ids, g.d_topk_ids, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
                cudaMemcpyAsync(g.h_topk_wts, g.d_topk_wts, (size_t)T * K * sizeof(float),   cudaMemcpyDeviceToHost, g.stream);
                cudaEventRecord(g.ev_router, g.stream);
            }
        }
        nc_linear(g.cublas, g.d_ffn_in, m.moe.shared_w1, g.d_shared_inter, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
        nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)T * l_sh_I, cfg_.clamp_scale, g.stream, nullptr, l_sh_I);
        nc_linear(g.cublas, g.d_shared_inter, m.moe.shared_w2, g.d_shared_out, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
        if (direct_moe) {
            const size_t eb_total = m.moe.eb.total(), off_s1 = m.moe.eb.w1_packed, off_w2 = off_s1 + m.moe.eb.w1_scale, off_s2 = off_w2 + m.moe.eb.w2_packed;
            if (T == 1) {
                nc_mxfp4_experts_gpu_direct_t1(g.d_latent_in, m.moe.d_expert_pool, eb_total, off_s1, off_w2, off_s2,
                                               g.d_topk_ids, g.d_topk_wts, g.d_moe_inter, g.d_latent_accum,
                                               E, K, L, I, cfg_.clamp_scale, g.stream,
                                               impl_->tp_exp_start[(size_t)r], impl_->tp_exp_end[(size_t)r]);
            } else {
                nc_mxfp4_experts_gpu_direct_small(g.d_latent_in, m.moe.d_expert_pool, eb_total, off_s1, off_w2, off_s2,
                                                  g.d_topk_ids, g.d_topk_wts, g.d_groups, g.d_task_tok, g.d_task_wt,
                                                  g.d_moe_inter, g.d_latent_accum, T, E, K, L, I, cfg_.clamp_scale, g.stream,
                                                  impl_->tp_exp_start[(size_t)r], impl_->tp_exp_end[(size_t)r]);
            }
            if (use_fast_ar) impl_->tp_ar.launch_fast_f32_bf16(r, g.d_latent_accum, (int64_t)T * L, g.d_shared_out, (int64_t)T * H, g.stream);
        }
    }
    if (!direct_moe) {
        tp_dispatch_and_run_moe_prefill(0, true, T);
        if (use_fast_ar) {
            for (int r = 0; r < TP; ++r) {
                auto& g = impl_->gpus[(size_t)r];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                impl_->tp_ar.launch_fast_f32_bf16(r, g.d_latent_accum, (int64_t)T * L, g.d_shared_out, (int64_t)T * H, g.stream);
            }
        }
    }
    if (!use_fast_ar) impl_->tp_ar.allreduce_large_f32_bf16(lat_ptrs, (int64_t)T * L, sh_ptrs, (int64_t)T * H, streams);

    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        auto& m = impl_->tp_mtp[(size_t)r];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.moe.latent_norm, g.d_latent_normed, T, L, cfg_.norm_eps, g.stream, nullptr);
        nc_linear(g.cublas, g.d_latent_normed, m.moe.up_proj, g.d_routed_out, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
        nc_add_bf16(g.d_routed_out, g.d_shared_out, g.d_ffn_out, (int64_t)T * H, g.stream);
        nc_add_bf16(g.d_mtp_res, g.d_ffn_out, g.d_mtp_res, (int64_t)T * H, g.stream);
        if (run_draft_argmax) {
            nc_rmsnorm_bf16(g.d_mtp_res, m.final_norm, g.d_final_h, 1, H, cfg_.norm_eps, g.stream);
            if (g.draft_head_mode == 4 && g.d_draft_head_q != nullptr) {
                nc_draft_head_q4_gemv_f32(g.d_final_h, g.d_draft_head_q, g.d_draft_head_s, g.d_act_q8, g.d_logits, l_V, H, g.stream);
            } else if (g.draft_head_mode == 8 && g.d_draft_head_q != nullptr) {
                nc_draft_head_q8_gemv_f32(g.d_final_h, reinterpret_cast<const int8_t*>(g.d_draft_head_q), g.d_draft_head_s, g.d_act_q8, g.d_logits, l_V, H, g.stream);
            } else {
                nc_linear_f32(g.cublas, g.d_final_h, g.output_w, g.d_logits, 1, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            }
            nc_argmax_f32(g.d_logits, l_V, g.d_argmax_id, g.d_argmax_val, g.stream);
            NC_CUDA_CHECK(cudaMemcpyAsync(g.h_argmax_id,  g.d_argmax_id,  sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(g.h_argmax_val, g.d_argmax_val, sizeof(float),   cudaMemcpyDeviceToHost, g.stream));
        }
    }
    impl_->mtp.pos += T;
    for (int r = 0; r < TP; ++r) impl_->tp_mtp[(size_t)r].pos = impl_->mtp.pos;
    if (direct_moe) {
        stats_.total_expert_lookups += (uint64_t)T * (uint64_t)K;
        stats_.vram_expert_hits     += (uint64_t)T * (uint64_t)K;
    }

    if (run_draft_argmax && out_pred_id) {
        int best_id = 0;
        float best_val = -1e38f;
        for (int r = 0; r < TP; ++r) {
            auto& g = impl_->gpus[(size_t)r];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            if (g.h_argmax_val[0] > best_val) {
                best_val = g.h_argmax_val[0];
                best_id  = r * l_V + g.h_argmax_id[0];
            }
        }
        *out_pred_id = best_id;
    }
    return true;
}

// ---- Main TP=2/4 Forward Pass (Whole-Pass CUDA Graphs for T<=6, Parallel DMA Prefill for T>6!) ----
bool NcEngine::tp_forward_input_impl(const int* token_ids, const uint16_t* emb_bf16, int T,
                                     bool need_full_logits,
                                     std::vector<float>* out_last_logits,
                                     int* out_greedy_id,
                                     int verify_lm_mode,
                                     std::string& err) {
    if (T <= 0) return true;
    if (!token_ids && !emb_bf16) { err = "tp_forward_input_impl: null input"; return false; }
    if (cur_pos_ + T > opts_.max_ctx) {
        err = "context overflow: pos=" + std::to_string(cur_pos_) + " + T=" + std::to_string(T) +
              " > max_ctx=" + std::to_string(opts_.max_ctx);
        return false;
    }

    const int TP = impl_->tp_size;
    const int H  = cfg_.dim;
    const int R  = cfg_.num_residuals;
    const int L  = cfg_.expert_latent_dim;
    const int I  = cfg_.expert_hidden_dim;
    const int E  = cfg_.num_experts;
    const int K  = cfg_.num_experts_per_tok;
    const int l_dense_I = impl_->tp_local_dense_I;
    const int l_sh_I    = impl_->tp_local_sh_I;
    const int l_V       = impl_->tp_local_V;
    const bool pb       = cfg_.is_gguf;

    cudaStream_t streams[4] = {};
    __nv_bfloat16* mix_ptrs[4] = {};
    __nv_bfloat16* ffn_ptrs[4] = {};
    __nv_bfloat16* sh_ptrs[4]  = {};
    float* lat_ptrs[4]         = {};
    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        streams[r]  = g.stream;
        mix_ptrs[r] = g.d_mixer_out;
        ffn_ptrs[r] = g.d_ffn_out;
        sh_ptrs[r]  = g.d_shared_out;
        lat_ptrs[r] = g.d_latent_accum;
    }

    int done = 0;
    while (done < T) {
        const int chunk = std::min(T - done, opts_.max_chunk);
        const bool is_last_chunk = (done + chunk == T);
        const bool had_prev = (cur_pos_ > 0);

        const int pslot = impl_->pos_ring_cur;
        const int emb_slots = (opts_.max_chunk >= 48) ? 8 : ((opts_.max_chunk >= 24) ? 4 : 1);
        uint16_t* emb_dst = (chunk <= 6 && emb_slots > 1)
            ? (impl_->h_emb_stage + (size_t)(pslot & (emb_slots - 1)) * 6u * (size_t)H)
            : impl_->h_emb_stage;
        impl_->prefix_kv.on_trunk_write(cur_pos_, token_ids ? (token_ids + done) : nullptr, chunk, impl_->checkpoints);
        if (token_ids) {
            impl_->stage_token_embeddings(token_ids + done, chunk, H, cfg_.vocab_size, emb_dst);
        } else {
            std::memcpy(emb_dst, emb_bf16 + (size_t)done * H, (size_t)chunk * H * sizeof(uint16_t));
        }

        // Determine if LM head should be folded into Whole-Pass CUDA Graph
        int lm_mode = 0;
        if (is_last_chunk) {
            if (verify_lm_mode > 0) lm_mode = verify_lm_mode; // 2 = Vlen greedy argmax, 3 = Vlen logits
            else if (out_greedy_id != nullptr && !need_full_logits) lm_mode = 1;
        }

        // Fast path: Whole-Pass CUDA Graph per GPU for T <= 6 (ALL 40 layers + 72 AllReduces + LM head in 1 launch/GPU!)
        if (chunk <= 6 && impl_->seg_graphs_on) {
            const bool is_sparse = (cur_pos_ + chunk > cfg_.dsa_topk);
            const int seq_bucket = is_sparse ? std::min(opts_.max_ctx, ((cur_pos_ + chunk + 4095) / 4096) * 4096) : 0;
            const uint64_t key = (1ULL << 60) | ((uint64_t)chunk << 0)
                               | ((uint64_t)(impl_->record_gdp_hist ? 1 : 0) << 4)
                               | ((uint64_t)(is_sparse ? 1 : 0) << 5)
                               | ((uint64_t)lm_mode << 6)
                               | ((uint64_t)(seq_bucket >> 12) << 16);

            if (impl_->gpus[0].seg_graphs.find(key) == impl_->gpus[0].seg_graphs.end()) {
                for (int r = 0; r < TP; ++r) {
                    auto& g = impl_->gpus[(size_t)r];
                    NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                    cudaGraph_t graph = nullptr;
                    cudaGraphExec_t exec = nullptr;
                    NC_CUDA_CHECK(cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeRelaxed));
                    tp_enqueue_whole_trunk_rank(r, chunk, is_sparse, seq_bucket, lm_mode);
                    NC_CUDA_CHECK(cudaStreamEndCapture(g.stream, &graph));
                    NC_CUDA_CHECK(cudaGraphInstantiateWithFlags(&exec, graph, 0));
                    cudaGraphDestroy(graph);
                    g.seg_graphs.emplace(key, exec);
                }
            }

            impl_->pos_ring_cur = (pslot + 1) & 31;
            impl_->h_pos_ring[pslot] = cur_pos_;

            cudaError_t r_errs[4] = {};
            impl_->tp_pool.run([&](int r) {
                auto& g = impl_->gpus[(size_t)r];
                cudaError_t ce = cudaMemcpyAsync(g.d_emb_in, emb_dst, (size_t)chunk * H * 2u, cudaMemcpyHostToDevice, g.stream);
                if (ce == cudaSuccess) ce = cudaMemcpyAsync(g.d_pos, impl_->h_pos_ring + pslot, sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                if (ce == cudaSuccess) ce = cudaGraphLaunch(g.seg_graphs[key], g.stream);
                r_errs[r] = ce;
            });
            for (int r = 0; r < TP; ++r) { NC_CUDA_CHECK(r_errs[r]); }
            stats_.total_expert_lookups += (uint64_t)cfg_.num_moe_layers * (uint64_t)chunk * (uint64_t)K;
            stats_.vram_expert_hits     += (uint64_t)cfg_.num_moe_layers * (uint64_t)chunk * (uint64_t)K;
        } else {
            // Eager decode (T<=6 without graphs) OR High-Throughput 4-GPU Parallel Prefill (T>6)
            const bool use_fast_ar = (chunk <= 16) && (NcTpAllReduce::packed_fast_bytes((int64_t)chunk * L, (int64_t)chunk * H) <= NcTpAllReduce::FAST_MAX_BYTES);
            const bool spill_on = [] { const char* e = std::getenv("STRATA_NC_TP_SPILL"); return e && std::atoi(e) > 0; }();
            const int spill_stage_cfg = [] {
                const char* e = std::getenv("STRATA_NC_TP_SPILL_STAGE");
                return (e && *e) ? std::max(1, std::atoi(e)) : 10;
            }();
            const bool direct_moe  = (chunk <= 6) && (!spill_on || chunk * K <= spill_stage_cfg);
            const bool fused_ar_on = (chunk == 1) && use_fast_ar && direct_moe && impl_->tp_ar.producer_supported();
            const bool overlap_sh_ar = (TP == 2) && !direct_moe && !use_fast_ar && !fused_ar_on;

            for (int r = 0; r < TP; ++r) {
                auto& g = impl_->gpus[(size_t)r];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                NC_CUDA_CHECK(cudaMemcpyAsync(g.d_emb_in, emb_dst, (size_t)chunk * H * 2u, cudaMemcpyHostToDevice, g.stream));
                nc_embed_to_wide_streams(g.d_emb_in, g.d_streams, chunk, H, R, g.stream);
            }

            const int n_blocks = cfg_.num_blocks();
            for (int b = 0; b < n_blocks; ++b) {
                const auto& spec = cfg_.blocks[(size_t)b];

                // Mixer stage across all TP ranks simultaneously
                for (int r = 0; r < TP; ++r) {
                    auto& g = impl_->gpus[(size_t)r];
                    auto& bw = impl_->tp_blocks[(size_t)r][(size_t)b];
                    NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

                    if (spec.ffn == FfnKind::MOE) {
                        if (fused_ar_on && bw.moe.tp_spill_count == 0) {
                            // T=1 no-spill decode: run shortcut router + routed experts on the
                            // auxiliary stream while the main stream runs attention/mixer, then
                            // shared FFN. The shared_w2 producer epilogue waits for the routed
                            // event before its combined all-reduce.
                            NC_CUDA_CHECK(cudaEventRecord(g.ev_aux_start, g.stream));
                            NC_CUDA_CHECK(cudaStreamWaitEvent(g.copy_stream, g.ev_aux_start, 0));
                            nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                                 bw.moe.shortcut_pre_norm, g.d_shortcut,
                                                 chunk, H, R, cfg_.norm_eps, g.copy_stream, pb, nullptr);
                            NC_CUDA_CHECK(cudaEventRecord(g.ev_aux_read_done, g.copy_stream));
                            impl_->queue_moe_router_direct(g, bw.moe, cfg_, g.d_shortcut, chunk, nullptr,
                                                           g.copy_stream, g.d_act_q8_aux);
                            const auto& m = bw.moe;
                            const size_t eb_total = m.eb.total(), off_s1 = m.eb.w1_packed,
                                         off_w2 = off_s1 + m.eb.w1_scale, off_s2 = off_w2 + m.eb.w2_packed;
                            nc_mxfp4_experts_gpu_direct_t1(g.d_latent_in, m.d_expert_pool, eb_total, off_s1, off_w2, off_s2,
                                                           g.d_topk_ids, g.d_topk_wts, g.d_moe_inter, g.d_latent_accum,
                                                           E, K, L, I, cfg_.clamp_scale, g.copy_stream,
                                                           impl_->tp_exp_start[(size_t)r], impl_->tp_exp_end[(size_t)r]);
                            NC_CUDA_CHECK(cudaEventRecord(g.ev_routed_done, g.copy_stream));
                        } else {
                            nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                                 bw.moe.shortcut_pre_norm, g.d_shortcut,
                                                 chunk, H, R, cfg_.norm_eps, g.stream, pb, nullptr);
                            impl_->queue_moe_router_direct(g, bw.moe, cfg_, g.d_shortcut, chunk, nullptr);
                            if (spill_on) cudaEventRecord(g.ev_router, g.stream);
                            if (!direct_moe && r == 0) {
                                cudaMemcpyAsync(g.h_topk_ids, g.d_topk_ids, (size_t)chunk * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
                                cudaMemcpyAsync(g.h_topk_wts, g.d_topk_wts, (size_t)chunk * K * sizeof(float),   cudaMemcpyDeviceToHost, g.stream);
                                cudaEventRecord(g.ev_router, g.stream);
                            }
                        }
                    }

                    const bool mix_act_prep = fused_ar_on &&
                        ((spec.mixer == MixerKind::GDP) ? bw.gdp.w_fused_in.is_q4 : bw.dsa.w_fused_in.is_q4);
                    nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                         bw.attn_norm, g.d_normed,
                                         chunk, H, R, cfg_.norm_eps, g.stream, pb, nullptr,
                                         mix_act_prep ? g.d_act_q8 : nullptr);
                    NcTpProducerAr mix_ar{};
                    if (fused_ar_on) mix_ar = impl_->tp_ar.producer_ar(r, nullptr, 0, g.d_mixer_out, (int64_t)chunk * H);
                    if (spec.mixer == MixerKind::GDP) {
                        tp_enqueue_gdp_rank(r, b, g.d_normed, g.d_mixer_out, chunk, fused_ar_on ? &mix_ar : nullptr, mix_act_prep);
                    } else {
                        tp_enqueue_dsa_rank(r, b, false, g.d_normed, g.d_mixer_out, cur_pos_, chunk, nullptr, false, 0,
                                            fused_ar_on ? &mix_ar : nullptr, mix_act_prep);
                    }
                    if (use_fast_ar && !fused_ar_on) impl_->tp_ar.launch_fast_bf16(r, g.d_mixer_out, (int64_t)chunk * H, g.stream);
                }

                // Overlapped Shortcut MoE Prefill (TP=4, T>16): hide all 3 PCIe AllReduces behind independent SM Tensor Core compute!
                if (!use_fast_ar && !direct_moe && spec.ffn == FfnKind::MOE && TP == 4) {
                    // 1. Kick off mixer AllReduce (24 MiB) asynchronously on DMA streams while SMs run EP=4 MXFP4 Experts!
                    impl_->tp_ar.allreduce_large_bf16_begin(mix_ptrs, (int64_t)chunk * H, streams);
                    tp_dispatch_and_run_moe_prefill(b, false, chunk);
                    impl_->tp_ar.allreduce_large_wait(streams);

                    // 2. Kick off latent_accum AllReduce (12 MiB f32) asynchronously while SMs run wide_write + shared_w1/w2!
                    impl_->tp_ar.allreduce_large_f32_begin(lat_ptrs, (int64_t)chunk * L, streams);
                    for (int r = 0; r < TP; ++r) {
                        auto& g = impl_->gpus[(size_t)r];
                        auto& bw = impl_->tp_blocks[(size_t)r][(size_t)b];
                        auto& m = bw.moe;
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                        nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                                      bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                      cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                        nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, nullptr);
                        nc_linear(g.cublas, g.d_ffn_in, m.shared_w1, g.d_shared_inter, chunk, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                        nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)chunk * l_sh_I, cfg_.clamp_scale, g.stream, nullptr, l_sh_I);
                        nc_linear(g.cublas, g.d_shared_inter, m.shared_w2, g.d_shared_out, chunk, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                    }
                    impl_->tp_ar.allreduce_large_wait(streams);

                    // 3. Kick off shared_out AllReduce (24 MiB bf16) asynchronously while SMs run latent_norm + up_proj!
                    impl_->tp_ar.allreduce_large_bf16_begin(sh_ptrs, (int64_t)chunk * H, streams);
                    for (int r = 0; r < TP; ++r) {
                        auto& g = impl_->gpus[(size_t)r];
                        auto& bw = impl_->tp_blocks[(size_t)r][(size_t)b];
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                        nc_rmsnorm_f32_to_bf16(g.d_latent_accum, bw.moe.latent_norm, g.d_latent_normed, chunk, L, cfg_.norm_eps, g.stream, nullptr);
                        nc_linear(g.cublas, g.d_latent_normed, bw.moe.up_proj, g.d_routed_out, chunk, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                    }
                    impl_->tp_ar.allreduce_large_wait(streams);

                    for (int r = 0; r < TP; ++r) {
                        auto& g = impl_->gpus[(size_t)r];
                        auto& bw = impl_->tp_blocks[(size_t)r][(size_t)b];
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                        nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                                      bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                      cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                    }
                    continue;
                }

                if (!use_fast_ar) impl_->tp_ar.allreduce_large_bf16(mix_ptrs, (int64_t)chunk * H, streams);

                // FFN stage across all TP ranks simultaneously
                for (int r = 0; r < TP; ++r) {
                    auto& g = impl_->gpus[(size_t)r];
                    auto& bw = impl_->tp_blocks[(size_t)r][(size_t)b];
                    NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                    if (fused_ar_on && spec.ffn == FfnKind::MOE && bw.moe.tp_spill_count == 0)
                        NC_CUDA_CHECK(cudaStreamWaitEvent(g.stream, g.ev_aux_read_done, 0));
                    nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                                  bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                    if (spec.ffn == FfnKind::DENSE) {
                        const bool dense_prep = fused_ar_on && bw.dense.w1.is_q4;
                        nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, nullptr,
                                             dense_prep ? g.d_act_q8 : nullptr);
                        nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, chunk, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems,
                                  nullptr, dense_prep);
                        const bool dense_act_prep = fused_ar_on && bw.dense.w2.is_q4;
                        nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)chunk * l_dense_I, cfg_.clamp_scale, g.stream, nullptr, l_dense_I,
                                                 dense_act_prep ? g.d_act_q8 : nullptr);
                        NcTpProducerAr dense_ar{};
                        if (fused_ar_on) dense_ar = impl_->tp_ar.producer_ar(r, nullptr, 0, g.d_ffn_out, (int64_t)chunk * H);
                        nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, chunk, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems,
                                  fused_ar_on ? &dense_ar : nullptr, dense_act_prep);
                        if (use_fast_ar && !fused_ar_on) impl_->tp_ar.launch_fast_bf16(r, g.d_ffn_out, (int64_t)chunk * H, g.stream);
                    } else if (spec.ffn == FfnKind::MOE) {
                        auto& m = bw.moe;
                        const bool shared_prep = fused_ar_on && m.shared_w1.is_q4;
                        nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, nullptr,
                                             shared_prep ? g.d_act_q8 : nullptr);
                        nc_linear(g.cublas, g.d_ffn_in, m.shared_w1, g.d_shared_inter, chunk, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems,
                                  nullptr, shared_prep);
                        const bool shared_act_prep = fused_ar_on && m.shared_w2.is_q4;
                        nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)chunk * l_sh_I, cfg_.clamp_scale, g.stream, nullptr, l_sh_I,
                                                 shared_act_prep ? g.d_act_q8 : nullptr);
                        // When the routed-output all-reduce is fused into shared_w2's producer
                        // epilogue, run shared_w2 after the routed expert accumulation so both
                        // local partials are ready before the last CTA exchanges them.
                        if (!fused_ar_on)
                            nc_linear(g.cublas, g.d_shared_inter, m.shared_w2, g.d_shared_out, chunk, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                        if (direct_moe) {
                            const bool aux_routed = fused_ar_on && m.tp_spill_count == 0;
                            const size_t eb_total = m.eb.total(), off_s1 = m.eb.w1_packed, off_w2 = off_s1 + m.eb.w1_scale, off_s2 = off_w2 + m.eb.w2_packed;
                            const int e0_rank = impl_->tp_exp_start[(size_t)r];
                            int e1_rank = impl_->tp_exp_end[(size_t)r];
                            if (m.tp_spill_count > 0) {
                                if (chunk * K > m.tp_spill_stage) {
                                    err = "TP host-spill staging too small for verify chunk (need " +
                                          std::to_string(chunk * K) + " slots, have " + std::to_string(m.tp_spill_stage) + ")";
                                    return false;
                                }
                                const size_t n_sel = (size_t)chunk * (size_t)K;
                                // Router was recorded right after it was queued (before the mixer/shared FFN).
                                // Copy top-k ids on the dedicated copy stream so the host does not wait for the
                                // already-queued shared-FFN work; expert copies remain ordered on g.stream.
                                NC_CUDA_CHECK(cudaEventSynchronize(g.ev_router));
                                NC_CUDA_CHECK(cudaMemcpyAsync(g.h_topk_ids, g.d_topk_ids, n_sel * sizeof(int32_t),
                                                              cudaMemcpyDeviceToHost, g.copy_stream));
                                NC_CUDA_CHECK(cudaEventRecord(g.ev_router, g.copy_stream));
                                NC_CUDA_CHECK(cudaEventSynchronize(g.ev_router));
                                bool patched = false;
                                for (size_t kk = 0; kk < n_sel; ++kk) {
                                    const int e = g.h_topk_ids[kk];
                                    if (e < e0_rank || e >= e1_rank) continue;
                                    const int idx = e - e0_rank;
                                    if (idx < m.tp_spill_keep) continue;
                                    int slot = -1;
                                    for (int s = 0; s < m.tp_spill_stage; ++s) {
                                        if (m.tp_stage_expert[(size_t)s] == idx) { slot = s; break; }
                                    }
                                    if (slot < 0) {
                                        slot = m.tp_stage_next;
                                        m.tp_stage_next = (m.tp_stage_next + 1) % m.tp_spill_stage;
                                        m.tp_stage_expert[(size_t)slot] = idx;
                                        NC_CUDA_CHECK(cudaMemcpyAsync(m.gpu_slot_base(m.tp_spill_keep + slot, m.eb),
                                                                      m.tp_host_spill + (size_t)(idx - m.tp_spill_keep) * eb_total,
                                                                      eb_total, cudaMemcpyHostToDevice, g.stream));
                                    }
                                    g.h_topk_ids[kk] = e0_rank + m.tp_spill_keep + slot;
                                    patched = true;
                                }
                                if (patched) {
                                    NC_CUDA_CHECK(cudaMemcpyAsync(g.d_topk_ids, g.h_topk_ids, n_sel * sizeof(int32_t),
                                                                  cudaMemcpyHostToDevice, g.stream));
                                }
                                e1_rank = e0_rank + m.tp_spill_keep + m.tp_spill_stage;
                            }
                            if (!aux_routed) {
                                if (chunk == 1) {
                                    nc_mxfp4_experts_gpu_direct_t1(g.d_latent_in, m.d_expert_pool, eb_total, off_s1, off_w2, off_s2,
                                                                   g.d_topk_ids, g.d_topk_wts, g.d_moe_inter, g.d_latent_accum,
                                                                   E, K, L, I, cfg_.clamp_scale, g.stream,
                                                                   e0_rank, e1_rank);
                                } else {
                                    nc_mxfp4_experts_gpu_direct_small(g.d_latent_in, m.d_expert_pool, eb_total, off_s1, off_w2, off_s2,
                                                                      g.d_topk_ids, g.d_topk_wts, g.d_groups, g.d_task_tok, g.d_task_wt,
                                                                      g.d_moe_inter, g.d_latent_accum, chunk, E, K, L, I, cfg_.clamp_scale, g.stream,
                                                                      e0_rank, e1_rank);
                                }
                            } else {
                                NC_CUDA_CHECK(cudaStreamWaitEvent(g.stream, g.ev_routed_done, 0));
                            }
                            if (fused_ar_on) {
                                NcTpProducerAr moe_ar = impl_->tp_ar.producer_ar(r, g.d_latent_accum, (int64_t)chunk * L,
                                                                                g.d_shared_out, (int64_t)chunk * H);
                                nc_linear(g.cublas, g.d_shared_inter, m.shared_w2, g.d_shared_out, chunk, g.d_fp8_deq, g.stream,
                                          nullptr, g.d_act_q8, g.fp8_deq_elems, &moe_ar, shared_act_prep);
                            } else if (use_fast_ar) {
                                impl_->tp_ar.launch_fast_f32_bf16(r, g.d_latent_accum, (int64_t)chunk * L, g.d_shared_out, (int64_t)chunk * H, g.stream);
                            }
                        }
                    }
                }

                if (spec.ffn == FfnKind::DENSE) {
                    if (!use_fast_ar) impl_->tp_ar.allreduce_large_bf16(ffn_ptrs, (int64_t)chunk * H, streams);
                    for (int r = 0; r < TP; ++r) {
                        auto& g = impl_->gpus[(size_t)r];
                        auto& bw = impl_->tp_blocks[(size_t)r][(size_t)b];
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                        nc_wide_write(g.d_streams, g.d_ffn_out, nullptr,
                                      bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                      cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                    }
                } else if (spec.ffn == FfnKind::MOE) {
                    if (direct_moe) {
                        stats_.total_expert_lookups += (uint64_t)chunk * (uint64_t)K;
                        stats_.vram_expert_hits     += (uint64_t)chunk * (uint64_t)K;
                    } else {
                        if (overlap_sh_ar) {
                            for (int r = 0; r < TP; ++r) {
                                auto& g = impl_->gpus[(size_t)r];
                                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                                NC_CUDA_CHECK(cudaEventRecord(g.ev_aux_start, g.stream));
                                NC_CUDA_CHECK(cudaStreamWaitEvent(g.copy_stream, g.ev_aux_start, 0));
                            }
                            cudaStream_t sh_streams[4] = {};
                            for (int r = 0; r < TP; ++r) sh_streams[r] = impl_->gpus[(size_t)r].copy_stream;
                            impl_->tp_ar.allreduce_large_bf16(sh_ptrs, (int64_t)chunk * H, sh_streams);
                            for (int r = 0; r < TP; ++r) {
                                auto& g = impl_->gpus[(size_t)r];
                                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                                NC_CUDA_CHECK(cudaEventRecord(g.ev_routed_done, g.copy_stream));
                            }
                        }
                        tp_dispatch_and_run_moe_prefill(b, false, chunk);
                        if (overlap_sh_ar) {
                            for (int r = 0; r < TP; ++r) {
                                auto& g = impl_->gpus[(size_t)r];
                                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                                NC_CUDA_CHECK(cudaStreamWaitEvent(g.stream, g.ev_routed_done, 0));
                            }
                            impl_->tp_ar.allreduce_large_f32(lat_ptrs, (int64_t)chunk * L, streams);
                        } else if (use_fast_ar) {
                            for (int r = 0; r < TP; ++r) {
                                auto& g = impl_->gpus[(size_t)r];
                                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                                impl_->tp_ar.launch_fast_f32_bf16(r, g.d_latent_accum, (int64_t)chunk * L, g.d_shared_out, (int64_t)chunk * H, g.stream);
                            }
                        }
                    }
                    if (!use_fast_ar && !overlap_sh_ar) impl_->tp_ar.allreduce_large_f32_bf16(lat_ptrs, (int64_t)chunk * L, sh_ptrs, (int64_t)chunk * H, streams);
                    for (int r = 0; r < TP; ++r) {
                        auto& g = impl_->gpus[(size_t)r];
                        auto& bw = impl_->tp_blocks[(size_t)r][(size_t)b];
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                        nc_rmsnorm_f32_to_bf16(g.d_latent_accum, bw.moe.latent_norm, g.d_latent_normed, chunk, L, cfg_.norm_eps, g.stream, nullptr);
                        nc_linear(g.cublas, g.d_latent_normed, bw.moe.up_proj, g.d_routed_out, chunk, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                        nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                                      bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                      cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                    }
                }
            }

            // Final norm + save last hidden state on all TP ranks
            for (int r = 0; r < TP; ++r) {
                auto& g = impl_->gpus[(size_t)r];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                nc_wide_read_rmsnorm(g.d_streams, g.d_readout_logit, g.d_final_norm_w, g.d_final_h,
                                     chunk, H, R, cfg_.norm_eps, g.stream, pb, nullptr);
                if (lm_mode == 1) {
                    const __nv_bfloat16* last_h = g.d_final_h + (size_t)(chunk - 1) * H;
                    nc_linear_f32(g.cublas, last_h, g.output_w, g.d_logits, 1, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                    nc_argmax_f32(g.d_logits, l_V, g.d_argmax_id, g.d_argmax_val, g.stream);
                } else if (lm_mode == 2) {
                    nc_linear_f32(g.cublas, g.d_final_h, g.output_w, g.d_logits, chunk, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                    for (int i = 0; i < chunk; ++i) {
                        nc_argmax_f32(g.d_logits + (size_t)i * l_V, l_V, g.d_argmax_id + i, g.d_argmax_val + i, g.stream);
                    }
                } else if (lm_mode == 3) {
                    nc_linear_f32(g.cublas, g.d_final_h, g.output_w, g.d_logits, chunk, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                }
            }
        }

        cur_pos_ += chunk;

        // MTP KV cache catchup during prefill / plain forward (when MTP is loaded & not inside verify!)
        if (token_ids && impl_->mtp.loaded) {
            if ((done > 0 || had_prev) && impl_->mtp.pos < opts_.max_ctx) {
                if (!tp_run_mtp_batch(token_ids + done, 0 /*d_saved_last_h*/, 1, false, nullptr, false, err)) return false;
            }
            if (chunk > 1) {
                const int mtp_batch = std::min(chunk - 1, opts_.max_ctx - impl_->mtp.pos);
                if (mtp_batch > 0) {
                    if (!tp_run_mtp_batch(token_ids + done + 1, 1 /*d_final_h*/, mtp_batch, false, nullptr, false, err)) return false;
                }
            }
        }

        // Always save last trunk hidden state after MTP boundary step (safe for both graph and eager!)
        for (int r = 0; r < TP; ++r) {
            auto& g = impl_->gpus[(size_t)r];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            const __nv_bfloat16* last_h = g.d_final_h + (size_t)(chunk - 1) * H;
            cudaMemcpyAsync(g.d_saved_last_h, last_h, (size_t)H * 2u, cudaMemcpyDeviceToDevice, g.stream);
        }

        done += chunk;
        for (int ci = 0; ci < chunk; ++ci) active_tokens_.push_back(token_ids ? token_ids[done - chunk + ci] : -1);

        if (is_last_chunk) {
            if (need_full_logits) {
                for (int r = 0; r < TP; ++r) {
                    auto& g = impl_->gpus[(size_t)r];
                    NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                    const __nv_bfloat16* last_h = g.d_final_h + (size_t)(chunk - 1) * H;
                    nc_linear_f32(g.cublas, last_h, g.output_w, g.d_logits, 1, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                }
                if (out_last_logits) {
                    out_last_logits->resize((size_t)cfg_.vocab_size);
                    for (int r = 0; r < TP; ++r) {
                        auto& g = impl_->gpus[(size_t)r];
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                        NC_CUDA_CHECK(cudaMemcpyAsync(out_last_logits->data() + (size_t)r * l_V, g.d_logits,
                                                      (size_t)l_V * sizeof(float), cudaMemcpyDeviceToHost, g.stream));
                    }
                    for (int r = 0; r < TP; ++r) {
                        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[(size_t)r].dev_id));
                        NC_CUDA_CHECK(cudaStreamSynchronize(impl_->gpus[(size_t)r].stream));
                    }
                    if (out_greedy_id) {
                        int best = 0; float bv = (*out_last_logits)[0];
                        for (int i = 1; i < cfg_.vocab_size; ++i) {
                            if ((*out_last_logits)[(size_t)i] > bv) { bv = (*out_last_logits)[(size_t)i]; best = i; }
                        }
                        *out_greedy_id = best;
                    }
                } else {
                    for (int r = 0; r < TP; ++r) {
                        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[(size_t)r].dev_id));
                        NC_CUDA_CHECK(cudaStreamSynchronize(impl_->gpus[(size_t)r].stream));
                    }
                }
            } else if (out_greedy_id) {
                for (int r = 0; r < TP; ++r) {
                    auto& g = impl_->gpus[(size_t)r];
                    NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.h_argmax_id,  g.d_argmax_id,  sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.h_argmax_val, g.d_argmax_val, sizeof(float),   cudaMemcpyDeviceToHost, g.stream));
                }
                int best_id = 0; float best_val = -1e38f;
                for (int r = 0; r < TP; ++r) {
                    auto& g = impl_->gpus[(size_t)r];
                    NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                    NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                    if (g.h_argmax_val[0] > best_val) {
                        best_val = g.h_argmax_val[0];
                        best_id  = r * l_V + g.h_argmax_id[0];
                    }
                }
                *out_greedy_id = best_id;
            } else if (!impl_->defer_final_sync) {
                for (int r = 0; r < TP; ++r) {
                    NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[(size_t)r].dev_id));
                    NC_CUDA_CHECK(cudaStreamSynchronize(impl_->gpus[(size_t)r].stream));
                }
            }
        }
    }
    return true;
}

bool NcEngine::tp_step_mtp_impl(int last_token, int depth, const NcSamplingParams* sp, std::mt19937_64* rng,
                                std::vector<int>& out_tokens, std::string& err) {
    out_tokens.clear();
    depth = std::min(depth, std::min(5, std::max(0, opts_.max_ctx - cur_pos_ - 1)));
    const bool have_lookup = (impl_->suffix_drafter && opts_.lookup_min_match > 0 &&
                              nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk) >= 1);
    depth = nc_max_verify_drafts(depth, opts_.max_chunk);
    int req_depth = depth;
    if (opts_.mtp_adaptive && impl_->mtp.loaded && depth > 1) {
        req_depth = std::clamp(impl_->mtp_eff_depth, 0, depth);
        if (req_depth == 0) {
            if (++impl_->mtp_cooldown >= 16) { impl_->mtp_cooldown = 0; req_depth = 1; }
        }
    }
    if ((!impl_->mtp.loaded || req_depth <= 0) && !have_lookup) {
        int nxt = 0;
        if (sp) {
            std::vector<float> lg;
            if (!tp_forward_input_impl(&last_token, nullptr, 1, true, &lg, nullptr, 0, err)) return false;
            nxt = nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng);
        } else if (!tp_forward_input_impl(&last_token, nullptr, 1, false, nullptr, &nxt, 0, err)) {
            return false;
        }
        out_tokens.push_back(nxt);
        return true;
    }

    const int TP = impl_->tp_size;
    const int H  = cfg_.dim;
    const int l_V = impl_->tp_local_V;
    const int saved_pos = cur_pos_;
    const int saved_mtp_pos = impl_->mtp.pos;

    std::vector<int> draft_ids;
    bool used_lookup = false;
    if (have_lookup) {
        impl_->sync_suffix_and_append(active_tokens_, last_token);
        const int max_l = std::clamp(nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk), 1, 5);
        int32_t lbuf[5] = {};
        const int ln = impl_->suffix_drafter->propose(max_l, lbuf);
        const int min_accept_len = (impl_->mtp.loaded && depth >= 2) ? 2 : 1;
        if (ln >= min_accept_len && saved_pos + 1 + ln < opts_.max_ctx) {
            draft_ids.reserve((size_t)ln);
            for (int i = 0; i < ln; ++i) draft_ids.push_back((int)lbuf[i]);
            used_lookup = true;
        }
    }

    if (!used_lookup) {
        if (!impl_->mtp.loaded || req_depth <= 0) {
            int nxt = 0;
            if (sp) {
                std::vector<float> lg;
                if (!tp_forward_input_impl(&last_token, nullptr, 1, true, &lg, nullptr, 0, err)) return false;
                nxt = nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng);
            } else if (!tp_forward_input_impl(&last_token, nullptr, 1, false, nullptr, &nxt, 0, err)) {
                return false;
            }
            out_tokens.push_back(nxt);
            return true;
        }
        draft_ids.reserve((size_t)req_depth);
        int cur_tok = last_token;
        for (int d = 0; d < req_depth; ++d) {
            if (impl_->mtp.pos >= opts_.max_ctx) break;
            int pred = 0;
            if (!tp_run_mtp_batch(&cur_tok, (d == 0) ? 0 : 1, 1, true, &pred, d > 0, err)) return false;
            draft_ids.push_back(pred);
            cur_tok = pred;
        }
    }

    // Save d_saved_last_h into d_mtp_x on all ranks before lookup verify overwrites it
    if (used_lookup && impl_->mtp.loaded) {
        cudaError_t r_errs[4] = {};
        impl_->tp_pool.run([&](int r) {
            auto& g = impl_->gpus[(size_t)r];
            r_errs[r] = cudaMemcpyAsync(g.d_mtp_x, g.d_saved_last_h, (size_t)H * 2u, cudaMemcpyDeviceToDevice, g.stream);
        });
        for (int r = 0; r < TP; ++r) { NC_CUDA_CHECK(r_errs[r]); }
    }

    // 2. SINGLE Whole-Pass CUDA Graph verify of [last_token, draft_0..k-1] + sharded LM head (+ argmax if greedy)!
    bool old_mtp_flag = impl_->mtp.loaded;
    impl_->mtp.loaded = false;
    impl_->record_gdp_hist = true;
    std::vector<int> verify_in;
    verify_in.push_back(last_token);
    for (int d : draft_ids) verify_in.push_back(d);
    const int Vlen = (int)verify_in.size();

    impl_->defer_final_sync = true;
    bool ok = tp_forward_input_impl(verify_in.data(), nullptr, Vlen, false, nullptr, nullptr, sp ? 3 : 2, err);
    impl_->defer_final_sync = false;
    impl_->record_gdp_hist = false;
    impl_->mtp.loaded = old_mtp_flag;
    if (!ok) return false;

    // 3. Exact greedy or speculative sampling verification across sharded vocab
    int accepted = 0;
    if (!sp) {
        cudaError_t r_errs[4] = {};
        impl_->tp_pool.run([&](int r) {
            auto& g = impl_->gpus[(size_t)r];
            cudaError_t ce = cudaMemcpyAsync(g.h_argmax_id,  g.d_argmax_id,  (size_t)Vlen * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
            if (ce == cudaSuccess) ce = cudaMemcpyAsync(g.h_argmax_val, g.d_argmax_val, (size_t)Vlen * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(g.stream);
            r_errs[r] = ce;
        });
        std::vector<int> target_ids((size_t)Vlen, 0);
        std::vector<float> best_vals((size_t)Vlen, -1e38f);
        for (int r = 0; r < TP; ++r) {
            NC_CUDA_CHECK(r_errs[r]);
            auto& g = impl_->gpus[(size_t)r];
            for (int i = 0; i < Vlen; ++i) {
                if (g.h_argmax_val[i] > best_vals[(size_t)i]) {
                    best_vals[(size_t)i]  = g.h_argmax_val[i];
                    target_ids[(size_t)i] = r * l_V + g.h_argmax_id[i];
                }
            }
        }
        for (int d = 0; d < (int)draft_ids.size(); ++d) {
            if (target_ids[(size_t)d] == draft_ids[(size_t)d]) {
                out_tokens.push_back(draft_ids[(size_t)d]);
                accepted++;
            } else {
                out_tokens.push_back(target_ids[(size_t)d]);
                break;
            }
        }
        if (accepted == (int)draft_ids.size()) out_tokens.push_back(target_ids[(size_t)draft_ids.size()]);
    } else {
        const int V = cfg_.vocab_size;
        std::vector<float>& row = impl_->h_spec_logits;
        row.resize((size_t)V);
        std::string copy_err;
        auto target_logits = [&](int i) -> const float* {
            for (int r = 0; r < TP; ++r) {
                auto& g = impl_->gpus[(size_t)r];
                cudaSetDevice(g.dev_id);
                cudaError_t ce = cudaMemcpyAsync(row.data() + (size_t)r * l_V, g.d_logits + (size_t)i * l_V,
                                                 (size_t)l_V * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
                if (ce != cudaSuccess) { copy_err = cudaGetErrorString(ce); return nullptr; }
            }
            for (int r = 0; r < TP; ++r) {
                cudaSetDevice(impl_->gpus[(size_t)r].dev_id);
                cudaError_t ce = cudaStreamSynchronize(impl_->gpus[(size_t)r].stream);
                if (ce != cudaSuccess) { copy_err = cudaGetErrorString(ce); return nullptr; }
            }
            return row.data();
        };
        accepted = nc_spec_verify_drafts(draft_ids, V, *sp, target_logits, *rng, out_tokens);
        if (accepted < 0) {
            err = "TP MTP speculative sampling failed: " + copy_err;
            return false;
        }
    }

    if (used_lookup) {
        impl_->suffix_drafter->observe((int)draft_ids.size(), accepted);
        stats_.lookup_drafted += (uint64_t)draft_ids.size();
        stats_.lookup_accepted += (uint64_t)accepted;
        stats_.lookup_steps += 1;
    } else {
        stats_.mtp_drafted += (uint64_t)draft_ids.size();
        stats_.mtp_accepted += (uint64_t)accepted;
        stats_.mtp_steps += 1;
        if (opts_.mtp_adaptive && depth > 1 && !draft_ids.empty()) {
            const double step_acc = (double)accepted / (double)draft_ids.size();
            impl_->mtp_accept_ema = 0.80 * impl_->mtp_accept_ema + 0.20 * step_acc;
            if (impl_->mtp_accept_ema >= 0.65) impl_->mtp_eff_depth = depth;
            else if (impl_->mtp_accept_ema >= 0.45) impl_->mtp_eff_depth = std::min(depth, 2);
            else impl_->mtp_eff_depth = 1;
        }
    }

    // 4. Zero-replay on-device GDP state rollback on ALL TP ranks
    if (accepted < (int)draft_ids.size()) {
        const int lh = impl_->tp_local_gdp_h;
        const size_t q_sz = (size_t)lh * cfg_.gdp_qk_head_dim * 3;
        const size_t k_sz = (size_t)lh * cfg_.gdp_num_householder * cfg_.gdp_qk_head_dim * 3;
        const size_t v_sz = (size_t)lh * cfg_.gdp_num_householder * cfg_.gdp_v_head_dim * 3;
        const size_t s_sz = (size_t)lh * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;

        bool need_rb_init = false;
        for (int r = 0; r < TP; ++r) {
            if (impl_->gpus[(size_t)r].d_rb_desc == nullptr) { need_rb_init = true; break; }
        }
        if (need_rb_init) {
            for (int r = 0; r < TP; ++r) {
                auto& g = impl_->gpus[(size_t)r];
                if (g.d_rb_desc != nullptr) continue;
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                std::vector<NcRollbackDesc> descs;
                for (int gi = 0; gi < cfg_.num_gdp_layers; ++gi) {
                    auto& gs = impl_->tp_gdp_states[(size_t)r][(size_t)gi];
                    descs.push_back({gs.q_conv, gs.q_conv_hist, (unsigned long long)(q_sz * 2)});
                    descs.push_back({gs.k_conv, gs.k_conv_hist, (unsigned long long)(k_sz * 2)});
                    descs.push_back({gs.v_conv, gs.v_conv_hist, (unsigned long long)(v_sz * 2)});
                    descs.push_back({gs.ssm,    gs.ssm_hist,    (unsigned long long)(s_sz * 4)});
                }
                if (!descs.empty()) {
                    NcRollbackDesc* d_tmp = nullptr;
                    NC_CUDA_CHECK(cudaMalloc(&d_tmp, descs.size() * sizeof(NcRollbackDesc)));
                    NC_CUDA_CHECK(cudaMemcpy(d_tmp, descs.data(), descs.size() * sizeof(NcRollbackDesc), cudaMemcpyHostToDevice));
                    g.d_rb_desc = d_tmp;
                    g.n_rb_desc = (int)descs.size();
                    g.rb_max_bytes = std::max({q_sz * 2, k_sz * 2, v_sz * 2, s_sz * 4});
                }
            }
        }
        impl_->tp_pool.run([&](int r) {
            auto& g = impl_->gpus[(size_t)r];
            if (g.n_rb_desc > 0) nc_rollback_copy(g.d_rb_desc, g.n_rb_desc, accepted, g.rb_max_bytes, g.stream);
        });
        cur_pos_ = saved_pos + accepted + 1;
        active_tokens_.resize((size_t)cur_pos_);
        if (impl_->mtp.loaded) {
            if (used_lookup) {
                if (impl_->mtp.pos < opts_.max_ctx) {
                    if (!tp_run_mtp_batch(&last_token, 2 /*d_mtp_x*/, 1, false, nullptr, false, err)) return false;
                }
                if (accepted > 0 && impl_->mtp.pos < opts_.max_ctx) {
                    const int catchup = std::min(accepted, opts_.max_ctx - impl_->mtp.pos);
                    if (!tp_run_mtp_batch(draft_ids.data(), 1 /*d_final_h*/, catchup, false, nullptr, false, err)) return false;
                }
            } else {
                impl_->mtp.pos = saved_mtp_pos + accepted + 1;
                for (int r = 0; r < TP; ++r) impl_->tp_mtp[(size_t)r].pos = impl_->mtp.pos;
            }
        }
        cudaError_t sh_errs[4] = {};
        impl_->tp_pool.run([&](int r) {
            auto& g = impl_->gpus[(size_t)r];
            sh_errs[r] = cudaMemcpyAsync(g.d_saved_last_h, g.d_final_h + (size_t)accepted * H, (size_t)H * 2u, cudaMemcpyDeviceToDevice, g.stream);
        });
        for (int r = 0; r < TP; ++r) { NC_CUDA_CHECK(sh_errs[r]); }
    } else if (impl_->mtp.loaded) {
        if (used_lookup) {
            if (impl_->mtp.pos < opts_.max_ctx) {
                if (!tp_run_mtp_batch(&last_token, 2 /*d_mtp_x*/, 1, false, nullptr, false, err)) return false;
            }
            if (accepted > 0 && impl_->mtp.pos < opts_.max_ctx) {
                const int catchup = std::min(accepted, opts_.max_ctx - impl_->mtp.pos);
                if (!tp_run_mtp_batch(draft_ids.data(), 1 /*d_final_h*/, catchup, false, nullptr, false, err)) return false;
            }
        } else {
            impl_->mtp.pos = saved_mtp_pos + accepted;
            for (int r = 0; r < TP; ++r) impl_->tp_mtp[(size_t)r].pos = impl_->mtp.pos;
            if (impl_->mtp.pos < opts_.max_ctx && accepted > 0) {
                if (!tp_run_mtp_batch(&draft_ids.back(), 1 /*d_final_h*/, 1, false, nullptr, false, err, accepted - 1)) return false;
            }
        }
    }
    return true;
}
