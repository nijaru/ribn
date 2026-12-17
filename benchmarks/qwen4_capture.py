"""Instrument a disposable pinned Seppia tree for Qwen4 decode comparisons."""

import argparse
import hashlib
import json
from pathlib import Path

FORWARD_SHA = "f1f5a623788140dadf36605c6f2afbf0a2e8f1703f58d75f362324a4a4c572ee"

VALIDATE_SHA = "2fccc75200186d35d92e4cf05eacfbe848fe75ca4d9da7060e78757935fdc217"

MOE_SHA = "2117b5f477e4b84effd478469f1468ad2aa8488055f48bf2195c5008df748fab"

# Insert before original line numbers; never replace the model computation.
HELPER = r"""
#include <cuda_runtime.h>
#include <fstream>
#include <cstdlib>
#include <stdexcept>
#include <vector>
namespace {
constexpr bool ribn_cold = @COLD@;
bool ribn_prefill() { return ribn_cold && std::getenv("RIBN_PREFILL") != nullptr; }
bool ribn_full() { return ribn_cold || std::getenv("RIBN_FULL") != nullptr; }
int ribn_position(const int64_t* device) {
    if (ribn_prefill()) return -1;  // Keep the paired decode files intact.
    int64_t pos = -1;
    if (cudaDeviceSynchronize() != cudaSuccess ||
        cudaMemcpy(&pos, device, sizeof(pos), cudaMemcpyDeviceToHost) != cudaSuccess)
        throw std::runtime_error("position capture failed");
    return (ribn_cold ? pos >= 0 && pos <= 4 : pos >= 2050 && pos <= 2053) ? int(pos) : -1;
}
void ribn_save(int pos, const std::string& name, const void* ptr, size_t bytes) {
    std::vector<char> buf(bytes);
    if (!ptr || cudaDeviceSynchronize() != cudaSuccess ||
        cudaMemcpy(buf.data(), ptr, bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
        throw std::runtime_error(std::string("capture failed: ") + name);
    const auto path = "capture/" + std::to_string(pos) + "-" + name;
    if (std::getenv("RIBN_REPLAY") && name.find("-project-") == std::string::npos && !name.ends_with("-project")) {
        std::ifstream prior(path, std::ios::binary);
        std::vector<char> expected(bytes);
        if (!prior.read(expected.data(), bytes) || expected != buf)
            throw std::runtime_error("forward differs from capture: " + path);
        return;
    }
    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(path, std::ios::binary);
    file.write(buf.data(), bytes);
    file.close();
}

// Reuse the live projection weights without feeding the trial output to later layers.
template<typename Linear>
void ribn_project(int pos, const std::string& name, void* input, void* output, Linear linear) {
    if (pos < 0 || !std::getenv("RIBN_REPLAY")) return;
    std::vector<char> row(4096*2), original(2048*2);
    std::ifstream file("capture/" + std::to_string(pos) + "-rust-" + name, std::ios::binary);
    if (!file.read(row.data(),row.size()) || file.peek() != EOF)
        throw std::runtime_error("invalid replay input");
    ribn_save(pos, (name+"-project").c_str(), output, original.size());
    if (cudaMemcpy(original.data(),output,original.size(),cudaMemcpyDeviceToHost)!=cudaSuccess ||
        cudaMemcpy(input,row.data(),row.size(),cudaMemcpyHostToDevice)!=cudaSuccess)
        throw std::runtime_error("projection setup failed");
    linear();
    ribn_save(pos, (name+"-project-rust").c_str(), output, original.size());
    if (cudaMemcpy(output,original.data(),original.size(),cudaMemcpyHostToDevice)!=cudaSuccess)
        throw std::runtime_error("projection restore failed");
}
}
"""

HOOKS = {
    1: HELPER,
    737: r"""
        const int ple_pos = tokens == 1 ? ribn_position(state_->dev_pos) : -1;
        if (ple_pos >= 0) {
            if (deferred || pp.embed_dim != 2048 || lw.idx != 1)
                throw std::runtime_error("unsupported PLE capture");
            ribn_save(ple_pos,"ple-input",hc_state.data,8192*2);
            ribn_save(ple_pos,"ple-history",state_->ple_conv,9*8192*4);
            ribn_save(ple_pos,"ple-embedding",ple_emb.data,2048*2);
            ribn_save(ple_pos,"ple-key",key.data,8192*2);
            ribn_save(ple_pos,"ple-value",val.data,2048*2);
        }
""",
    745: r"""
        if (ple_pos >= 0) {
            ribn_save(ple_pos,"ple-gated",gated.data,8192*2);
            ribn_save(ple_pos,"ple-normalized",gated_norm.data,8192*2);
        }
""",
    878: r"""
    const int capture_gdn = !c.is_measuring() && !is_prefill && tokens == 1 && (lw.idx <= 7 || ribn_full())
        ? ribn_position(state_->dev_pos) : -1;
    const std::string gdn_prefix = lw.idx == 0 ? "" : std::to_string(lw.idx) + "-";
    if (capture_gdn >= 0) {
        if (use_deferred || !lw.gdn.a_is_neg_exp || shape.head_map != kernels::gdn::HeadMap::tiled)
            throw std::runtime_error("unsupported GDN capture");
        auto save = [&](const char* n, const void* p, size_t bytes){ribn_save(capture_gdn,gdn_prefix+n,p,bytes);};
        save("x",qkv_in,8192*2);
        save("z",z_in,4096*2);
        save("a",merged_ba ? ba.data+32 : a.data,32*2);
        save("b",merged_ba ? ba.data : b.data,32*2);
        save("neg",lw.gdn.a_log,32*4);
        save("bias",lw.gdn.dt_bias,32*4);
        save("norm",lw.gdn.norm_w,128*4);
        save("filter",lw.gdn.conv_w,8192*4*4);
        save("history",conv_s,8192*3*4);
        save("state",rec_s,32*128*128*4);
    }
""",
    976: r"""
    if (capture_gdn >= 0) {
        ribn_save(capture_gdn,gdn_prefix+"conv",qkv_conv.data,8192*2);
        ribn_save(capture_gdn,gdn_prefix+"carry",rec_s,32*128*128*4);
        ribn_save(capture_gdn,gdn_prefix+"gated",core_out.data,4096*2);
    }
""",
    977: r"""
    if (lw.idx == 0) ribn_project(capture_gdn,"gated",core_out.data,out.data,[&]{
        run_linear_bf16(c,lw.gdn.out,core_out,out);
    });
""",
    1128: r"""
    const std::string qsa_prefix = full_idx == 0 ? "" : std::to_string(lw.idx) + "-";
    const int capture_qsa = !c.is_measuring() && !is_prefill && tokens == 1 && (full_idx <= 1 || ribn_full())
        ? ribn_position(state_->dev_pos) : -1;
    if (capture_qsa >= 0) {
        if (use_sparse == ribn_cold || deferred || state_->kv_fmt != kv::Format::fp8 || state_->rope_pos_delta)
            throw std::runtime_error("unsupported QSA capture");
        auto save = [&](const char* n, const void* p, size_t bytes){ribn_save(capture_qsa,qsa_prefix+n,p,bytes);};
        save("qg",qg_ptr,8192*2);
        save("k",k_src_ptr,512*2);
        save("v",v_src_ptr,512*2);
        if (use_sparse) save("iq",idx_src_ptr,512*2);
        save("ik",merged_idx_qk ? idx_src_ptr+512 : k_idx.data,128*2);
        save("qw",lw.qsa.q_norm,256*4);
        save("kw",lw.qsa.k_norm,256*4);
        save("iqw",lw.qsa.idx_q_norm,128*4);
        save("ikw",lw.qsa.idx_k_norm,128*4);
        save("tail",state_->qsa_k_tail[full_idx],512*4);
    }
""",
    1398: r"""
    if (full_idx == 0) ribn_project(capture_qsa,"attention",attn_out.data,out.data,[&]{
        run_linear_bf16(c,lw.qsa.o,attn_out,out);
    });
""",
    1548: r"""
            if (lw.idx <= 7 || ribn_full()) {
                const int pos = tokens == 1 ? ribn_position(state_->dev_pos) : -1;
                if (pos >= 0) {
                    if (is_exl3_moe || cache.active() || cvec_dir)
                        throw std::runtime_error("unsupported MoE capture");
                    const auto prefix = std::to_string(lw.idx) + "-";
                    ribn_save(pos,prefix+"ids",top_idx.data,8*4);
                    ribn_save(pos,prefix+"weights",top_wts.data,8*4);
                    ribn_save(pos,prefix+"shared-logit",shared_gate.data,2);
                    ribn_save(pos,prefix+"shared",shared_out.data,2048*2);
                    ribn_save(pos,prefix+"routed",moe_acc.data,2048*4);
                }
            }
""",
    1629: r"""
        if (coupled_pos >= 0)
            ribn_save(coupled_pos,coupled_name+"attn-input",x.data,2048*2);
""",
    1635: r"""
        if (coupled_pos >= 0) {
            ribn_save(coupled_pos,coupled_name+"before",hc_state.data,8192*2);
            ribn_save(coupled_pos,coupled_name+"attn-inject",inj.data,4*4);
            ribn_save(coupled_pos,coupled_name+"projection",attn_out.data,2048*2);
        }
""",
    1604: r"""
    const bool first_prefill = ribn_prefill() && is_prefill && layer_idx == 0 && pos0 == 0;
    const int coupled_pos = !c.is_measuring() && tokens == 1 && (layer_idx <= 7 || ribn_full())
        ? (is_prefill ? (first_prefill ? 0 : -1) : ribn_position(state_->dev_pos)) : -1;
    const auto coupled_name = first_prefill ? "prefill-" : std::to_string(layer_idx) + "-";
""",
    1656: r"""
        if (coupled_pos >= 0) {
            ribn_save(coupled_pos,coupled_name+"residual",hc_state.data,8192*2);
            ribn_save(coupled_pos,coupled_name+"normed",hc_norm.data,8192*2);
            ribn_save(coupled_pos,coupled_name+"mixed",x.data,2048*2);
            ribn_save(coupled_pos,coupled_name+"inject",inj.data,4*4);
        }
""",
    1662: r"""
        if (coupled_pos >= 0)
            ribn_save(coupled_pos,coupled_name+"after",hc_state.data,8192*2);
""",
    1739: r"""
    const int head_pos = !c.is_measuring() && m == 1 && ribn_full()
        ? ribn_position(state_->dev_pos) : -1;
""",
    1788: r"""
        if (head_pos >= 0) {
            ribn_save(head_pos,"head-mixed",final_h.data,2048*2);
            ribn_save(head_pos,"logits",state_->dev_logits,model_.vocab_size*4);
        }
""",
    1315: r"""
            if (capture_qsa >= 0) {
                const int len = capture_qsa+1;
                if (len >= 4) ribn_save(capture_qsa,qsa_prefix+"pool",state_->qsa_k_pool[full_idx],(len/4)*128);
                if (use_sparse) ribn_save(capture_qsa,qsa_prefix+"blocks",sel_blocks.data,512*4);
                ribn_save(capture_qsa,qsa_prefix+"kc",dec.k_cache,len*512);
                ribn_save(capture_qsa,qsa_prefix+"vc",dec.v_cache,len*512);
                ribn_save(capture_qsa,qsa_prefix+"attention",attn_out.data,4096*2);
            }
""",
}


# The route tensors live only inside nn::MoE::prefill. Scope the observer to
# block zero instead of counting calls (which would include workspace sizing).
OBSERVER = """
#include <cstddef>
inline thread_local void (*ribn_moe_save)(const char*, const void*, std::size_t) = nullptr;
"""

COLD_HOOKS = {
    1533: r"""
                if (lw.idx == 0 && tokens == 1 && ribn_position(state_->dev_pos) == 0)
                    ribn_save(0,"0-activation",up_act.data,8*512*2);
""",
    1576: r"""
    const bool trace_moe = ribn_prefill() && !c.is_measuring() && lw.idx == 0 && tokens == 1;
    if (trace_moe) {
        if (cache.active() || cvec_dir || shape.top_k != 8 || shape.inter != 512 || hidden != 2048)
            throw std::runtime_error("unsupported prefill MoE capture");
        ribn_moe_save = [](const char* name, const void* data, std::size_t bytes) {
            ribn_save(0, std::string("prefill-") + name, data, bytes);
        };
    }
""",
    1577: r"""
    if (trace_moe) {
        ribn_moe_save("shared-logit",shared_gate.data,2);
        ribn_moe_save("shared",shared_out.data,2048*2);
        ribn_moe_save("routed",moe_bf16.data,2048*2);
        ribn_moe_save = nullptr;
    }
""",
}

MOE_HOOK = r"""
        if (ribn_moe_save) {
            ribn_moe_save("ids",idx.data,8*4);
            ribn_moe_save("weights",wts.data,8*4);
            ribn_moe_save("activation",act.data,8*512*2);
            ribn_moe_save("down",down_buf.data,8*2048*2);
        }
"""


# MOE_HOOK reports per-token byte counts. The stage capture saves
# contiguous rows for every layer and the block-zero injection operands.
PREFILL_MOE_HOOKS = {
    878: r"""
    if (!c.is_measuring() && !is_prefill && tokens == 1 && ribn_position(state_->dev_pos) == @PROMPT@) {
        if (use_deferred) throw std::runtime_error("expected materialized GDN carry");
        const std::string prefix = lw.idx == 0 ? "" : std::to_string(lw.idx) + "-";
        ribn_save(@PROMPT@, prefix + "state", rec_s, 32*128*128*4);
    }
""",
    1604: r"""
    const int coupled_pos = !c.is_measuring() && !is_prefill && tokens == 1
        ? ribn_position(state_->dev_pos) : -1;
    const auto coupled_name = std::to_string(layer_idx) + "-";
""",
    951: r"""
            if (!c.is_measuring() && is_prefill && tokens == @PROMPT@) {
                const auto prefix = "prefill-" + std::to_string(lw.idx) + "-";
                ribn_save(0, prefix + "conv", qkv_conv.data, tokens*qkv_dim*2);
                ribn_save(0, prefix + "g", g_buf.data, tokens*shape.v_heads*4);
                ribn_save(0, prefix + "beta", beta_buf.data, tokens*shape.v_heads*4);
                ribn_save(0, prefix + "core", core_out.data, tokens*val_dim*2);
            }
""",
    975: r"""
    if (!c.is_measuring() && is_prefill && tokens == @PROMPT@)
        ribn_save(0, "prefill-" + std::to_string(lw.idx) + "-heads", core_out.data, tokens*val_dim*2);
""",
    1395: r"""
    if (!c.is_measuring() && is_prefill && tokens == @PROMPT@)
        ribn_save(0, "prefill-" + std::to_string(lw.idx) + "-heads", attn_out.data,
                  tokens*q_heads*head_dim*2);
""",
    1629: HOOKS[1629]
    + r"""
        if (!c.is_measuring() && is_prefill && tokens == @PROMPT@ && pos0 == 0)
            ribn_save(0, "prefill-" + std::to_string(layer_idx) + "-attn-input", x.data, tokens*hidden*2);
""",
    1635: HOOKS[1635],
    1662: HOOKS[1662],
    1576: r"""
    const bool trace_moe = !c.is_measuring() && tokens == @PROMPT@;
    if (trace_moe) {
        if (cache.active() || cvec_dir || shape.top_k != 8 || shape.inter != 512 || hidden != 2048)
            throw std::runtime_error("unsupported prefill MoE capture");
        static thread_local int layer;
        layer = lw.idx;
        ribn_moe_save = [](const char* name, const void* data, std::size_t row_bytes) {
            ribn_save(0, "prefill-moe-" + std::to_string(layer) + "-" + name, data, @PROMPT@*row_bytes);
        };
        ribn_moe_save("x", x.data, 2048*2);
        ribn_moe_save("shared", shared_out.data, 2048*2);
    }
""",
    1577: r"""
    if (trace_moe) {
        ribn_moe_save("out", moe_bf16.data, 2048*2);
        ribn_moe_save = nullptr;
    }
""",
    1636: r"""
        if (!c.is_measuring() && is_prefill && tokens == @PROMPT@ && pos0 == 0)
            ribn_save(0, "prefill-" + std::to_string(layer_idx) + "-attn-out", attn_out.data,
                      tokens * hidden * 2);
""",
    1657: r"""
        if (!c.is_measuring() && is_prefill && tokens == @PROMPT@ && pos0 == 0 && layer_idx == 0) {
            ribn_save(0, "prefill-0-residual", hc_state.data, tokens*hidden*hc_count*2);
            ribn_save(0, "prefill-0-inject", inj.data, tokens*hc_count*4);
        }
""",
    1663: r"""
        if (!c.is_measuring() && is_prefill && tokens == @PROMPT@ && pos0 == 0)
            ribn_save(0, "prefill-" + std::to_string(layer_idx) + "-after", hc_state.data,
                      tokens*hidden*hc_count*2);
""",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="disposable Seppia source root")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--boundary",
        action="store_true",
        help="capture four-token prefill inputs and continued decode state (--prefill-tail 4)",
    )
    mode.add_argument(
        "--prompt-tokens",
        type=int,
        help="capture the final prefill and three decode heads (--prefill-tail 4)",
    )
    mode.add_argument(
        "--sparse-transition",
        nargs="?",
        type=int,
        const=2048,
        metavar="PROMPT",
        help="capture indexed prefill and four sparse decode steps (--prefill-tail 5)",
    )
    mode.add_argument(
        "--cold",
        action="store_true",
        help="decode positions 0–4 from reset instead of prefilling",
    )
    mode.add_argument(
        "--prefill-moe",
        nargs="?",
        type=int,
        choices=(4, 33, 64),
        const=4,
        help="capture prefill stages for all layers (default 4 tokens; --prefill-tail 4)",
    )
    args = parser.parse_args()
    path = args.source / "src/models/qwen4/forward.cpp"
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != FORWARD_SHA:
        parser.error("expected pristine pinned forward.cpp")
    if args.cold or args.prefill_moe:
        moe = args.source / "src/nn/moe.cpp"
        moe_source = moe.read_bytes()
        if hashlib.sha256(moe_source).hexdigest() != MOE_SHA:
            parser.error("expected pristine pinned moe.cpp")
        moe_lines = moe_source.decode().splitlines(keepends=True)
        moe_lines.insert(358 - 1, MOE_HOOK)
        if args.prefill_moe:
            moe_lines.insert(
                264 - 1,
                '        if (ribn_moe_save) ribn_moe_save("scores", logits, shape.experts*4);\n',
            )
    if args.cold:
        driver = args.source / "src/engine/validate.cpp"
        original = driver.read_bytes()
        if hashlib.sha256(original).hexdigest() != VALIDATE_SHA:
            parser.error("expected pristine pinned validate.cpp")
        # The ppl driver always calls prefill for the first logit. Keep the
        # reset but use the same decode entry point as the remaining tokens.
        code = original.decode()
        start = code.index("    const models::PrefillRequest req{")
        cold_driver = (
            "#include <cstdlib>\n"
            + code[:start]
            + """    if (ids.size() != 1)
        throw std::invalid_argument("expected one cold token");
    if (!std::getenv("RIBN_PREFILL")) return decode_logits(ids.front(), 0);
"""
            + code[start:]
        )
    lines = source.decode().splitlines(keepends=True)
    hooks = HOOKS | COLD_HOOKS if args.cold else HOOKS
    count = 6 if args.cold else 2055
    if args.prefill_moe:
        count = args.prefill_moe + 4
        hooks = {
            line: hook.replace("@PROMPT@", str(args.prefill_moe))
            for line, hook in PREFILL_MOE_HOOKS.items()
        }
    if args.boundary:
        # Same short, dense attention as --cold, but leave the ppl prefill intact.
        count = 8
        hooks = {line: HOOKS[line] for line in (878, 976, 1128, 1315, 1604, 1635)}
        hooks[1] = HELPER.replace("pos >= 0 && pos <= 4", "pos >= 4 && pos <= 6")
        hooks[1607] = r"""
    if (!c.is_measuring() && is_prefill && tokens == 4 && pos0 == 0)
        ribn_save(0, "prefill-" + std::to_string(layer_idx) + "-before", hc_state.data,
                  tokens * hidden * hc_count * 2);
"""
    if args.prompt_tokens is not None:
        # The driver can split the prompt across calls. Leave three
        # teacher-forced decode rows within the 2,048-key dense regime.
        if not 2 <= args.prompt_tokens <= 2045:
            parser.error("expected a dense prompt of 2–2045 tokens")
        count = args.prompt_tokens + 4
        hooks = {}
    if args.sparse_transition is not None:
        if not 2048 <= args.sparse_transition <= 2108:
            parser.error("sparse prompt must contain 2048..2108 tokens")
        count = args.sparse_transition + 5
        hooks = {
            1315: r"""
            const int pos = ribn_position(state_->dev_pos);
            if (pos < 2048 || pos > 2111 || tokens != 1 || !use_sparse ||
                state_->kv_fmt != kv::Format::fp8 || deferred)
                throw std::runtime_error("expected sparse continuation");
            const auto prefix = std::to_string(lw.idx) + "-";
            auto save = [&](const char* name, const void* data, size_t bytes) {
                ribn_save(pos, prefix+name, data, bytes);
            };
            save("index-keys",k_idx.data,128*2);
            save("index-query",q_idx.data,512*2);
            save("pool",state_->qsa_k_pool[full_idx],((pos+1)/4)*128);
            save("blocks",sel_blocks.data,512*4);
""",
            1394: r"""
            if (use_sparse) {
                const auto prefix = std::to_string(lw.idx) + "-";
                const int skip = std::max(0,2048-pos0);
                ribn_save(pos0, prefix+"prefill-blocks", sel_blocks.data+skip*512,
                          (tokens-skip)*512*4);
                ribn_save(pos0, prefix+"prefill-pool", state_->qsa_k_pool[full_idx],
                          ((pos0+tokens)/4)*128);
            }
""",
        }
    if args.prompt_tokens is not None or args.prefill_moe or args.sparse_transition:
        # Keep the normal ppl driver and record actual chunk offsets.
        hooks = hooks | {
            1: HELPER.replace("pos >= 2050 && pos <= 2053", "pos >= 0 && pos < 4096"),
            1739: HOOKS[1739].replace(" && ribn_full()", ""),
            1788: HOOKS[1788],
            2343: r"""
        if (auto out = std::ofstream("capture/prefill.tsv", std::ios::app);
            !(out << pos0 << '\t' << n << '\n'))
            throw std::runtime_error("prefill schedule capture failed");
""",
            2477: r"""
            ribn_save(pos0 + n - 1, "prefill-head-mixed", final_h.data, 2048*2);
            ribn_save(pos0 + n - 1, "prefill-logits", state_->dev_logits, model_.vocab_size*4);
""",
        }
    short = args.cold or args.boundary
    for line, hook in sorted(hooks.items(), reverse=True):
        lines.insert(line - 1, hook.replace("@COLD@", "true" if short else "false"))
    (args.source / "capture").mkdir(mode=0o700)
    ids = [100 + (i * 197 + i // 19) % 30000 for i in range(count)]
    with (args.source / "capture/input.json").open("x") as file:
        json.dump([{"domain": "probe", "token_ids": ids}], file)
    if args.cold or args.prefill_moe:
        lines.insert(0, OBSERVER)
        moe.write_text(OBSERVER + "".join(moe_lines))
    if args.cold:
        driver.write_text(cold_driver)
    path.write_text("".join(lines))


if __name__ == "__main__":
    main()
