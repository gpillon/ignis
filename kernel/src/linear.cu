// ignis kernel leaf: the public `ops::linear` entry point (ADR 0009 program
// layer, on top of the ADR 0010 vendored ops).
//
// Ours, not vendored (kernel/vendor/VENDOR.md): the reference's
// `src/ops/linear/linear.cpp` dispatches across every weight qtype it
// registers (Q4/Q5/Q6/W8/BF16/NVFP4/FP8), so vendoring it verbatim would pull
// in every op family's dispatch header at once — including families this
// ticket does not vendor, which would break the build. Editing it to drop
// those branches would be a structural change, not the kind of local patch
// VENDOR.md's patch policy is for. So this file is leaf code that implements
// the reference's own public header, which *is* vendored byte-identical
// because it has no dependency on any op family
// (`kernel/vendor/include/ninfer/ops/linear.h`): same namespace, same
// `ops::linear` / `ops::LinearPolicy` / `ops::linear_workspace_capacity_bytes`
// signatures, so the vendored reference tests (`test_nvfp4_a16.cpp`,
// `test_bf16_a16.cpp`, `test_w8_a16.cpp` and their harness) link against this
// and never notice the split.
//
// P1-09 (GitHub #45) vendors NVFP4 (codec/format/config/dispatch/GEMV/
// small-T; the large-T W4A4/TMA sources compile but are verified only at G2).
// P1-10 (GitHub #46) adds the BF16 and W8G32 arms (their dispatch headers
// need no workspace, so `dispatch_linear`'s `workspace` parameter stays
// NVFP4-only). GitHub #177 adds the Q4/Q5/Q6 row-split arms the vision tower
// is stored in. FP8 is in the reference's registry but never used by this
// model's artifact, so it stays unsupported here.
//
// 2026-09-29: an NVFP4 A16Only call wide enough goes to our own tensor-core
// route (kernel/include/ignis_nvfp4_a16_mma.h) instead of the vendored GEMV
// slices; every other NVFP4 call is still the vendored dispatch's
// (docs/findings/2026-09-29-a16-nvfp4-on-the-tensor-cores.md). GitHub #521:
// how wide is the call's to say, through `ignis_linear_a16`, our own entry
// beside the reference's overloads, which keep the general widths.
//
// GitHub #812: the NVFP4 matrices of Qwen4-35B-A3B's DFlash2 drafter, which the vendored registry
// does not know, run on the same kernels from kernel/src/dflash2_linear.cu.

#include "ninfer/ops/linear.h"

#include "dflash2_linear.h"
#include "dflash2_shapes.h"
#include "ignis_nvfp4_a16_mma.h"

#include "ops/linear/bf16/bf16_dispatch.h"
#include "ops/linear/nvfp4/nvfp4_config.h"
#include "ops/linear/nvfp4/nvfp4_dispatch.h"
#include "ops/linear/nvfp4/nvfp4_format.h"
#include "ops/linear/q4/q4_dispatch.h"
#include "ops/linear/q5/q5_dispatch.h"
#include "ops/linear/q6/q6_dispatch.h"
#include "ops/linear/w8/w8_dispatch.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

std::int64_t checked_numel(const Tensor& tensor, const char* label) {
    std::int64_t total = 1;
    for (const std::int32_t extent : tensor.ne) {
        if (extent <= 0) {
            throw std::invalid_argument(std::string("linear: ") + label +
                                        " dimensions must be positive");
        }
        if (total > std::numeric_limits<std::int64_t>::max() / extent) {
            throw std::overflow_error("linear: tensor size overflows int64");
        }
        total *= extent;
    }
    return total;
}

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void validate_linear_policy(LinearPolicy policy) {
    switch (policy) {
    case LinearPolicy::A16Only:
    case LinearPolicy::AllowA8:
    case LinearPolicy::AllowA4:
        return;
    }
    throw std::invalid_argument("linear: invalid compute policy");
}

void validate_linear_semantics(const Tensor& x, const Weight& w, const Tensor& out,
                               LinearPolicy policy) {
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument("linear: x/out must be BF16");
    }
    (void)checked_numel(x, "x");
    (void)checked_numel(out, "out");
    if (x.ne[2] != 1 || x.ne[3] != 1) {
        throw std::invalid_argument("linear: x must have shape [K,T]");
    }
    if (out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("linear: out must have shape [N,T]");
    }
    if (w.n <= 0 || w.k <= 0) {
        throw std::invalid_argument("linear: weight n/k must be positive");
    }
    if (x.ne[0] != w.k || out.ne[0] != w.n || out.ne[1] != x.ne[1]) {
        throw std::invalid_argument("linear: expected [K,T] x [N,K] -> [N,T]");
    }
    if (!x.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("linear: x/out must be contiguous");
    }
    if (!aligned_to(x.data, 16) || !aligned_to(out.data, 16)) {
        throw std::invalid_argument("linear: x/out must be non-null and 16-byte aligned");
    }
    validate_linear_policy(policy);
}

void dispatch_linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                     WorkspaceArena* workspace, IgnisA16Call call, cudaStream_t stream) {
    switch (w.qtype) {
    case QType::NVFP4:
        // A wide A16 call goes to the tensor cores instead of the vendored GEMV family's
        // 32-column slices (kernel/include/ignis_nvfp4_a16_mma.h), how wide by `call` (#521).
        // AllowA4 keeps the vendored resolver, which picks W4A4 for the backbone at these widths.
        if (policy == LinearPolicy::A16Only &&
            ignis_nvfp4_a16_mma_applies(w.n, w.k, x.ne[1], call)) {
            (void)detail::validate_nvfp4_weight(w, "nvfp4 linear");
            ignis_nvfp4_a16_mma(x, w, out, stream);
            return;
        }
        if (policy == LinearPolicy::A16Only && ignis::dflash2::Qwen4Nvfp4Shapes::has(w.n, w.k)) {
            (void)detail::validate_nvfp4_weight(w, "nvfp4 linear");
            ignis::dflash2::nvfp4_a16(x, w, out, stream);
            return;
        }
        detail::nvfp4_dispatch(x, w, out, policy, workspace, stream);
        return;
    case QType::BF16_CTRL:
        detail::bf16_dispatch(x, w, out, policy, stream);
        return;
    case QType::W8G32_F16S:
        detail::w8_dispatch(x, w, out, policy, stream);
        return;
    case QType::Q4G64_F16S:
        detail::q4_dispatch(x, w, out, policy, stream);
        return;
    case QType::Q5G64_F16S:
        detail::q5_dispatch(x, w, out, policy, stream);
        return;
    case QType::Q6G64_F16S:
        detail::q6_dispatch(x, w, out, policy, stream);
        return;
    default:
        break;
    }
    throw std::invalid_argument(
        "linear: unsupported weight qtype (only NVFP4/BF16/W8G32/Q4/Q5/Q6 are vendored here)");
}

} // namespace

std::size_t linear_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                            std::int32_t input_rows, LinearPolicy policy,
                                            std::int32_t min_tokens, std::int32_t max_tokens) {
    validate_linear_policy(policy);
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("linear workspace: invalid token interval");
    }
    switch (qtype) {
    case QType::NVFP4:
        if (!detail::is_nvfp4_linear_problem(output_rows, input_rows) ||
            (policy != LinearPolicy::A16Only && policy != LinearPolicy::AllowA4)) {
            throw std::invalid_argument("linear workspace: unsupported NVFP4 profile");
        }
        return detail::nvfp4_linear_workspace_capacity_bytes(output_rows, input_rows, policy,
                                                             min_tokens, max_tokens);
    case QType::BF16_CTRL:
        (void)detail::select_bf16_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_bf16_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::W8G32_F16S:
        (void)detail::select_w8_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_w8_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::Q4G64_F16S:
        (void)detail::select_q4_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q4_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::Q5G64_F16S:
        (void)detail::select_q5_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q5_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::Q6G64_F16S:
        (void)detail::select_q6_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q6_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    default:
        break;
    }
    throw std::invalid_argument(
        "linear workspace: unsupported weight qtype (only NVFP4/BF16/W8G32/Q4/Q5/Q6 are vendored here)");
}

void linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
            WorkspaceArena& workspace, cudaStream_t stream) {
    validate_linear_semantics(x, w, out, policy);
    dispatch_linear(x, w, out, policy, &workspace, IgnisA16Call::General, stream);
}

void linear(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    validate_linear_semantics(x, w, out, LinearPolicy::A16Only);
    dispatch_linear(x, w, out, LinearPolicy::A16Only, nullptr, IgnisA16Call::General, stream);
}

} // namespace ninfer::ops

void ignis_linear_a16(const ninfer::Tensor& x, const ninfer::Weight& w, ninfer::Tensor& out,
                      IgnisA16Call call, cudaStream_t stream) {
    using ninfer::ops::LinearPolicy;
    ninfer::ops::validate_linear_semantics(x, w, out, LinearPolicy::A16Only);
    ninfer::ops::dispatch_linear(x, w, out, LinearPolicy::A16Only, nullptr, call, stream);
}
