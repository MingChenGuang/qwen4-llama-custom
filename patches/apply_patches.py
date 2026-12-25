#!/usr/bin/env python3
"""Apply targeted zero-loss performance patches to upstream ggml-org/llama.cpp."""
import pathlib
import sys


def ensure_include(path: pathlib.Path, header: str) -> None:
    text = path.read_text(encoding="utf-8")
    inc = f"#include {header}"
    if inc not in text:
        path.write_text(inc + "\n" + text, encoding="utf-8")
        print(f"[OK] Added {inc} -> {path}")


def patch_file(path: pathlib.Path, old: str, new: str, name: str) -> None:
    text = path.read_text(encoding="utf-8")
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{name}] expected 1 match in {path}, found {count}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"[OK] Applied {name} -> {path}")


def main() -> None:
    root = pathlib.Path(sys.argv[1]).resolve()

    # Patch 1: Separate decode/speculative-verify (P-cores only) from real long-prompt prefill (all 24 P+E cores)
    # Controlled by env LLAMA_BATCH_THREAD_THRESHOLD (default 32; set to 1 to restore upstream behavior).
    ctx_cpp = root / "src" / "llama-context.cpp"
    ensure_include(ctx_cpp, "<cstdlib>")
    patch_file(
        ctx_cpp,
        "    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);",
        """    static const uint32_t batch_thr = []() {
        const char * e = std::getenv("LLAMA_BATCH_THREAD_THRESHOLD");
        if (e && e[0] != '\\0') {
            const int v = std::atoi(e);
            if (v > 0) {
                return (uint32_t) v;
            }
        }
        return 32u;
    }();
    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens >= batch_thr);""",
        "Patch #1: Dual-threadpool batch threshold (LLAMA_BATCH_THREAD_THRESHOLD)",
    )

    # Patch 2: Optional env override LLAMA_MOE_PIN_MAX_MIB for 32 GB Windows hosts
    # Default (unset) preserves upstream behavior (ram_total/2 - 4 GiB).
    moe_cpp = root / "src" / "llama-moe-cache.cpp"
    ensure_include(moe_cpp, "<cstdlib>")
    patch_file(
        moe_cpp,
        "        const size_t margin = 4ull*1024*1024*1024;\n"
        "        size_t budget       = ram_total/2 > margin ? ram_total/2 - margin : 0;",
        """        const size_t margin = 4ull*1024*1024*1024;
        size_t budget       = ram_total/2 > margin ? ram_total/2 - margin : 0;
        if (const char * pin_env = std::getenv("LLAMA_MOE_PIN_MAX_MIB")) {
            const long long mib = std::atoll(pin_env);
            if (mib > 0) {
                budget = (size_t) mib * 1024ull * 1024ull;
            }
        }""",
        "Patch #2: Configurable MoE pin budget (LLAMA_MOE_PIN_MAX_MIB)",
    )

    print("All patches applied cleanly.")


if __name__ == "__main__":
    main()
