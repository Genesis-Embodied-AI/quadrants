# Proposed LLVM reservation failure fix

This directory contains the LLVM part of the proposed follow-up to Quadrants PR #1170.
The patch targets `llvmorg-22.1.0` in `llvm/llvm-project`.

**This patch is not applied by the Quadrants build.** Quadrants currently downloads a prebuilt LLVM SDK.
Completing the integration requires applying this patch to the SDK's LLVM source, rebuilding the SDK, and updating
the SDK release in `.github/workflows/scripts/qd_build/llvm.py`. The current SDK does not contain this fix.

## Behavior

When `ReserveAllocation` is enabled, `SectionMemoryManager::allocateSection` must use the reserved block.
If the reservation failed, or the block cannot satisfy a section request, allocation returns `nullptr`.
It cannot fall back to separate allocations whose addresses may exceed COFF's relocation range.
The default allocation policy remains unchanged when `ReserveAllocation` is disabled.

`RuntimeDyldImpl::emitSection` and `RuntimeDyldImpl::emitCommonSymbols` turn allocation failure into an LLVM `Error`.
An `Error` is a returned failure value, rather than a C++ exception or a fatal-error callback.
LLVM's object layer can then report the error and fail the pending lookup through its normal completion path.
The two paths cover ordinary object sections and storage allocated for common symbols.

The accompanying Quadrants changes consume the lookup error before raising `QD_ERROR`.
They also remove the raw pointer to the last memory manager. LLVM destroys that manager if linking fails.
For successful objects, the object layer deregisters unwind information and releases managers during `endSession()`.

This proposal addresses allocation failure and fallback. It does not change unrelated LLVM fatal-error paths or
make objects whose own layout exceeds COFF's relocation range representable.

## Apply to LLVM

From an LLVM source checkout at `llvmorg-22.1.0`, run these commands with the path to this Quadrants checkout:

```bash
git apply --check /path/to/quadrants/patches/llvm/0001-reject-section-reservation-fallback.patch
git apply /path/to/quadrants/patches/llvm/0001-reject-section-reservation-fallback.patch
```

The patch and Quadrants changes are a review proposal. They have not been built or exercised together.
