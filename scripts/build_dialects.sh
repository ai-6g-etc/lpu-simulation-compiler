#!/usr/bin/env bash
# Build script stub: generate MLIR C++ boilerplate from TableGen dialect files.
# Requires LLVM/MLIR to be built and mlir-tblgen in PATH.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
DIALECT_DIR="$PROJECT_ROOT/lpu_compiler/dialects"
BUILD_DIR="$PROJECT_ROOT/build/dialects"

LLVM_BUILD_DIR="${LLVM_BUILD_DIR:-$PROJECT_ROOT/third_party/llvm-project/build}"
MLIR_TBLGEN="${MLIR_TBLGEN:-$LLVM_BUILD_DIR/bin/mlir-tblgen}"

if ! command -v "$MLIR_TBLGEN" &> /dev/null; then
    echo "mlir-tblgen not found at $MLIR_TBLGEN"
    echo "Set LLVM_BUILD_DIR or MLIR_TBLGEN, or build LLVM/MLIR first."
    exit 1
fi

mkdir -p "$BUILD_DIR"

for td in "$DIALECT_DIR"/LPU*.td; do
    base=$(basename "$td" .td)
    echo "Generating $base ..."
    "$MLIR_TBLGEN" -gen-op-defs "$td" \
        -I "$LLVM_BUILD_DIR/include" \
        -I "$DIALECT_DIR" \
        -o "$BUILD_DIR/${base}.cpp.inc"
    "$MLIR_TBLGEN" -gen-op-decls "$td" \
        -I "$LLVM_BUILD_DIR/include" \
        -I "$DIALECT_DIR" \
        -o "$BUILD_DIR/${base}.h.inc"
done

echo "Dialect generation complete. Outputs in $BUILD_DIR"
