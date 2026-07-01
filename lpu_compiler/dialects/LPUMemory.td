ifndef LPU_MEMORY_TD
#define LPU_MEMORY_TD

include "lpu_compiler/dialects/LPUBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// Memory Dialect: hierarchical on-chip SRAM abstraction
//===----------------------------------------------------------------------===//

def LPU_MemorySpaceAttr : LPU_Attr<"MemorySpace"> {
    let summary = "SRAM address space descriptor";
    let parameters = (ins
        "uint64_t":$size,
        "uint64_t":$latency_cycles,
        "StringAttr":$kind
    );
    let assemblyFormat = "`<` $size `,` $latency_cycles `,` $kind `>`";
}

def LPU_MemorySpaceOp : LPU_Op<"memory.space", [Symbol]> {
    let summary = "Declare a named SRAM address space";
    let arguments = (ins
        SymbolNameAttr:$sym_name,
        LPU_MemorySpaceAttr:$space
    );
    let assemblyFormat = "$sym_name attr-dict `:` $space";
}

def LPU_AllocOp : LPU_Op<"memory.alloc", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
    let summary = "Allocate a buffer in an SRAM space";
    let arguments = (ins
        SymbolNameAttr:$sym_name,
        MemRefRankOf<[F16, F32, BF16], [1,2,3,4]>:$memref,
        FlatSymbolRefAttr:$space
    );
    let assemblyFormat = "$sym_name `:` $memref `in` $space attr-dict";
}

def LPU_LoadOp : LPU_Op<"memory.load", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
    let summary = "Load a tensor slice from SRAM";
    let arguments = (ins
        FlatSymbolRefAttr:$buffer,
        Variadic<Index>:$indices
    );
    let results = (outs AnyRankedTensor:$result);
    let assemblyFormat = "$buffer `[` $indices `]` attr-dict `:` type($result)";
}

def LPU_StoreOp : LPU_Op<"memory.store", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
    let summary = "Store a tensor slice into SRAM";
    let arguments = (ins
        AnyRankedTensor:$value,
        FlatSymbolRefAttr:$buffer,
        Variadic<Index>:$indices
    );
    let assemblyFormat = "$value `,` $buffer `[` $indices `]` attr-dict `:` type($value)";
}

#endif // LPU_MEMORY_TD
