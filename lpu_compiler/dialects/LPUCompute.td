ifndef LPU_COMPUTE_TD
#define LPU_COMPUTE_TD

include "lpu_compiler/dialects/LPUBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// Compute Dialect: MXM/VXM instruction abstraction
//===----------------------------------------------------------------------===//

def LPU_MXMComputeOp : LPU_Op<"mxm.compute", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
    let summary = "Matrix multiply unit (MXM) instruction";
    let description = [{
        Models the GROQ TSP MXM operation: C = A @ B. The tile sizes are
        fixed by hardware and encoded in the tile attribute.
    }];
    let arguments = (ins
        AnyRankedTensor:$a,
        AnyRankedTensor:$b,
        AnyRankedTensor:$c,
        I64ArrayAttr:$tile
    );
    let assemblyFormat = "$a `,` $b `->` $c attr-dict `:` type($a) `,` type($b) `->` type($c)";
}

def LPU_VXMComputeOp : LPU_Op<"vxm.compute", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
    let summary = "Vector execution unit (VXM) instruction";
    let description = [{
        Element-wise SIMD operation executed on VXM lanes.
    }];
    let arguments = (ins
        AnyRankedTensor:$input,
        AnyRankedTensor:$output,
        StrAttr:$op
    );
    let assemblyFormat = "$input `->` $output attr-dict `:` type($input) `->` type($output)";
}

def LPU_PrefetchOp : LPU_Op<"prefetch", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
    let summary = "Explicit prefetch into SRAM";
    let arguments = (ins
        FlatSymbolRefAttr:$buffer,
        I64Attr:$offset,
        I64Attr:$length
    );
    let assemblyFormat = "$buffer `[` $offset `:` $length `]` attr-dict";
}

#endif // LPU_COMPUTE_TD
