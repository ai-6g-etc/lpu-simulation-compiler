ifndef LPU_SYNC_TD
#define LPU_SYNC_TD

include "lpu_compiler/dialects/LPUBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// Sync Dialect: deterministic hardware/software alignment counters
//===----------------------------------------------------------------------===//

def LPU_BarrierOp : LPU_Op<"sync.barrier", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
    let summary = "Insert a hardware alignment barrier";
    let arguments = (ins
        FlatSymbolRefAttr:$name,
        I64Attr:$hac_counter
    );
    let assemblyFormat = "$name `:` $hac_counter attr-dict";
}

def LPU_CheckOp : LPU_Op<"sync.check", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
    let summary = "Check hardware alignment counter status";
    let arguments = (ins
        FlatSymbolRefAttr:$name,
        I64Attr:$hac_status
    );
    let assemblyFormat = "$name `:` $hac_status attr-dict";
}

#endif // LPU_SYNC_TD
