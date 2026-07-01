ifndef LPU_NETWORK_TD
#define LPU_NETWORK_TD

include "lpu_compiler/dialects/LPUBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// Network Dialect: NoC routing between TSP clusters
//===----------------------------------------------------------------------===//

def LPU_RouteOp : LPU_Op<"net.route", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
    let summary = "Route a tensor through the NoC to destination TSPs";
    let arguments = (ins
        AnyRankedTensor:$data,
        I64Attr:$noc_address,
        I64ArrayAttr:$destination,
        OptionalAttr<I64Attr>:$priority
    );
    let assemblyFormat = "$data `via` `noc` `[` $noc_address `]` `dest` $destination attr-dict `:` type($data)";
}

def LPU_BroadcastOp : LPU_Op<"net.broadcast", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
    let summary = "Broadcast a tensor to multiple TSP clusters";
    let arguments = (ins
        AnyRankedTensor:$data,
        I64ArrayAttr:$destinations
    );
    let assemblyFormat = "$data `to` $destinations attr-dict `:` type($data)";
}

#endif // LPU_NETWORK_TD
