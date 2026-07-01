ifndef LPU_BASE_TD
#define LPU_BASE_TD

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/DialectBase.td"
include "mlir/IR/OpBase.td"

//===----------------------------------------------------------------------===//
// LPU Dialect
//===----------------------------------------------------------------------===//

def LPU_Dialect : Dialect {
    let name = "lpu";
    let summary = "A dialect for GROQ-like LPU data-flow AI chips";
    let description = [{
        The `lpu` dialect models the software-defined hardware abstraction of
        GROQ-like Tensor Streaming Processor (TSP) architectures. It provides
        operations for deterministic data streaming, hierarchical on-chip SRAM,
        MXM/VXM compute instructions, network-on-chip routing, and hardware
        synchronization counters.
    }];
    let cppNamespace = "::mlir::lpu";
}

class LPU_Type<string name, list<Trait> traits = []>
    : TypeDef<LPU_Dialect, name, traits>;

class LPU_Attr<string name, list<Trait> traits = []>
    : AttrDef<LPU_Dialect, name, traits>;

class LPU_Op<string mnemonic, list<Trait> traits = []>
    : Op<LPU_Dialect, mnemonic, traits>;

#endif // LPU_BASE_TD
