ifndef LPU_STREAM_TD
#define LPU_STREAM_TD

include "lpu_compiler/dialects/LPUBase.td"
include "mlir/IR/OpAsmInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// Stream Dialect: deterministic tensor streaming between TSP units
//===----------------------------------------------------------------------===//

def LPU_StreamType : LPU_Type<"Stream"> {
    let summary = "A typed data stream";
    let description = [{
        Represents a deterministic FIFO-like stream of tensors consumed/produced
        by TSP functional units. The element type is a ranked tensor.
    }];
    let parameters = (ins "Type":$elementType);
    let assemblyFormat = "`<` $elementType `>`";
}

def LPU_ChannelOp : LPU_Op<"channel", [Symbol]> {
    let summary = "Declare a named stream channel";
    let arguments = (ins SymbolNameAttr:$sym_name, TypeAttrOf<LPU_StreamType>:$type);
    let assemblyFormat = "$sym_name attr-dict `:` $type";
}

def LPU_StreamWriteOp : LPU_Op<"stream.write", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
    let summary = "Write a tensor into a stream channel";
    let arguments = (ins
        FlatSymbolRefAttr:$channel,
        I64Attr:$index,
        AnyRankedTensor:$value
    );
    let assemblyFormat = "$channel `[` $index `]` `,` $value attr-dict `:` type($value)";
}

def LPU_StreamReadOp : LPU_Op<"stream.read", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
    let summary = "Read a tensor from a stream channel into a buffer";
    let arguments = (ins
        FlatSymbolRefAttr:$channel,
        I64Attr:$index,
        AnyRankedTensor:$buffer
    );
    let assemblyFormat = "$channel `[` $index `]` `,` $buffer attr-dict `:` type($buffer)";
}

#endif // LPU_STREAM_TD
