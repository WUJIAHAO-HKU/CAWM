"""Strict export-only rewrite of the known FrozenQDQ constant weight path.

No initializer is edited. Activations, PyTorch forward, codes, scales, channel
axis and zero points are preserved. Unknown/shared/mismatched paths are errors.
"""
from copy import deepcopy
import hashlib
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def _attrs(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def normalize_frozen_weights(model, *, expected_weights=4):
    onnx.checker.check_model(model)
    if [(v.domain, v.version) for v in model.opset_import] != [('', 17)]:
        raise ValueError('Only the known default-domain opset17 export is supported')
    original = model.SerializeToString()
    graph = deepcopy(model)
    names = [n.name for n in graph.graph.node]
    if any(not name for name in names) or len(names) != len(set(names)):
        raise ValueError('Known export requires unique nonempty node names')
    initializers = {t.name: t for t in graph.graph.initializer}
    producers = {}
    consumers = {}
    for node in graph.graph.node:
        for name in node.output:
            if name in producers:
                raise ValueError('Multiple producers: '+name)
            producers[name] = node
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    outputs = {x.name for x in graph.graph.output}

    def sole(name, kind):
        users = consumers.get(name, [])
        if name in outputs or len(users) != 1 or users[0].op_type != kind:
            raise ValueError('Expected sole '+kind+' consumer: '+name)
        node = users[0]
        if len(node.output) != 1:
            raise ValueError('Unexpected multi-output node: '+node.name)
        return node

    def constant(name):
        if name in initializers:
            return numpy_helper.to_array(initializers[name])
        node = producers.get(name)
        if node is None or node.op_type != 'Constant' or node.input:
            raise ValueError('Expected immutable Constant: '+name)
        attributes = _attrs(node)
        if set(attributes) != {'value'}:
            raise ValueError('Unsupported Constant attributes: '+name)
        return numpy_helper.to_array(attributes['value'])

    weights = [t for t in graph.graph.initializer if t.data_type == TensorProto.INT8]
    if len(weights) != expected_weights or any(not t.name.endswith('.weight_int8') for t in weights):
        raise ValueError('Unexpected INT8 initializer set; refusing partial normalization')
    remove_names = set()
    matches = []
    for weight in weights:
        codes = numpy_helper.to_array(weight)
        if codes.ndim != 2:
            raise ValueError('Only 2D Linear weights are supported')
        cast = sole(weight.name, 'Cast')
        if list(cast.input) != [weight.name] or _attrs(cast) != {'to': TensorProto.FLOAT}:
            raise ValueError('Expected INT8-to-FLOAT weight Cast')
        mul = sole(cast.output[0], 'Mul')
        if len(mul.input) != 2 or mul.input[0] != cast.output[0] or _attrs(mul):
            raise ValueError('Expected ordered weight Cast * expanded scale')
        unsqueeze = producers.get(mul.input[1])
        if unsqueeze is None or unsqueeze.op_type != 'Unsqueeze' or len(unsqueeze.input) != 2 or _attrs(unsqueeze):
            raise ValueError('Expected immutable per-channel scale Unsqueeze')
        if sole(unsqueeze.output[0], 'Mul').name != mul.name:
            raise ValueError('Unexpected scale branch')
        axes_name = unsqueeze.input[1]
        axes = constant(axes_name)
        if axes.dtype != np.int64 or axes.shape != (1,) or int(axes[0]) != 1:
            raise ValueError('Expected Unsqueeze axis [1]')
        axes_node = producers.get(axes_name)
        if axes_node is None or sole(axes_name, 'Unsqueeze').name != unsqueeze.name:
            raise ValueError('Expected unshared axes Constant')
        scale_name = unsqueeze.input[0]
        if scale_name != weight.name.removesuffix('weight_int8')+'weight_scale' or scale_name not in initializers:
            raise ValueError('Weight scale identity mismatch')
        scale = constant(scale_name)
        if scale.dtype != np.float32 or scale.shape != (codes.shape[0],) or not np.isfinite(scale).all() or not (scale>0).all():
            raise ValueError('Invalid positive FP32 per-output-channel scales')
        quantize = sole(mul.output[0], 'QuantizeLinear')
        dequantize = sole(quantize.output[0], 'DequantizeLinear')
        if len(quantize.input) != 3 or len(dequantize.input) != 3:
            raise ValueError('Q/DQ requires explicit zero points')
        if list(quantize.input[1:]) != list(dequantize.input[1:]) or quantize.input[1] != scale_name:
            raise ValueError('Reconstruction and Q/DQ scale or zero-point mismatch')
        if _attrs(quantize) != {'axis': 0} or _attrs(dequantize) != {'axis': 0}:
            raise ValueError('Only unchanged explicit axis-0 weight Q/DQ is supported')
        zero_name = quantize.input[2]
        zero_cast = producers.get(zero_name)
        if zero_cast is None or zero_cast.op_type != 'Cast' or _attrs(zero_cast) != {'to': TensorProto.INT8}:
            raise ValueError('Expected the existing INT8 zero-point Cast')
        zero = constant(zero_cast.input[0])
        if zero.dtype != np.int32 or zero.shape != scale.shape or np.any(zero != 0):
            raise ValueError('Only the original symmetric zero point is supported')
        gemm = sole(dequantize.output[0], 'Gemm')
        if len(gemm.input) != 3 or gemm.input[1] != dequantize.output[0] or _attrs(gemm) != {'alpha': 1., 'beta': 1., 'transB': 1}:
            raise ValueError('Expected unchanged transB=1 Linear Gemm weight use')
        reconstructed = codes.astype(np.float32)*scale[:, None]
        requantized = np.rint(reconstructed/scale[:, None]).clip(-128, 127).astype(np.int8)
        if not np.array_equal(codes, requantized):
            raise ValueError('Repeated quantization is not identity for these exact weight codes')
        matches.append(dict(weight=weight.name, shape=list(codes.shape), axis=0,
            scale_name=scale_name, zero_point_input=zero_name,
            weight_code_sha256=hashlib.sha256(weight.SerializeToString()).hexdigest(),
            scale_sha256=hashlib.sha256(initializers[scale_name].SerializeToString()).hexdigest(),
            requantization_identity_verified=True, dequantize_node=dequantize.name,
            removed_nodes=[n.name for n in (cast, axes_node, unsqueeze, mul, quantize)]))
        remove_names.update(n.name for n in (cast, axes_node, unsqueeze, mul, quantize))
        dequantize.input[0] = weight.name
    nodes = [deepcopy(n) for n in graph.graph.node if n.name not in remove_names]
    del graph.graph.node[:]
    graph.graph.node.extend(nodes)
    if [t.SerializeToString() for t in graph.graph.initializer] != [t.SerializeToString() for t in model.graph.initializer]:
        raise AssertionError('Initializer bytes changed')
    if model.SerializeToString() != original:
        raise AssertionError('Input model mutated')
    onnx.checker.check_model(graph)
    return graph, dict(schema='frozen-qdq-weight-normalization-v1',
        source_model_sha256=hashlib.sha256(original).hexdigest(),
        normalized_model_sha256=hashlib.sha256(graph.SerializeToString()).hexdigest(),
        matched_weight_count=len(matches), removed_node_count=len(remove_names),
        initializers_byte_identical=True, pytorch_forward_modified=False,
        activation_paths_modified=False, target_opsets_unchanged=True, matches=matches)
