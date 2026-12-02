"""Optional ONNX CPU regressions; no simulator, GPU, dataset or trained checkpoint.

Recreates the immutable v4 329-parameter fixture and checks the strict export
helper. Opset17 is checked; numerical proof uses the opset19 CPU reference.
"""
from copy import deepcopy
import numpy as np
import pytest
onnx = pytest.importorskip('onnx')
from onnx import helper, numpy_helper
from onnx.reference import ReferenceEvaluator
import torch
from torch import nn
from Mini.contact_physics_v1.native_model.onnx_export import normalize_frozen_weights
from Mini.contact_physics_v1.native_model.quantization import prepare_qat, freeze_observers, convert_to_qdq_reference


class ExportFixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.graph=nn.Linear(8,12)
        self.imagination=nn.GRUCell(12,4)
        self.reward_head=nn.Linear(4,1)
    def forward(self,x,h):
        hidden=self.imagination(self.graph(x).relu(),h)
        return hidden,self.reward_head(hidden)


@pytest.fixture(scope='module')
def source_fixture(tmp_path_factory):
    torch.set_num_threads(1)
    torch.manual_seed(20261029)
    qat=prepare_qat(ExportFixture()).cpu()
    with torch.no_grad():
        for _ in range(8):qat(torch.randn(3,8),torch.randn(3,4))
    freeze_observers(qat)
    frozen=convert_to_qdq_reference(qat.eval())
    x,h=torch.randn(3,8),torch.randn(3,4)
    with torch.no_grad():expected=frozen(x,h)
    out=tmp_path_factory.mktemp('frozen-qdq-operator')
    np.savez(out/'reference.npz',x=x.numpy(),h=h.numpy(),next_h=expected[0].numpy(),reward=expected[1].numpy())
    torch.onnx.export(frozen,(x,h),str(out/'fixture.onnx'),input_names=['x','h'],output_names=['next_h','reward'],opset_version=17,dynamo=False,do_constant_folding=False)
    return out


def batch_variant(model, batch):
    value = deepcopy(model)
    for tensor in list(value.graph.input)+list(value.graph.output):
        tensor.type.tensor_type.shape.dim[0].dim_value = batch
    onnx.checker.check_model(value)
    return value

def numeric_validation(original, normalized, reference_path):
    rng = np.random.default_rng(20261029)
    scales = {t.name: numpy_helper.to_array(t) for t in original.graph.initializer}
    sx = float(scales['graph.activation_scale'].reshape(-1)[0])
    sh = float(scales['imagination.hidden_linear.activation_scale'].reshape(-1)[0])
    records = []
    for weight_case in ['original', 'boundary_codes_in_test_clone_only']:
        source = deepcopy(original)
        if weight_case != 'original':
            for tensor in source.graph.initializer:
                if tensor.name.endswith('.weight_int8'):
                    old = numpy_helper.to_array(tensor)
                    values = np.resize(np.array([-128, -127, -1, 0, 1, 126, 127], dtype=np.int8), old.shape)
                    tensor.CopyFrom(numpy_helper.from_array(values, tensor.name))
            changed, _ = normalize_frozen_weights(source)
        else:
            changed = normalized
        for batch in [1, 3, 16]:
            # Metadata-only batch variants for this CPU reference proof. The
            # engine target remains the unchanged original fixed batch3 graph.
            before = ReferenceEvaluator(onnx.version_converter.convert_version(batch_variant(source, batch), 19))
            after = ReferenceEvaluator(onnx.version_converter.convert_version(batch_variant(changed, batch), 19))
            bins = np.array([-256., -128., -127.5, -.5, 0., .5, 126.5, 127., 256.], dtype=np.float32)
            cases = {
                'random': (rng.normal(size=(batch, 8)).astype(np.float32), rng.normal(size=(batch, 4)).astype(np.float32)),
                'zeros': (np.zeros((batch, 8), np.float32), np.zeros((batch, 4), np.float32)),
                'half_bins_and_clipping': (np.resize(bins, (batch, 8))*sx, np.resize(bins[::-1], (batch, 4))*sh),
            }
            for name, (x, h) in cases.items():
                a = before.run(None, {'x': x, 'h': h})
                b = after.run(None, {'x': x, 'h': h})
                for output, expected_shape in zip(b, [(batch, 4), (batch, 1)]):
                    assert output.shape == expected_shape
                max_abs = max(float(np.max(np.abs(u-v))) for u, v in zip(a, b))
                if not max_abs <= 1e-6:
                    raise AssertionError('CPU reference mismatch: '+str(max_abs))
                records.append(dict(weight_case=weight_case, batch=batch, input_case=name, max_abs=max_abs))
    fixed = np.load(reference_path)
    actual = ReferenceEvaluator(onnx.version_converter.convert_version(normalized, 19)).run(
        None, {'x': fixed['x'], 'h': fixed['h']})
    pytorch_error = {name: float(np.max(np.abs(value-fixed[name])))
                     for name, value in zip(['next_h', 'reward'], actual)}
    if max(pytorch_error.values()) > 1e-6:
        raise AssertionError('Original PyTorch FrozenQDQ reference mismatch')
    return dict(target_opset=17, target_checker_passed=True, numeric_reference_opset=19,
        opset17_target_runtime_not_claimed=True, cases=records,
        max_before_after_abs=max(row['max_abs'] for row in records),
        original_pytorch_reference_max_abs=pytorch_error,
        batch_note='CPU variants change only input/output batch metadata; engine target retains original fixed batch3.',
        boundary_note='Synthetic boundary-code clones are test-only; target codes/scales remain byte-identical.')

def test_actual_failed_export_preserves_initializers_and_activation_paths(source_fixture):
    source = onnx.load(str(source_fixture/'fixture.onnx'))
    before = source.SerializeToString()
    fixed, metadata = normalize_frozen_weights(source)
    assert source.SerializeToString() == before
    assert [t.SerializeToString() for t in source.graph.initializer] == [t.SerializeToString() for t in fixed.graph.initializer]
    assert metadata['matched_weight_count'] == 4
    assert metadata['removed_node_count'] == 20
    old_activations = [n.SerializeToString() for n in source.graph.node
                       if n.op_type in ['QuantizeLinear', 'DequantizeLinear'] and not n.name.endswith('_1')]
    new_activations = [n.SerializeToString() for n in fixed.graph.node
                       if n.op_type in ['QuantizeLinear', 'DequantizeLinear'] and not n.name.endswith('_1')]
    assert old_activations == new_activations
    assert sum(n.op_type == 'QuantizeLinear' for n in fixed.graph.node) == 4
    assert sum(n.op_type == 'DequantizeLinear' for n in fixed.graph.node) == 8
    for n in fixed.graph.node:
        if n.op_type == 'DequantizeLinear' and n.name.endswith('_1'):
            assert n.input[0].endswith('.weight_int8')
    with pytest.raises(ValueError):
        normalize_frozen_weights(fixed)

def test_multiple_batches_clipping_half_bins_and_weight_boundary_codes(source_fixture):
    source = onnx.load(str(source_fixture/'fixture.onnx'))
    fixed, _ = normalize_frozen_weights(source)
    proof = numeric_validation(source, fixed, source_fixture/'reference.npz')
    assert len(proof['cases']) == 18
    assert proof['max_before_after_abs'] <= 1e-6
    assert proof['numeric_reference_opset'] == 19

@pytest.mark.parametrize('mutation', ['nonzero_zero_point', 'wrong_axis', 'shared_intermediate', 'scale_mismatch'])
def test_unknown_or_incompatible_weight_paths_refuse_without_mutation(mutation, source_fixture):
    graph = onnx.load(str(source_fixture/'fixture.onnx'))
    nodes = {n.name: n for n in graph.graph.node}
    if mutation == 'nonzero_zero_point':
        tensor = np.zeros(12, dtype=np.int32)
        tensor[0] = 1
        nodes['/graph/Constant_1'].attribute[0].t.CopyFrom(numpy_helper.from_array(tensor))
    elif mutation == 'wrong_axis':
        nodes['/graph/QuantizeLinear_1'].attribute[0].i = 1
    elif mutation == 'shared_intermediate':
        graph.graph.node.append(helper.make_node('Identity', ['/graph/Cast_2_output_0'], ['extra'], name='unknown_shared_consumer'))
    elif mutation == 'scale_mismatch':
        nodes['/graph/QuantizeLinear_1'].input[1] = 'graph.activation_scale'
    before = graph.SerializeToString()
    with pytest.raises(ValueError):
        normalize_frozen_weights(graph)
    assert graph.SerializeToString() == before
