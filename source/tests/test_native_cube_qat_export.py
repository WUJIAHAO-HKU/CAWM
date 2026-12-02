"""CPU operator export checks, not trained-model or INT8 deployment results."""
from dataclasses import replace
import pytest
import torch
from torch import nn
from Mini.contact_physics_v1.native_model.quantization import (
    QuantizationSpec,QATLinear,FrozenQDQLinear,prepare_qat,freeze_observers,
    convert_to_qdq_reference)

torch.set_num_threads(1)


class ExportFixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.graph=nn.Linear(8,12)
        self.imagination=nn.GRUCell(12,4)
        self.reward_head=nn.Linear(4,1)

    def forward(self,x,h):
        hidden=self.imagination(self.graph(x).relu(),h)
        return hidden,self.reward_head(hidden)


def calibrated_fixture():
    torch.manual_seed(20261029)
    qat=prepare_qat(ExportFixture())
    with torch.no_grad():
        for _ in range(8):qat(torch.randn(3,8),torch.randn(3,4))
    freeze_observers(qat)
    return qat.eval()


def test_full_int8_range_is_recorded_and_narrow_range_rejected():
    qat=calibrated_fixture()
    assert qat._qat_metadata['quant_min']==-128
    assert qat._qat_metadata['quant_max']==127
    assert qat._qat_metadata['deployment_int8_engine'] is False
    with pytest.raises(ValueError,match='quant_min'):
        prepare_qat(ExportFixture(),replace(QuantizationSpec(),quant_min=-127))


def test_freeze_and_calibration_are_required_before_reference_conversion():
    model=prepare_qat(ExportFixture())
    with pytest.raises(RuntimeError,match='Freeze'):
        convert_to_qdq_reference(model)
    freeze_observers(model)
    with pytest.raises(RuntimeError,match='finite calibration'):
        convert_to_qdq_reference(model)


def test_halfway_extreme_weight_codes_match_original_fake_quant_operator():
    layer=nn.Linear(4,3,bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[1.,-1.,.1,-.1],[.33,-.33,.02,-.02],[-.217,.217,.013,-.013]]))
    qat=QATLinear(layer)
    x=torch.linspace(-1.,1.,20).reshape(5,4)
    qat(x);freeze_observers(qat);qat.eval()
    frozen=FrozenQDQLinear(qat)
    with torch.no_grad():
        expected=qat.weight_fake_quant(qat.weight)
        decoded=frozen.weight_int8.float()*frozen.weight_scale[:,None]
        torch.testing.assert_close(decoded,expected,atol=0.,rtol=0.)
        torch.testing.assert_close(frozen(x),qat(x),atol=0.,rtol=0.)


def test_every_linear_and_entire_gru_fixture_match_frozen_reference():
    qat=calibrated_fixture()
    frozen=convert_to_qdq_reference(qat)
    for name,layer in qat.named_modules():
        if isinstance(layer,QATLinear):
            converted=frozen.get_submodule(name)
            assert converted.weight_int8.dtype==torch.int8
            with torch.no_grad():expected=layer.weight_fake_quant(layer.weight)
            decoded=converted.weight_int8.float()*converted.weight_scale[:,None]
            torch.testing.assert_close(decoded,expected,atol=0.,rtol=0.)
    with torch.no_grad():
        for batch in [1,3,16]:
            x,h=torch.randn(batch,8),torch.randn(batch,4)
            for a,b in zip(qat(x,h),frozen(x,h)):
                torch.testing.assert_close(a,b,atol=0.,rtol=0.)


@pytest.mark.parametrize('converted',[False,True])
def test_opset17_contains_standard_qdq_and_passes_onnx_checker(tmp_path,converted):
    onnx=pytest.importorskip('onnx')
    model=calibrated_fixture()
    if converted:model=convert_to_qdq_reference(model)
    path=tmp_path/('frozen.onnx' if converted else 'prepared.onnx')
    x,h=torch.randn(3,8),torch.randn(3,4)
    torch.onnx.export(model,(x,h),str(path),input_names=['x','h'],
        output_names=['next_h','reward'],opset_version=17,dynamo=False,do_constant_folding=False)
    graph=onnx.load(str(path));onnx.checker.check_model(graph)
    operations=[node.op_type for node in graph.graph.node]
    assert operations.count('QuantizeLinear')==8
    assert operations.count('DequantizeLinear')==8
    assert operations.count('Gemm')==4
    assert not any(name.startswith('aten') for name in operations)
    if converted:
        from onnx.reference import ReferenceEvaluator
        try:
            evaluator=ReferenceEvaluator(graph)
        except RuntimeError as error:
            # ONNX 1.18 ships no DQ reference kernel for v17. The exported
            # target remains v17; this explicit standard conversion is only
            # an additional CPU numerical check, not target-runtime approval.
            if "DequantizeLinear" not in str(error):raise
            evaluator=ReferenceEvaluator(onnx.version_converter.convert_version(graph,19))
        actual=evaluator.run(None,{'x':x.numpy(),'h':h.numpy()})
        with torch.no_grad():expected=model(x,h)
        for result,target in zip(actual,expected):
            torch.testing.assert_close(torch.from_numpy(result),target,atol=1e-6,rtol=0.)
